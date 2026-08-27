from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed

from ai_bot.channels.models import ChannelAddress, ChatType
from ai_bot.config import NapCatSettings

logger = logging.getLogger(__name__)

EventHandler = Callable[[dict[str, Any]], Awaitable[None]]


def public_websocket_url(url: str) -> str:
    """供日志显示，移除查询参数、片段和可能存在的用户凭据。"""

    parts = urlsplit(url)
    hostname = parts.hostname or ""
    if ":" in hostname and not hostname.startswith("["):
        hostname = f"[{hostname}]"
    try:
        port = f":{parts.port}" if parts.port is not None else ""
    except ValueError:
        port = ""
    return urlunsplit((parts.scheme, f"{hostname}{port}", parts.path, "", ""))


class NapCatError(RuntimeError):
    pass


class NapCatDisconnectedError(NapCatError):
    pass


class NapCatActionError(NapCatError):
    pass


class NapCatClient:
    """NapCat OneBot 11 正向 WebSocket 双工客户端。"""

    def __init__(self, settings: NapCatSettings) -> None:
        self._settings = settings
        self._socket: ClientConnection | None = None
        self._connected = asyncio.Event()
        self._stop_event = asyncio.Event()
        self._send_lock = asyncio.Lock()
        self._pending: dict[str, asyncio.Future[dict[str, Any]]] = {}

    async def run(self, handler: EventHandler) -> None:
        reconnect_delay = self._settings.reconnect_min_seconds
        while not self._stop_event.is_set():
            headers = None
            if self._settings.access_token:
                headers = {
                    "Authorization": f"Bearer {self._settings.access_token}"
                }
            try:
                async with connect(
                    self._settings.websocket_url,
                    additional_headers=headers,
                    open_timeout=self._settings.connect_timeout_seconds,
                    ping_interval=20,
                    ping_timeout=20,
                    max_size=8 * 1024 * 1024,
                ) as socket:
                    self._socket = socket
                    self._connected.set()
                    reconnect_delay = self._settings.reconnect_min_seconds
                    logger.info(
                        "NapCat WebSocket 已连接：%s",
                        public_websocket_url(self._settings.websocket_url),
                    )
                    async for raw in socket:
                        await self._handle_frame(raw, handler)
            except asyncio.CancelledError:
                raise
            except (OSError, TimeoutError, ConnectionClosed) as exc:
                if not self._stop_event.is_set():
                    logger.error("NapCat WebSocket 连接中断：%s", exc)
            except Exception as exc:  # WebSocket 库/握手错误的隔离边界。
                if not self._stop_event.is_set():
                    logger.exception("NapCat WebSocket 未预期错误：%s", exc)
            finally:
                self._socket = None
                self._connected.clear()
                self._fail_pending("NapCat WebSocket 已断开")

            if self._stop_event.is_set():
                break
            logger.info("NapCat 将在 %.1f 秒后重连", reconnect_delay)
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(), timeout=reconnect_delay
                )
            except TimeoutError:
                pass
            reconnect_delay = min(
                max(reconnect_delay * 2, self._settings.reconnect_min_seconds),
                self._settings.reconnect_max_seconds,
            )

    async def _handle_frame(self, raw: str | bytes, handler: EventHandler) -> None:
        try:
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                raise TypeError("WebSocket 帧必须是 JSON 对象")
        except (UnicodeError, json.JSONDecodeError, TypeError) as exc:
            logger.error("NapCat WebSocket 帧解析失败：%s", exc)
            return

        if "echo" in payload and "status" in payload:
            echo = str(payload["echo"])
            future = self._pending.get(echo)
            if future is not None and not future.done():
                future.set_result(payload)
            return
        if "post_type" in payload:
            await handler(payload)

    async def call_action(
        self, action: str, params: dict[str, Any]
    ) -> dict[str, Any]:
        try:
            await asyncio.wait_for(
                self._connected.wait(),
                timeout=self._settings.connect_timeout_seconds,
            )
        except TimeoutError as exc:
            raise NapCatDisconnectedError("等待 NapCat 连接超时") from exc

        socket = self._socket
        if socket is None:
            raise NapCatDisconnectedError("NapCat 尚未连接")
        echo = uuid4().hex
        future: asyncio.Future[dict[str, Any]] = (
            asyncio.get_running_loop().create_future()
        )
        self._pending[echo] = future
        request = {"action": action, "params": params, "echo": echo}
        try:
            async with self._send_lock:
                await socket.send(json.dumps(request, ensure_ascii=False))
            response = await asyncio.wait_for(
                future, timeout=self._settings.action_timeout_seconds
            )
        except TimeoutError as exc:
            raise NapCatActionError(f"NapCat Action 超时：{action}") from exc
        except ConnectionClosed as exc:
            raise NapCatDisconnectedError("发送 Action 时连接已断开") from exc
        finally:
            self._pending.pop(echo, None)

        if response.get("status") != "ok" or response.get("retcode") not in {
            0,
            None,
        }:
            raise NapCatActionError(
                f"NapCat Action 失败：{action}，"
                f"retcode={response.get('retcode')}，"
                f"message={response.get('message') or response.get('wording') or ''}"
            )
        data = response.get("data")
        return data if isinstance(data, dict) else {"data": data}

    async def send_message(self, address: ChannelAddress, text: str) -> None:
        if address.chat_type is ChatType.GROUP:
            action = "send_group_msg"
            params = {"group_id": address.target_id, "message": text}
        else:
            action = "send_private_msg"
            params = {"user_id": address.target_id, "message": text}
        await self.call_action(action, params)

    def _fail_pending(self, reason: str) -> None:
        for future in self._pending.values():
            if not future.done():
                future.set_exception(NapCatDisconnectedError(reason))
        self._pending.clear()

    async def aclose(self) -> None:
        self._stop_event.set()
        socket = self._socket
        if socket is not None:
            await socket.close()
        self._fail_pending("NapCatClient 已关闭")
