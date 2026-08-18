from __future__ import annotations

import asyncio
import logging
from typing import Any

from ai_bot.napcat.events import NapCatEventError, parse_message_event
from ai_bot.session_manager import SessionManager

logger = logging.getLogger(__name__)


class NapCatGateway:
    """把每条 NapCat 消息拆成独立后台任务并分发给 SessionManager。"""

    def __init__(
        self,
        manager: SessionManager,
        *,
        ignore_self_messages: bool = True,
    ) -> None:
        self._manager = manager
        self._ignore_self_messages = ignore_self_messages
        self._tasks: set[asyncio.Task[object]] = set()
        self._closed = False

    async def handle_event(self, event: dict[str, Any]) -> None:
        if self._closed:
            return
        try:
            message = parse_message_event(
                event,
                ignore_self_messages=self._ignore_self_messages,
            )
        except NapCatEventError as exc:
            logger.error("NapCatGateway 消息事件无效：%s", exc)
            return
        if message is None or not message.text.strip():
            return

        task = asyncio.create_task(
            self._manager.dispatch(message),
            name=f"napcat-message:{message.session_id}:{message.message_id}",
        )
        self._tasks.add(task)
        task.add_done_callback(self._task_done)

    def _task_done(self, task: asyncio.Task[object]) -> None:
        self._tasks.discard(task)
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            logger.error(
                "NapCatGateway 后台消息任务失败：%s",
                error,
                exc_info=(type(error), error, error.__traceback__),
            )

    @property
    def pending_task_count(self) -> int:
        return len(self._tasks)

    async def wait_until_idle(self) -> None:
        while self._tasks:
            await asyncio.gather(*tuple(self._tasks), return_exceptions=True)

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        tasks = tuple(self._tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()
        await self._manager.aclose()
