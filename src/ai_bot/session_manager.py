from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Protocol

from ai_bot.channels.models import ChannelAddress, SessionMessage
from ai_bot.models import SessionState
from ai_bot.runtime import SessionRuntime

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ChatSession:
    """一个群或私聊的独立会话数据，不负责执行生命周期。"""

    session_id: str
    address: ChannelAddress
    state: SessionState = field(default_factory=SessionState)
    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class SessionFactory(Protocol):
    async def create_runtime(self, session: ChatSession) -> SessionRuntime: ...


class SessionManager:
    """原子管理 Dict[sessionId, ChatSession] 和对应 Runtime。"""

    def __init__(self, factory: SessionFactory) -> None:
        self._factory = factory
        self.sessions: dict[str, ChatSession] = {}
        self.runtimes: dict[str, SessionRuntime] = {}
        self._session_locks: dict[str, asyncio.Lock] = {}
        self._closed = False

    async def dispatch(self, message: SessionMessage) -> ChatSession:
        if self._closed:
            raise RuntimeError("SessionManager 已关闭")
        session = await self.get_or_create(message.session_id, message.address)
        runtime = self.runtimes.get(message.session_id)
        if runtime is None:
            raise RuntimeError("SessionManager 内部状态不完整：缺少 Runtime")
        await runtime.accept_message(message)
        return session

    async def get_or_create(
        self, session_id: str, address: ChannelAddress
    ) -> ChatSession:
        existing = self.sessions.get(session_id)
        if existing is not None:
            if session_id not in self.runtimes:
                raise RuntimeError("SessionManager 内部状态不完整：缺少 Runtime")
            return existing
        if self._closed:
            raise RuntimeError("SessionManager 已关闭")

        # setdefault 之前没有 await；同一事件循环中不会在此处交叉执行。
        lock = self._session_locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            existing = self.sessions.get(session_id)
            if existing is not None:
                if session_id not in self.runtimes:
                    raise RuntimeError("SessionManager 内部状态不完整：缺少 Runtime")
                return existing
            if self._closed:
                raise RuntimeError("SessionManager 已关闭")

            session = ChatSession(session_id=session_id, address=address)
            runtime = await self._factory.create_runtime(session)
            if runtime.session_id != session_id:
                await runtime.aclose()
                raise ValueError("SessionFactory 返回了不匹配的 Runtime")
            if self._closed:
                await runtime.aclose()
                raise RuntimeError("SessionManager 已关闭")

            runtime.start()
            # 两张表之间没有 await，外部永远看不到半创建状态。
            self.sessions[session_id] = session
            self.runtimes[session_id] = runtime
            logger.info("SessionManager 创建会话与 Runtime：%s", session_id)
            return session

    def get(self, session_id: str) -> ChatSession | None:
        return self.sessions.get(session_id)

    def get_runtime(self, session_id: str) -> SessionRuntime | None:
        return self.runtimes.get(session_id)

    @property
    def session_count(self) -> int:
        return len(self.sessions)

    @property
    def runtime_count(self) -> int:
        return len(self.runtimes)

    @property
    def lock_count(self) -> int:
        return len(self._session_locks)

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        runtimes = list(self.runtimes.values())
        self.sessions.clear()
        self.runtimes.clear()
        if runtimes:
            results = await asyncio.gather(
                *(runtime.aclose() for runtime in runtimes),
                return_exceptions=True,
            )
            for result in results:
                if isinstance(result, BaseException):
                    logger.error("关闭 Runtime 时发生错误：%s", result)
