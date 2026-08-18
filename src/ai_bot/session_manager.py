from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Protocol

from ai_bot.channels.models import ChannelAddress, ChannelMessage
from ai_bot.runtime import SessionRuntime

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class MessageSession:
    """一个群或私聊对应的独立 Agent 会话。"""

    session_id: str
    address: ChannelAddress
    runtime: SessionRuntime
    message_queue: asyncio.Queue[str]
    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    worker_task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self.worker_task is not None and not self.worker_task.done():
            return
        self.worker_task = asyncio.create_task(
            self.runtime.run_forever(),
            name=f"qq-session-worker:{self.session_id}",
        )
        self.worker_task.add_done_callback(self._worker_done)

    def _worker_done(self, task: asyncio.Task[None]) -> None:
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            logger.error(
                "会话 Worker 异常退出：%s：%s",
                self.session_id,
                error,
                exc_info=(type(error), error, error.__traceback__),
            )

    async def enqueue(self, text: str) -> None:
        await self.message_queue.put(text)

    async def aclose(self) -> None:
        self.runtime.request_close()
        if self.worker_task is None:
            return
        self.worker_task.cancel()
        try:
            await self.worker_task
        except asyncio.CancelledError:
            pass


class SessionFactory(Protocol):
    async def create(
        self, session_id: str, address: ChannelAddress
    ) -> MessageSession: ...


class SessionManager:
    """管理 Dict[sessionId, session]，并用逐 sessionId 锁保护创建过程。"""

    def __init__(self, factory: SessionFactory) -> None:
        self._factory = factory
        self.sessions: dict[str, MessageSession] = {}
        self._session_locks: dict[str, asyncio.Lock] = {}
        self._closed = False

    async def dispatch(self, message: ChannelMessage) -> MessageSession:
        if self._closed:
            raise RuntimeError("SessionManager 已关闭")
        session = await self.get_or_create(message.session_id, message.address)
        await session.enqueue(message.to_agent_text())
        return session

    async def get_or_create(
        self, session_id: str, address: ChannelAddress
    ) -> MessageSession:
        existing = self.sessions.get(session_id)
        if existing is not None:
            return existing

        # setdefault 之前没有 await；同一事件循环中不会在此处交叉执行。
        lock = self._session_locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            existing = self.sessions.get(session_id)
            if existing is not None:
                return existing
            session = await self._factory.create(session_id, address)
            if session.session_id != session_id or session.address != address:
                raise ValueError("SessionFactory 返回了不匹配的会话")
            session.start()
            self.sessions[session_id] = session
            logger.info("SessionManager 创建会话：%s", session_id)
            return session

    def get(self, session_id: str) -> MessageSession | None:
        return self.sessions.get(session_id)

    @property
    def session_count(self) -> int:
        return len(self.sessions)

    @property
    def lock_count(self) -> int:
        return len(self._session_locks)

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        sessions = list(self.sessions.values())
        self.sessions.clear()
        if sessions:
            results = await asyncio.gather(
                *(session.aclose() for session in sessions),
                return_exceptions=True,
            )
            for result in results:
                if isinstance(result, BaseException):
                    logger.error("关闭会话时发生错误：%s", result)
