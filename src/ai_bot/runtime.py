from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from typing import Callable, Protocol

from ai_bot.channels.models import SessionMessage, Turn, WakeCommand
from ai_bot.config import LearningSettings
from ai_bot.models import Message, SessionState
from ai_bot.reasoning_engine import ReasoningEngine, RoundOutcome
from ai_bot.ui import UI

logger = logging.getLogger(__name__)


class LearningService(Protocol):
    async def learn(
        self, session_id: str, messages: tuple[SessionMessage, ...]
    ) -> None: ...


class SessionRuntime:
    """单会话邮箱：缓存原始消息、生成 Turn，并串行驱动 Agent。"""

    def __init__(
        self,
        state: SessionState,
        engine: ReasoningEngine,
        input_queue: asyncio.Queue[str] | None,
        ui: UI,
        *,
        session_id: str = "private:cli-user",
        exit_commands_enabled: bool = True,
        learning: LearningSettings | None = None,
        language_learner: LearningService | None = None,
        user_learner: LearningService | None = None,
        language_learning_enabled: bool = False,
        user_learning_enabled: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.state = state
        self.session_id = session_id
        self._engine = engine
        self._input_queue = input_queue
        self._ui = ui
        self._exit_commands_enabled = exit_commands_enabled
        self._settings = learning or LearningSettings()
        self._language_learner = language_learner
        self._user_learner = user_learner
        self._language_learning_enabled = (
            language_learning_enabled and language_learner is not None
        )
        self._user_learning_enabled = user_learning_enabled and user_learner is not None
        self._clock = clock
        self._closing = False

        self.message_cache: OrderedDict[str, SessionMessage] = OrderedDict()
        self.wake_queue: asyncio.Queue[WakeCommand] = asyncio.Queue(maxsize=1)
        self.turn_queue: asyncio.Queue[Turn | None] = asyncio.Queue()
        self._cache_lock = asyncio.Lock()
        self._runner_task: asyncio.Task[None] | None = None

        self._language_buffer: list[SessionMessage] = []
        self._user_buffer: list[SessionMessage] = []
        started_at = self._clock()
        self._last_language_attempt = started_at
        self._last_user_attempt = started_at
        self._language_task: asyncio.Task[None] | None = None
        self._user_task: asyncio.Task[None] | None = None
        self._learning_due_task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self._runner_task is not None and not self._runner_task.done():
            return
        self._runner_task = asyncio.create_task(
            self.run_forever(),
            name=f"session-runtime:{self.session_id}",
        )
        self._runner_task.add_done_callback(self._runner_done)

    def _runner_done(self, task: asyncio.Task[None]) -> None:
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            logger.error(
                "SessionRuntime 主任务异常退出：%s：%s",
                self.session_id,
                error,
                exc_info=(type(error), error, error.__traceback__),
            )

    async def accept_message(self, message: SessionMessage) -> bool:
        if self._closing:
            raise RuntimeError("SessionRuntime 已关闭")
        if message.session_id != self.session_id:
            raise ValueError("消息 sessionId 与 Runtime 不匹配")
        async with self._cache_lock:
            if message.message_id in self.message_cache:
                logger.warning(
                    "SessionRuntime 忽略重复 messageId：%s/%s",
                    self.session_id,
                    message.message_id,
                )
                return False
            self.message_cache[message.message_id] = message
        self._wake(WakeCommand.MESSAGES_AVAILABLE)
        return True

    def _wake(self, command: WakeCommand) -> None:
        if command is WakeCommand.CLOSE:
            while True:
                try:
                    self.wake_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
            self.wake_queue.put_nowait(command)
            return
        try:
            self.wake_queue.put_nowait(command)
        except asyncio.QueueFull:
            # 容量为 1 的队列用于合并重复唤醒；消息仍完整保存在 cache。
            pass

    async def main_loop(self) -> None:
        while True:
            command = await self.wake_queue.get()
            if command is WakeCommand.CLOSE:
                await self.turn_queue.put(None)
                return
            if command is WakeCommand.MESSAGES_AVAILABLE:
                await asyncio.sleep(self._settings.turn_batch_window_seconds)
                turn = await self._drain_turn()
                if turn is not None:
                    self._append_learning_windows(turn.messages)
                    await self.turn_queue.put(turn)
            self._schedule_learning()

    async def _drain_turn(self) -> Turn | None:
        async with self._cache_lock:
            if not self.message_cache:
                return None
            messages = tuple(self.message_cache.values())
            self.message_cache.clear()
        return Turn.from_messages(messages)

    async def reasoning_loop(self) -> None:
        while True:
            turn = await self.turn_queue.get()
            if turn is None:
                return
            await self.handle_turn(turn)

    async def next_turn(self) -> Turn:
        turn = await self.turn_queue.get()
        if turn is None:
            await self.turn_queue.put(None)
            raise RuntimeError("SessionRuntime 已关闭，无法继续等待消息")
        return turn

    async def handle_turn(self, turn: Turn) -> RoundOutcome:
        if turn.session_id != self.session_id:
            raise ValueError("Turn sessionId 与 Runtime 不匹配")
        self.state.round_number += 1
        for incoming in turn.messages:
            self.state.timing.record_input()
            text = incoming.to_agent_text()
            self.state.messages.append(
                Message.user(
                    text,
                    source_message_id=incoming.message_id,
                    sender_id=incoming.user_id,
                    session_id=incoming.session_id,
                )
            )
            self._ui.show_user(text)
        latest_text = turn.to_agent_text()
        return await self._engine.run(latest_text, turn=turn)

    async def handle_user_message(self, text: str) -> RoundOutcome:
        """CLI/测试兼容入口；内部仍会先构造成原始消息和 Turn。"""

        cleaned = text.strip()
        if not cleaned:
            return RoundOutcome(steps=0, stopped_by_tool=False)
        message = SessionMessage.local(cleaned)
        if message.session_id != self.session_id:
            raise ValueError("CLI 消息与 Runtime sessionId 不匹配")
        return await self.handle_turn(Turn.from_messages((message,)))

    async def run_forever(self) -> None:
        if self._input_queue is not None:
            while not self._closing:
                text = await self._input_queue.get()
                if self._closing:
                    break
                if self._exit_commands_enabled and text.strip().lower() in {
                    "/exit",
                    "/quit",
                }:
                    self._closing = True
                    break
                await self.handle_user_message(text)
            return
        await asyncio.gather(self.main_loop(), self.reasoning_loop())

    def _append_learning_windows(
        self, messages: tuple[SessionMessage, ...]
    ) -> None:
        if self._language_learning_enabled and self.session_id.startswith("group:"):
            self._language_buffer.extend(messages)
            self._trim_buffer(self._language_buffer, "语言学习")
        if self._user_learning_enabled:
            self._user_buffer.extend(messages)
            self._trim_buffer(self._user_buffer, "用户学习")

    def _trim_buffer(self, buffer: list[SessionMessage], module: str) -> None:
        overflow = len(buffer) - self._settings.max_buffer_messages
        if overflow <= 0:
            return
        del buffer[:overflow]
        logger.warning(
            "SessionRuntime.%s 缓冲达到上限，已丢弃 %s 条最旧消息：%s",
            module,
            overflow,
            self.session_id,
        )

    def _schedule_learning(self) -> None:
        now = self._clock()
        delays: list[float] = []
        language_ready = (
            self._language_learning_enabled
            and len(self._language_buffer) >= self._settings.min_messages
            and (self._language_task is None or self._language_task.done())
        )
        if language_ready:
            delay = self._settings.min_interval_seconds - (
                now - self._last_language_attempt
            )
            if delay <= 0:
                self._start_learning("language", now)
            else:
                delays.append(delay)

        user_ready = (
            self._user_learning_enabled
            and len(self._user_buffer) >= self._settings.min_messages
            and (self._user_task is None or self._user_task.done())
        )
        if user_ready:
            delay = self._settings.min_interval_seconds - (
                now - self._last_user_attempt
            )
            if delay <= 0:
                self._start_learning("user", now)
            else:
                delays.append(delay)

        if delays and (
            self._learning_due_task is None or self._learning_due_task.done()
        ):
            self._learning_due_task = asyncio.create_task(
                self._delayed_learning_wake(min(delays)),
                name=f"learning-due:{self.session_id}",
            )

    def _start_learning(self, kind: str, now: float) -> None:
        batch_size = self._settings.max_batch_messages
        if kind == "language":
            if self._language_learner is None:
                return
            snapshot = tuple(self._language_buffer[:batch_size])
            self._last_language_attempt = now
            self._language_task = asyncio.create_task(
                self._run_learning(kind, self._language_learner, snapshot),
                name=f"language-learning:{self.session_id}",
            )
            return
        if self._user_learner is None:
            return
        snapshot = tuple(self._user_buffer[:batch_size])
        self._last_user_attempt = now
        self._user_task = asyncio.create_task(
            self._run_learning(kind, self._user_learner, snapshot),
            name=f"user-learning:{self.session_id}",
        )

    async def _run_learning(
        self,
        kind: str,
        learner: LearningService,
        snapshot: tuple[SessionMessage, ...],
    ) -> None:
        succeeded = False
        try:
            await learner.learn(self.session_id, snapshot)
            succeeded = True
        except asyncio.CancelledError:
            raise
        except (OSError, ValueError, TypeError) as exc:
            logger.error(
                "SessionRuntime.%s学习失败：%s：%s",
                kind,
                self.session_id,
                exc,
            )
        except Exception as exc:  # 后台模型/数据库任务的故障隔离边界。
            logger.exception(
                "SessionRuntime.%s学习出现未预期错误：%s：%s",
                kind,
                self.session_id,
                exc,
            )
        finally:
            if succeeded:
                learned_ids = {message.message_id for message in snapshot}
                buffer = (
                    self._language_buffer if kind == "language" else self._user_buffer
                )
                buffer[:] = [
                    message
                    for message in buffer
                    if message.message_id not in learned_ids
                ]
            if kind == "language":
                self._language_task = None
            else:
                self._user_task = None
            if not self._closing:
                self._wake(WakeCommand.LEARNING_DUE)

    async def _delayed_learning_wake(self, delay: float) -> None:
        try:
            await asyncio.sleep(max(0.0, delay))
            if not self._closing:
                self._wake(WakeCommand.LEARNING_DUE)
        finally:
            self._learning_due_task = None

    def request_close(self) -> None:
        if self._closing:
            return
        self._closing = True
        if self._input_queue is None:
            self._wake(WakeCommand.CLOSE)
        else:
            self._input_queue.put_nowait("/exit")

    async def aclose(self) -> None:
        self.request_close()
        if self._runner_task is not None and self._runner_task is not asyncio.current_task():
            try:
                await self._runner_task
            except asyncio.CancelledError:
                pass
        tasks = tuple(
            task
            for task in (
                self._learning_due_task,
                self._language_task,
                self._user_task,
            )
            if task is not None and not task.done()
        )
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    @property
    def pending_language_messages(self) -> int:
        return len(self._language_buffer)

    @property
    def pending_user_messages(self) -> int:
        return len(self._user_buffer)
