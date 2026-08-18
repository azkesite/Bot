from __future__ import annotations

import asyncio

from ai_bot.models import Message, SessionState
from ai_bot.reasoning_engine import ReasoningEngine, RoundOutcome
from ai_bot.ui import UI

class SessionRuntime:
    """管理单会话生命周期；stop 只结束一次 run，不结束本对象。"""

    def __init__(
        self,
        state: SessionState,
        engine: ReasoningEngine,
        input_queue: asyncio.Queue[str],
        ui: UI,
        *,
        exit_commands_enabled: bool = True,
    ) -> None:
        self.state = state
        self._engine = engine
        self._input_queue = input_queue
        self._ui = ui
        self._exit_commands_enabled = exit_commands_enabled
        self._closing = False

    async def handle_user_message(self, text: str) -> RoundOutcome:
        cleaned = text.strip()
        if not cleaned:
            return RoundOutcome(steps=0, stopped_by_tool=False)
        self.state.round_number += 1
        self.state.timing.record_input()
        self.state.messages.append(Message.user(cleaned))
        self._ui.show_user(cleaned)
        return await self._engine.run(cleaned)

    async def run_forever(self) -> None:
        while not self._closing:
            text = await self._input_queue.get()
            if self._exit_commands_enabled and text.strip().lower() in {
                "/exit",
                "/quit",
            }:
                self._closing = True
                break
            await self.handle_user_message(text)

    def request_close(self) -> None:
        self._closing = True
