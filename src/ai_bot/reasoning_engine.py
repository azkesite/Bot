from __future__ import annotations

import logging
from dataclasses import dataclass

from ai_bot.channels.models import Turn
from ai_bot.config import BotConfig
from ai_bot.context import ContextManager
from ai_bot.llm import LLMError
from ai_bot.models import Message, SessionState, ToolResult
from ai_bot.perception import PerceptionService
from ai_bot.planner import Planner
from ai_bot.tools.registry import ToolContext, ToolExecutor, ToolRegistry
from ai_bot.ui import UI

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RoundOutcome:
    steps: int
    stopped_by_tool: bool
    failure_limit_reached: bool = False
    step_limit_reached: bool = False


class ReasoningEngine:
    def __init__(
        self,
        *,
        state: SessionState,
        planner: Planner,
        perception: PerceptionService,
        context_manager: ContextManager,
        registry: ToolRegistry,
        executor: ToolExecutor,
        tool_context: ToolContext,
        ui: UI,
        config: BotConfig,
    ) -> None:
        self.state = state
        self._planner = planner
        self._perception = perception
        self._context_manager = context_manager
        self._registry = registry
        self._executor = executor
        self._tool_context = tool_context
        self._ui = ui
        self._config = config

    async def run(
        self, latest_user_text: str, *, turn: Turn | None = None
    ) -> RoundOutcome:
        participant_ids = turn.participant_ids if turn is not None else ()
        snapshot = await self._perception.refresh(
            self.state, latest_user_text, participant_ids
        )
        self._ui.show_perception(snapshot)
        consecutive_failures = 0
        settings = self._config.runtime

        for step in range(1, settings.max_agent_steps + 1):
            try:
                action = await self._planner.decide(
                    self.state, self._registry.schemas()
                )
                consecutive_failures = 0
            except LLMError as exc:
                consecutive_failures += 1
                logger.error("ReasoningEngine.Planner 请求失败：%s", exc)
                self._ui.show_error(
                    f"Planner 请求失败（连续 {consecutive_failures}/"
                    f"{settings.max_consecutive_llm_failures} 次）：{exc}"
                )
                if consecutive_failures >= settings.max_consecutive_llm_failures:
                    return RoundOutcome(step, False, failure_limit_reached=True)
                continue
            except (ValueError, TypeError, KeyError) as exc:
                logger.error("ReasoningEngine.Planner 响应不可用：%s", exc)
                self._ui.show_error(f"Planner 响应不可用：{exc}")
                return RoundOutcome(step, False)

            self._ui.show_action(action.summary)
            if not action.calls:
                self.state.messages.append(
                    Message(
                        role="assistant",
                        content=action.internal_text,
                        visibility="internal",
                    )
                )
                await self._context_manager.maybe_compact(self.state)
                continue

            results: list[ToolResult] = []
            for call in action.calls:
                result = await self._executor.execute(call, self._tool_context)
                results.append(result)

            # 调用与所有结果一次性入历史，避免并发取消留下半个协议块。
            self.state.messages.append(
                Message.assistant_tool_calls(action.calls, action.internal_text)
            )
            self.state.messages.extend(Message.tool_result(result) for result in results)

            should_stop = False
            refresh_needed = False
            for result in results:
                if result.user_visible:
                    self.state.timing.record_reply()
                    self._ui.show_reply(self._config.bot_name, result.content)
                else:
                    self._ui.show_tool_result(result)
                if result.model_failure:
                    consecutive_failures += 1
                if result.incoming_user_message is not None:
                    latest_user_text = result.incoming_user_message
                    self.state.timing.record_input()
                    self.state.messages.append(Message.user(latest_user_text))
                    self._ui.show_user(latest_user_text)
                    refresh_needed = True
                if result.incoming_turn is not None:
                    turn = result.incoming_turn
                    latest_user_text = turn.to_agent_text()
                    participant_ids = turn.participant_ids
                    for incoming in turn.messages:
                        self.state.timing.record_input()
                        self.state.messages.append(
                            Message.user(
                                incoming.to_agent_text(),
                                source_message_id=incoming.message_id,
                                sender_id=incoming.user_id,
                                session_id=incoming.session_id,
                            )
                        )
                        self._ui.show_user(incoming.to_agent_text())
                    refresh_needed = True
                refresh_needed = refresh_needed or result.important
                should_stop = should_stop or result.should_stop

            if consecutive_failures >= settings.max_consecutive_llm_failures:
                self._ui.show_error("连续模型失败达到阈值，已结束当前推理轮。")
                await self._context_manager.maybe_compact(self.state)
                return RoundOutcome(step, False, failure_limit_reached=True)

            await self._context_manager.maybe_compact(self.state)
            if should_stop:
                return RoundOutcome(step, True)
            if refresh_needed:
                snapshot = await self._perception.refresh(
                    self.state, latest_user_text, participant_ids
                )
                self._ui.show_perception(snapshot)

        self._ui.show_error("达到最大内部思考次数，已结束当前推理轮。")
        return RoundOutcome(
            settings.max_agent_steps,
            False,
            step_limit_reached=True,
        )
