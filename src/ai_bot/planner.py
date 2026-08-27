from __future__ import annotations

from ai_bot.config import BotConfig
from ai_bot.llm import LLMClient
from ai_bot.models import Message, PlannerAction, SessionState
from ai_bot.prompt_manager import PromptManager


class Planner:
    def __init__(
        self, llm: LLMClient, prompts: PromptManager, config: BotConfig
    ) -> None:
        self._llm = llm
        self._prompts = prompts
        self._config = config

    async def decide(
        self, state: SessionState, tool_schemas: list[dict[str, object]]
    ) -> PlannerAction:
        system = self._prompts.render(
            "planner",
            bot_name=self._config.bot_name,
            persona=self._config.persona,
            perception=state.perception.as_prompt(),
            summary=state.summary or "暂无",
        )
        messages = [{"role": "system", "content": system}]
        messages.extend(message.to_llm_dict() for message in state.messages)
        response = await self._llm.complete(
            model=self._config.llm.planner_model,
            messages=messages,
            tools=tool_schemas,
            temperature=0.1,
        )
        if response.tool_calls:
            names = "、".join(call.name for call in response.tool_calls)
            summary = f"计划调用工具：{names}"
        else:
            summary = "Planner 未选择工具，将重新规划"
        return PlannerAction(
            calls=response.tool_calls,
            internal_text=response.content,
            summary=summary,
        )


class Replyer:
    def __init__(
        self, llm: LLMClient, prompts: PromptManager, config: BotConfig
    ) -> None:
        self._llm = llm
        self._prompts = prompts
        self._config = config

    async def generate(
        self,
        reason: str,
        history: list[Message],
        *,
        knowledge_context: str = "暂无",
    ) -> str:
        system = self._prompts.render(
            "replyer",
            bot_name=self._config.bot_name,
            persona=self._config.persona,
            reason=reason,
            knowledge_context=knowledge_context,
        )
        messages = [{"role": "system", "content": system}]
        messages.extend(message.to_llm_dict() for message in history)
        response = await self._llm.complete(
            model=self._config.llm.replyer_model,
            messages=messages,
            temperature=0.6,
        )
        reply = response.content.strip()
        if not reply:
            raise ValueError("Replyer 返回了空回复")
        return reply
