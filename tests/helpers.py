from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ai_bot.config import BotConfig, FeatureFlags, LLMSettings, RuntimeSettings
from ai_bot.llm import LLMError
from ai_bot.models import LLMResponse


class ScriptedLLM:
    def __init__(self, responses: list[LLMResponse | LLMError]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    async def complete(
        self,
        *,
        model: str,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        self.calls.append(
            {"model": model, "messages": list(messages), "tools": tools}
        )
        if not self.responses:
            raise AssertionError("ScriptedLLM 没有剩余响应")
        response = self.responses.pop(0)
        if isinstance(response, LLMError):
            raise response
        return response

    async def aclose(self) -> None:
        self.closed = True


def make_config(
    tmp_path: Path,
    *,
    runtime: RuntimeSettings | None = None,
    features: FeatureFlags | None = None,
) -> BotConfig:
    return BotConfig(
        bot_name="测试 Bot",
        persona="简洁可靠的测试助手",
        llm=LLMSettings(
            api_key="test",
            base_url="https://example.invalid/v1",
            planner_model="planner",
            replyer_model="replyer",
            perception_model="perception",
            max_retries=0,
        ),
        features=features
        or FeatureFlags(
            emotion=False,
            cognition=False,
            timing=False,
            user_profile=False,
            file_tools=True,
            context_summary=False,
            mcp=False,
        ),
        runtime=runtime or RuntimeSettings(),
        data_dir=tmp_path / "data",
        work_dir=tmp_path / "workspace",
    )
