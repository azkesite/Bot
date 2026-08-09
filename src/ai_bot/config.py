from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any


def _as_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True, slots=True)
class LLMSettings:
    api_key: str = ""
    base_url: str = ""
    planner_model: str = ""
    replyer_model: str = ""
    perception_model: str = ""
    timeout_seconds: float = 30.0
    max_retries: int = 2


@dataclass(frozen=True, slots=True)
class FeatureFlags:
    emotion: bool = True
    cognition: bool = True
    timing: bool = True
    user_profile: bool = True
    file_tools: bool = True
    context_summary: bool = True
    mcp: bool = False


@dataclass(frozen=True, slots=True)
class RuntimeSettings:
    max_agent_steps: int = 10
    max_consecutive_llm_failures: int = 3
    context_max_messages: int = 80
    context_max_chars: int = 40_000
    keep_recent_blocks: int = 16
    file_max_bytes: int = 1_048_576
    list_max_entries: int = 200
    wait_time_scale: float = 1.0


@dataclass(frozen=True, slots=True)
class BotConfig:
    bot_name: str = "BOT名称"
    persona: str = "角色设定/主要用途"
    llm: LLMSettings = field(default_factory=LLMSettings)
    features: FeatureFlags = field(default_factory=FeatureFlags)
    runtime: RuntimeSettings = field(default_factory=RuntimeSettings)
    data_dir: Path = Path(".bot_data")
    work_dir: Path = Path(".bot_data/workspace")

    @classmethod
    def load(cls, path: Path | None = None) -> BotConfig:
        data: dict[str, Any] = {}
        if path is not None:
            with path.open("rb") as file:
                data = tomllib.load(file)

        bot = data.get("bot", {})
        llm_data = data.get("llm", {})
        feature_data = data.get("features", {})
        runtime_data = data.get("runtime", {})
        paths = data.get("paths", {})

        llm = LLMSettings(
            api_key=str(llm_data.get("api_key", "")),
            base_url=str(llm_data.get("base_url", "")),
            planner_model=str(llm_data.get("planner_model", "")),
            replyer_model=str(llm_data.get("replyer_model", "")),
            perception_model=str(llm_data.get("perception_model", "")),
            timeout_seconds=float(llm_data.get("timeout_seconds", 30.0)),
            max_retries=int(llm_data.get("max_retries", 2)),
        )
        features = FeatureFlags(
            **{
                key: bool(feature_data.get(key, getattr(FeatureFlags(), key)))
                for key in FeatureFlags.__dataclass_fields__
            }
        )
        runtime = RuntimeSettings(
            **{
                key: type(getattr(RuntimeSettings(), key))(
                    runtime_data.get(key, getattr(RuntimeSettings(), key))
                )
                for key in RuntimeSettings.__dataclass_fields__
            }
        )
        config = cls(
            bot_name=str(bot.get("name", "BOT名称")),
            persona=str(bot.get("persona", "角色设定/主要用途")),
            llm=llm,
            features=features,
            runtime=runtime,
            data_dir=Path(paths.get("data_dir", ".bot_data")),
            work_dir=Path(paths.get("work_dir", ".bot_data/workspace")),
        )
        return config._with_environment()

    def _with_environment(self) -> BotConfig:
        env = os.environ
        llm = replace(
            self.llm,
            api_key=env.get("BOT_API_KEY", self.llm.api_key),
            base_url=env.get("BOT_BASE_URL", self.llm.base_url),
            planner_model=env.get("BOT_PLANNER_MODEL", self.llm.planner_model),
            replyer_model=env.get("BOT_REPLYER_MODEL", self.llm.replyer_model),
            perception_model=env.get(
                "BOT_PERCEPTION_MODEL", self.llm.perception_model
            ),
        )
        features = self.features
        for field_name in FeatureFlags.__dataclass_fields__:
            env_name = f"BOT_FEATURE_{field_name.upper()}"
            if env_name in env:
                features = replace(features, **{field_name: _as_bool(env[env_name])})
        return replace(
            self,
            bot_name=env.get("BOT_NAME", self.bot_name),
            persona=env.get("BOT_PERSONA", self.persona),
            llm=llm,
            features=features,
        )

    def validate_for_cli(self) -> list[str]:
        missing: list[str] = []
        for label, value in (
            ("BOT_API_KEY / llm.api_key", self.llm.api_key),
            ("BOT_BASE_URL / llm.base_url", self.llm.base_url),
            ("BOT_PLANNER_MODEL / llm.planner_model", self.llm.planner_model),
            ("BOT_REPLYER_MODEL / llm.replyer_model", self.llm.replyer_model),
            ("BOT_PERCEPTION_MODEL / llm.perception_model", self.llm.perception_model),
        ):
            if not value or value.startswith("请"):
                missing.append(label)
        return missing

