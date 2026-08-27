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
    language_learning: bool = True
    user_learning: bool = True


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
class LearningSettings:
    min_messages: int = 20
    min_interval_seconds: float = 60.0
    turn_batch_window_seconds: float = 0.2
    max_batch_messages: int = 100
    max_buffer_messages: int = 1000


@dataclass(frozen=True, slots=True)
class NapCatSettings:
    enabled: bool = False
    websocket_url: str = "ws://127.0.0.1:3001"
    access_token: str = ""
    connect_timeout_seconds: float = 10.0
    action_timeout_seconds: float = 15.0
    reconnect_min_seconds: float = 1.0
    reconnect_max_seconds: float = 30.0
    ignore_self_messages: bool = True


@dataclass(frozen=True, slots=True)
class BotConfig:
    bot_name: str = "BOT名称"
    persona: str = "角色设定/主要用途"
    llm: LLMSettings = field(default_factory=LLMSettings)
    features: FeatureFlags = field(default_factory=FeatureFlags)
    runtime: RuntimeSettings = field(default_factory=RuntimeSettings)
    learning: LearningSettings = field(default_factory=LearningSettings)
    napcat: NapCatSettings = field(default_factory=NapCatSettings)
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
        learning_data = data.get("learning", {})
        napcat_data = data.get("napcat", {})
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
        learning = LearningSettings(
            **{
                key: type(getattr(LearningSettings(), key))(
                    learning_data.get(key, getattr(LearningSettings(), key))
                )
                for key in LearningSettings.__dataclass_fields__
            }
        )
        napcat = NapCatSettings(
            enabled=bool(napcat_data.get("enabled", False)),
            websocket_url=str(
                napcat_data.get("websocket_url", "ws://127.0.0.1:3001")
            ),
            access_token=str(napcat_data.get("access_token", "")),
            connect_timeout_seconds=float(
                napcat_data.get("connect_timeout_seconds", 10.0)
            ),
            action_timeout_seconds=float(
                napcat_data.get("action_timeout_seconds", 15.0)
            ),
            reconnect_min_seconds=float(
                napcat_data.get("reconnect_min_seconds", 1.0)
            ),
            reconnect_max_seconds=float(
                napcat_data.get("reconnect_max_seconds", 30.0)
            ),
            ignore_self_messages=bool(
                napcat_data.get("ignore_self_messages", True)
            ),
        )
        config = cls(
            bot_name=str(bot.get("name", "BOT名称")),
            persona=str(bot.get("persona", "角色设定/主要用途")),
            llm=llm,
            features=features,
            runtime=runtime,
            learning=learning,
            napcat=napcat,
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
        napcat = replace(
            self.napcat,
            enabled=_as_bool(env["BOT_NAPCAT_ENABLED"])
            if "BOT_NAPCAT_ENABLED" in env
            else self.napcat.enabled,
            websocket_url=env.get(
                "BOT_NAPCAT_WEBSOCKET_URL", self.napcat.websocket_url
            ),
            access_token=env.get(
                "BOT_NAPCAT_ACCESS_TOKEN", self.napcat.access_token
            ),
        )
        learning = self.learning
        learning_env = {
            "min_messages": "BOT_LEARNING_MIN_MESSAGES",
            "min_interval_seconds": "BOT_LEARNING_MIN_INTERVAL_SECONDS",
            "turn_batch_window_seconds": "BOT_TURN_BATCH_WINDOW_SECONDS",
            "max_batch_messages": "BOT_LEARNING_MAX_BATCH_MESSAGES",
            "max_buffer_messages": "BOT_LEARNING_MAX_BUFFER_MESSAGES",
        }
        for field_name, env_name in learning_env.items():
            if env_name in env:
                current = getattr(learning, field_name)
                learning = replace(
                    learning,
                    **{field_name: type(current)(env[env_name])},
                )
        return replace(
            self,
            bot_name=env.get("BOT_NAME", self.bot_name),
            persona=env.get("BOT_PERSONA", self.persona),
            llm=llm,
            features=features,
            learning=learning,
            napcat=napcat,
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

    def validate_for_napcat(self) -> list[str]:
        missing = self.validate_for_cli()
        if not self.napcat.enabled:
            missing.append("napcat.enabled / BOT_NAPCAT_ENABLED")
        if not self.napcat.websocket_url.startswith(("ws://", "wss://")):
            missing.append(
                "napcat.websocket_url / BOT_NAPCAT_WEBSOCKET_URL（必须为 ws/wss）"
            )
        if self.napcat.connect_timeout_seconds <= 0:
            missing.append("napcat.connect_timeout_seconds（必须大于 0）")
        if self.napcat.action_timeout_seconds <= 0:
            missing.append("napcat.action_timeout_seconds（必须大于 0）")
        if (
            self.napcat.reconnect_min_seconds <= 0
            or self.napcat.reconnect_max_seconds
            < self.napcat.reconnect_min_seconds
        ):
            missing.append("napcat 重连间隔（必须满足 0 < min <= max）")
        if self.learning.min_messages <= 0:
            missing.append("learning.min_messages（必须大于 0）")
        if self.learning.min_interval_seconds < 0:
            missing.append("learning.min_interval_seconds（不能小于 0）")
        if self.learning.turn_batch_window_seconds < 0:
            missing.append("learning.turn_batch_window_seconds（不能小于 0）")
        if self.learning.max_batch_messages < self.learning.min_messages:
            missing.append("learning.max_batch_messages（不能小于 min_messages）")
        if self.learning.max_buffer_messages < self.learning.max_batch_messages:
            missing.append("learning.max_buffer_messages（不能小于 max_batch_messages）")
        return missing
