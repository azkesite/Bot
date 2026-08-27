from __future__ import annotations

import asyncio
import logging
from collections.abc import Coroutine
from typing import Any

from ai_bot.config import BotConfig
from ai_bot.knowledge import KnowledgeStore
from ai_bot.learning import LearningContext, LearningDatabase
from ai_bot.llm import LLMClient, LLMError
from ai_bot.models import PerceptionSnapshot, SessionState
from ai_bot.prompt_manager import PromptManager

logger = logging.getLogger(__name__)


class PerceptionService:
    def __init__(
        self,
        llm: LLMClient,
        prompts: PromptManager,
        knowledge: KnowledgeStore,
        config: BotConfig,
        *,
        learning_database: LearningDatabase | None = None,
        session_id: str = "",
    ) -> None:
        self._llm = llm
        self._prompts = prompts
        self._knowledge = knowledge
        self._config = config
        self._learning_database = learning_database
        self._session_id = session_id

    async def refresh(
        self,
        state: SessionState,
        latest_user_text: str,
        participant_ids: tuple[str, ...] = (),
    ) -> PerceptionSnapshot:
        """四类感知并行刷新；新快照会整体替换旧快照。"""

        emotion_task = self._optional(
            "情绪分析",
            self._config.features.emotion,
            self._analyze("emotion", latest_user_text),
        )
        cognition_task = self._optional(
            "意图分析",
            self._config.features.cognition,
            self._analyze("cognition", latest_user_text),
        )
        timing_task = self._optional(
            "Timing",
            self._config.features.timing,
            self._timing(state),
        )
        profile_task = self._optional(
            "用户特征",
            self._config.features.user_profile,
            self._user_features(latest_user_text),
        )
        learned_task = self._learned_context(latest_user_text, participant_ids)
        emotion, cognition, timing, legacy_features, learned = await asyncio.gather(
            emotion_task, cognition_task, timing_task, profile_task, learned_task
        )
        user_parts = [part for part in (legacy_features, *learned.user_facts) if part]
        snapshot = PerceptionSnapshot(
            emotion=emotion,
            cognition=cognition,
            timing=timing,
            user_features="；".join(user_parts) or "未检索到相关稳定特征",
            expressions="；".join(learned.expressions) or "未学习到当前群表达风格",
            jargon="；".join(learned.jargon) or "未学习到当前群黑话",
        )
        state.perception = snapshot
        return snapshot

    async def _optional(
        self, module: str, enabled: bool, operation: Coroutine[Any, Any, str]
    ) -> str:
        if not enabled:
            operation.close() if hasattr(operation, "close") else None
            return "未启用"
        try:
            return await operation
        except LLMError as exc:
            logger.error("PerceptionService.%s 失败：%s", module, exc)
            return f"分析失败：{exc}"
        except (OSError, ValueError, TypeError) as exc:
            logger.error("PerceptionService.%s 失败：%s", module, exc)
            return f"分析失败：{exc}"
        except Exception as exc:  # 独立感知模块的故障隔离边界。
            logger.exception("PerceptionService.%s 出现未预期错误：%s", module, exc)
            return f"分析失败：{type(exc).__name__}"

    async def _analyze(self, prompt_name: str, user_text: str) -> str:
        prompt = self._prompts.render(prompt_name, persona=self._config.persona)
        response = await self._llm.complete(
            model=self._config.llm.perception_model,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": user_text},
            ],
            temperature=0.1,
        )
        return response.content.strip() or "无明确结论"

    async def _timing(self, state: SessionState) -> str:
        return state.timing.describe()

    async def _user_features(self, topic: str) -> str:
        facts = await self._knowledge.retrieve(topic)
        return "；".join(facts) if facts else "未检索到相关稳定特征"

    async def _learned_context(
        self, topic: str, participant_ids: tuple[str, ...]
    ) -> LearningContext:
        if self._learning_database is None:
            return LearningContext()
        try:
            return await self._learning_database.retrieve(
                self._session_id,
                participant_ids,
                topic,
            )
        except (OSError, ValueError, TypeError) as exc:
            logger.error("PerceptionService.学习知识检索失败：%s", exc)
            return LearningContext()
