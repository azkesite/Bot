from __future__ import annotations

import asyncio
import hashlib
from dataclasses import replace
from typing import Protocol

from ai_bot.channels.models import ChannelAddress
from ai_bot.config import BotConfig
from ai_bot.context import ContextManager
from ai_bot.knowledge import KnowledgeStore
from ai_bot.learning import (
    LanguageLearningService,
    LearningDatabase,
    UserLearningService,
)
from ai_bot.llm import LLMClient
from ai_bot.perception import PerceptionService
from ai_bot.planner import Planner, Replyer
from ai_bot.prompt_manager import PromptManager
from ai_bot.reasoning_engine import ReasoningEngine
from ai_bot.runtime import SessionRuntime
from ai_bot.session_manager import ChatSession
from ai_bot.tools import ToolContext, ToolExecutor, ToolRegistry
from ai_bot.ui import ScopedUI, UI


class ChannelSender(Protocol):
    async def send_message(self, address: ChannelAddress, text: str) -> None: ...


class AgentSessionFactory:
    """依据 ChatSession 为每个 QQ sessionId 组装隔离 Runtime。"""

    def __init__(
        self,
        *,
        config: BotConfig,
        llm: LLMClient,
        prompts: PromptManager,
        registry: ToolRegistry,
        sender: ChannelSender,
        ui: UI,
        learning_database: LearningDatabase | None = None,
        language_learner: LanguageLearningService | None = None,
        user_learner: UserLearningService | None = None,
    ) -> None:
        self._config = config
        self._llm = llm
        self._prompts = prompts
        self._registry = registry
        self._sender = sender
        self._ui = ui
        self._learning_database = learning_database
        self._language_learner = language_learner
        self._user_learner = user_learner
        self._planner = Planner(llm, prompts, config)
        self._replyer = Replyer(llm, prompts, config)

    async def create_runtime(self, session: ChatSession) -> SessionRuntime:
        session_id = session.session_id
        address = session.address
        storage_key = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:24]
        session_data_dir = self._config.data_dir.resolve() / "sessions" / storage_key
        session_work_dir = self._config.work_dir.resolve() / storage_key
        session_data_dir.mkdir(parents=True, exist_ok=True)
        session_work_dir.mkdir(parents=True, exist_ok=True)
        session_config = replace(
            self._config,
            data_dir=session_data_dir,
            work_dir=session_work_dir,
        )

        session_ui = ScopedUI(self._ui, session_id)
        legacy_knowledge = KnowledgeStore(session_data_dir / "session_facts.json")
        perception = PerceptionService(
            self._llm,
            self._prompts,
            legacy_knowledge,
            session_config,
            learning_database=self._learning_database,
            session_id=session_id,
        )
        context_manager = ContextManager(
            self._llm, self._prompts, legacy_knowledge, session_config
        )

        async def deliver(text: str) -> None:
            await self._sender.send_message(address, text)

        tool_context = ToolContext(
            state=session.state,
            replyer=self._replyer,
            input_queue=asyncio.Queue(),
            work_dir=session_work_dir,
            runtime=session_config.runtime,
            message_sender=deliver,
            exit_commands_enabled=False,
        )
        engine = ReasoningEngine(
            state=session.state,
            planner=self._planner,
            perception=perception,
            context_manager=context_manager,
            registry=self._registry,
            executor=ToolExecutor(self._registry),
            tool_context=tool_context,
            ui=session_ui,
            config=session_config,
        )
        runtime = SessionRuntime(
            session.state,
            engine,
            None,
            session_ui,
            session_id=session_id,
            exit_commands_enabled=False,
            learning=session_config.learning,
            language_learner=self._language_learner,
            user_learner=self._user_learner,
            language_learning_enabled=session_config.features.language_learning,
            user_learning_enabled=session_config.features.user_learning,
        )
        tool_context.turn_source = runtime.next_turn
        return runtime
