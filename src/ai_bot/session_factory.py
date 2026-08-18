from __future__ import annotations

import asyncio
import hashlib
from dataclasses import replace
from pathlib import Path
from typing import Protocol

from ai_bot.channels.models import ChannelAddress
from ai_bot.config import BotConfig
from ai_bot.context import ContextManager
from ai_bot.knowledge import KnowledgeStore
from ai_bot.llm import LLMClient
from ai_bot.models import SessionState
from ai_bot.perception import PerceptionService
from ai_bot.planner import Planner, Replyer
from ai_bot.prompt_manager import PromptManager
from ai_bot.reasoning_engine import ReasoningEngine
from ai_bot.runtime import SessionRuntime
from ai_bot.session_manager import MessageSession
from ai_bot.tools import ToolContext, ToolExecutor, ToolRegistry
from ai_bot.ui import ScopedUI, UI


class ChannelSender(Protocol):
    async def send_message(self, address: ChannelAddress, text: str) -> None: ...


class AgentSessionFactory:
    """为每个 QQ sessionId 组装完全隔离的 Agent Runtime。"""

    def __init__(
        self,
        *,
        config: BotConfig,
        llm: LLMClient,
        prompts: PromptManager,
        registry: ToolRegistry,
        sender: ChannelSender,
        ui: UI,
    ) -> None:
        self._config = config
        self._llm = llm
        self._prompts = prompts
        self._registry = registry
        self._sender = sender
        self._ui = ui
        self._planner = Planner(llm, prompts, config)
        self._replyer = Replyer(llm, prompts, config)

    async def create(
        self, session_id: str, address: ChannelAddress
    ) -> MessageSession:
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

        state = SessionState()
        message_queue: asyncio.Queue[str] = asyncio.Queue()
        session_ui = ScopedUI(self._ui, session_id)
        knowledge = KnowledgeStore(session_data_dir / "user_features.json")
        perception = PerceptionService(
            self._llm, self._prompts, knowledge, session_config
        )
        context_manager = ContextManager(
            self._llm, self._prompts, knowledge, session_config
        )

        async def deliver(text: str) -> None:
            await self._sender.send_message(address, text)

        tool_context = ToolContext(
            state=state,
            replyer=self._replyer,
            input_queue=message_queue,
            work_dir=session_work_dir,
            runtime=session_config.runtime,
            message_sender=deliver,
            exit_commands_enabled=False,
        )
        engine = ReasoningEngine(
            state=state,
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
            state,
            engine,
            message_queue,
            session_ui,
            exit_commands_enabled=False,
        )
        return MessageSession(
            session_id=session_id,
            address=address,
            runtime=runtime,
            message_queue=message_queue,
        )
