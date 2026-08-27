from __future__ import annotations

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from ai_bot.channels.models import GroupInfo, SenderInfo, SessionMessage
from ai_bot.config import LearningSettings
from ai_bot.models import LLMResponse, ToolCall
from ai_bot.prompt_manager import PromptManager
from ai_bot.session_factory import AgentSessionFactory
from ai_bot.session_manager import SessionManager
from ai_bot.tools import ToolRegistry, register_builtin_tools
from ai_bot.ui import NullUI
from tests.helpers import ScriptedLLM, make_config


@pytest.mark.asyncio
async def test_real_factory_uses_chat_session_state_and_processes_original_message(
    tmp_path,
):
    config = replace(
        make_config(tmp_path),
        learning=LearningSettings(turn_batch_window_seconds=0),
    )
    llm = ScriptedLLM(
        [LLMResponse("结束", [ToolCall("stop", "stop", {})])]
    )
    registry = ToolRegistry()
    register_builtin_tools(registry, include_files=False)
    factory = AgentSessionFactory(
        config=config,
        llm=llm,
        prompts=PromptManager(),
        registry=registry,
        sender=AsyncMock(),
        ui=NullUI(),
    )
    manager = SessionManager(factory)
    incoming = SessionMessage(
        "message-1",
        "你好",
        SenderInfo("1000", nickname="群友"),
        GroupInfo("88"),
    )

    session = await manager.dispatch(incoming)
    async with asyncio.timeout(1):
        while session.state.round_number < 1:
            await asyncio.sleep(0)

    runtime = manager.get_runtime("group:88")
    assert runtime is not None
    assert runtime.state is session.state
    user_message = next(item for item in session.state.messages if item.role == "user")
    assert user_message.content == "[群友，QQ:1000] 你好"
    assert user_message.source_message_id == "message-1"
    assert user_message.sender_id == "1000"
    await manager.aclose()
