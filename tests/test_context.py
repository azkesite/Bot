from __future__ import annotations

import pytest

from ai_bot.config import FeatureFlags, RuntimeSettings
from ai_bot.context import ContextManager
from ai_bot.knowledge import KnowledgeStore
from ai_bot.models import LLMResponse, Message, SessionState, ToolCall, ToolResult
from ai_bot.prompt_manager import PromptManager
from tests.helpers import ScriptedLLM, make_config


@pytest.mark.asyncio
async def test_context_compaction_preserves_tool_pairs_and_summary(tmp_path):
    settings = RuntimeSettings(
        context_max_messages=5,
        context_max_chars=10_000,
        keep_recent_blocks=4,
    )
    features = FeatureFlags(
        emotion=False,
        cognition=False,
        timing=False,
        user_profile=False,
        file_tools=True,
        context_summary=True,
        mcp=False,
    )
    config = make_config(tmp_path, runtime=settings, features=features)
    llm = ScriptedLLM(
        [
            LLMResponse(
                '{"summary":"用户多次要求执行测试工具。","stable_user_facts":["用户偏好中文"]}'
            )
        ]
    )
    store = KnowledgeStore(config.data_dir / "facts.json")
    manager = ContextManager(llm, PromptManager(), store, config)
    state = SessionState()
    for index in range(6):
        call = ToolCall(f"call-{index}", "demo", {"n": index})
        result = ToolResult(call.id, call.name, f"result-{index}")
        state.messages.extend(
            [Message.user(f"问题 {index}"), Message.assistant_tool_calls([call]), Message.tool_result(result)]
        )

    compacted = await manager.maybe_compact(state)

    assert compacted
    assert state.summary == "用户多次要求执行测试工具。"
    call_ids = {
        call.id for message in state.messages for call in message.tool_calls
    }
    result_ids = {
        message.tool_call_id for message in state.messages if message.role == "tool"
    }
    assert call_ids == result_ids
    assert len(state.messages) <= settings.context_max_messages
    assert await store.retrieve("中文") == ["用户偏好中文"]


def test_context_removes_orphan_results_and_incomplete_calls():
    complete_call = ToolCall("ok", "demo", {})
    incomplete_call = ToolCall("missing", "demo", {})
    messages = [
        Message.tool_result(ToolResult("orphan", "demo", "x")),
        Message.assistant_tool_calls([incomplete_call]),
        Message.user("分隔"),
        Message.assistant_tool_calls([complete_call]),
        Message.tool_result(ToolResult("ok", "demo", "done")),
    ]

    blocks = ContextManager.build_complete_blocks(messages)
    flattened = [message for block in blocks for message in block.messages]

    assert not any(message.tool_call_id == "orphan" for message in flattened)
    assert not any(
        call.id == "missing" for message in flattened for call in message.tool_calls
    )
    assert any(call.id == "ok" for message in flattened for call in message.tool_calls)
    assert any(message.tool_call_id == "ok" for message in flattened)
