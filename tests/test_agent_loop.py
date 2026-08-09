from __future__ import annotations

import asyncio

import pytest

from ai_bot.context import ContextManager
from ai_bot.knowledge import KnowledgeStore
from ai_bot.llm import LLMNetworkError
from ai_bot.models import LLMResponse, Message, SessionState, ToolCall
from ai_bot.perception import PerceptionService
from ai_bot.planner import Planner, Replyer
from ai_bot.prompt_manager import PromptManager
from ai_bot.reasoning_engine import ReasoningEngine
from ai_bot.runtime import SessionRuntime
from ai_bot.tools import ToolContext, ToolExecutor, ToolRegistry, register_builtin_tools
from ai_bot.ui import NullUI
from tests.helpers import ScriptedLLM, make_config


def build_runtime(tmp_path, llm, *, runtime_settings=None):
    config = make_config(tmp_path, runtime=runtime_settings)
    prompts = PromptManager()
    knowledge = KnowledgeStore(config.data_dir / "facts.json")
    state = SessionState()
    queue: asyncio.Queue[str] = asyncio.Queue()
    planner = Planner(llm, prompts, config)
    replyer = Replyer(llm, prompts, config)
    registry = ToolRegistry()
    register_builtin_tools(registry, include_files=True)
    tool_context = ToolContext(
        state, replyer, queue, config.work_dir, config.runtime
    )
    ui = NullUI()
    engine = ReasoningEngine(
        state=state,
        planner=planner,
        perception=PerceptionService(llm, prompts, knowledge, config),
        context_manager=ContextManager(llm, prompts, knowledge, config),
        registry=registry,
        executor=ToolExecutor(registry),
        tool_context=tool_context,
        ui=ui,
        config=config,
    )
    return SessionRuntime(state, engine, queue, ui), queue


@pytest.mark.asyncio
async def test_send_message_result_is_written_back_and_planner_continues(tmp_path):
    llm = ScriptedLLM(
        [
            LLMResponse(
                "回复用户",
                [ToolCall("send-1", "send_message", {"reason": "回答问候"})],
            ),
            LLMResponse("你好，我在。"),
            LLMResponse("结束", [ToolCall("stop-1", "stop", {})]),
        ]
    )
    runtime, _ = build_runtime(tmp_path, llm)

    outcome = await runtime.handle_user_message("你好")

    assert outcome.stopped_by_tool is True
    send_result = next(
        message
        for message in runtime.state.messages
        if message.role == "tool" and message.tool_call_id == "send-1"
    )
    assert send_result.content == "你好，我在。"
    assert len(llm.calls) == 3
    assert any(
        message.get("role") == "tool" and message.get("content") == "你好，我在。"
        for message in llm.calls[-1]["messages"]
    )


@pytest.mark.asyncio
async def test_wait_input_wakes_agent_and_becomes_user_message(tmp_path):
    llm = ScriptedLLM(
        [
            LLMResponse("等待", [ToolCall("wait-1", "wait", {"seconds": 30})]),
            LLMResponse("结束", [ToolCall("stop-1", "stop", {})]),
        ]
    )
    runtime, queue = build_runtime(tmp_path, llm)
    task = asyncio.create_task(runtime.handle_user_message("等我补充"))
    await asyncio.sleep(0)
    await queue.put("这是补充内容")

    outcome = await asyncio.wait_for(task, timeout=1)

    assert outcome.stopped_by_tool
    assert any(
        message.role == "tool"
        and message.tool_call_id == "wait-1"
        and message.content == "用户说：这是补充内容"
        for message in runtime.state.messages
    )
    assert any(
        message.role == "user" and message.content == "这是补充内容"
        for message in runtime.state.messages
    )


@pytest.mark.asyncio
async def test_wait_timeout_returns_result_then_planner_can_stop(tmp_path):
    from ai_bot.config import RuntimeSettings

    settings = RuntimeSettings(wait_time_scale=0.001)
    llm = ScriptedLLM(
        [
            LLMResponse("等待", [ToolCall("wait-1", "wait", {"seconds": 5})]),
            LLMResponse("超时后结束", [ToolCall("stop-1", "stop", {})]),
        ]
    )
    runtime, _ = build_runtime(tmp_path, llm, runtime_settings=settings)

    outcome = await runtime.handle_user_message("稍等")

    assert outcome.stopped_by_tool
    assert any(
        message.role == "tool" and "等待已超时" in message.content
        for message in runtime.state.messages
    )
    assert len(llm.calls) == 2


@pytest.mark.asyncio
async def test_wait_does_not_swallow_global_exit_command(tmp_path):
    llm = ScriptedLLM(
        [LLMResponse("等待", [ToolCall("wait-1", "wait", {"seconds": 30})])]
    )
    runtime, queue = build_runtime(tmp_path, llm)
    task = asyncio.create_task(runtime.handle_user_message("开始等待"))
    await asyncio.sleep(0)
    await queue.put("/exit")

    outcome = await asyncio.wait_for(task, timeout=1)

    assert outcome.stopped_by_tool
    assert await queue.get() == "/exit"


@pytest.mark.asyncio
async def test_stop_does_not_prevent_next_user_round(tmp_path):
    llm = ScriptedLLM(
        [
            LLMResponse("", [ToolCall("stop-1", "stop", {})]),
            LLMResponse("", [ToolCall("stop-2", "stop", {})]),
        ]
    )
    runtime, _ = build_runtime(tmp_path, llm)

    first = await runtime.handle_user_message("第一条")
    second = await runtime.handle_user_message("第二条")

    assert first.stopped_by_tool and second.stopped_by_tool
    assert runtime.state.round_number == 2
    assert [m.content for m in runtime.state.messages if m.role == "user"] == [
        "第一条",
        "第二条",
    ]


@pytest.mark.asyncio
async def test_consecutive_planner_failures_end_round(tmp_path):
    from ai_bot.config import RuntimeSettings

    settings = RuntimeSettings(
        max_agent_steps=20,
        max_consecutive_llm_failures=2,
    )
    llm = ScriptedLLM(
        [LLMNetworkError("断网 1"), LLMNetworkError("断网 2")]
    )
    runtime, _ = build_runtime(tmp_path, llm, runtime_settings=settings)

    outcome = await runtime.handle_user_message("测试失败保护")

    assert outcome.failure_limit_reached
    assert outcome.steps == 2
    assert len(llm.calls) == 2
