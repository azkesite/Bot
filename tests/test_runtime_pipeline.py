from __future__ import annotations

import asyncio

import pytest

from ai_bot.channels.models import GroupInfo, SenderInfo, SessionMessage, WakeCommand
from ai_bot.config import LearningSettings, RuntimeSettings
from ai_bot.models import SessionState, ToolCall
from ai_bot.reasoning_engine import RoundOutcome
from ai_bot.runtime import SessionRuntime
from ai_bot.tools import ToolContext, ToolExecutor, ToolRegistry, register_builtin_tools
from ai_bot.ui import NullUI


class RecordingEngine:
    def __init__(self) -> None:
        self.turns = []
        self.called = asyncio.Event()

    async def run(self, text, *, turn=None):
        self.turns.append((text, turn))
        self.called.set()
        return RoundOutcome(1, True)


class RecordingLearner:
    def __init__(self, gate: asyncio.Event | None = None) -> None:
        self.calls: list[tuple[str, tuple[SessionMessage, ...]]] = []
        self.started = asyncio.Event()
        self.gate = gate

    async def learn(
        self, session_id: str, messages: tuple[SessionMessage, ...]
    ) -> None:
        self.calls.append((session_id, messages))
        self.started.set()
        if self.gate is not None:
            await self.gate.wait()


class UnusedReplyer:
    async def generate(self, reason, history, **kwargs):
        raise AssertionError("wait 测试不应调用 Replyer")


def group_message(index: int, group_id: str = "88") -> SessionMessage:
    return SessionMessage(
        message_id=str(index),
        text=f"群消息 {index}",
        sender=SenderInfo(str(1000 + index), nickname=f"成员{index}"),
        group_info=GroupInfo(group_id),
    )


def private_message(index: int, user_id: str = "1000") -> SessionMessage:
    return SessionMessage(
        message_id=str(index),
        text=f"私聊 {index}",
        sender=SenderInfo(user_id, nickname="好友"),
    )


@pytest.mark.asyncio
async def test_message_cache_keeps_original_message_and_deduplicates_id():
    engine = RecordingEngine()
    runtime = SessionRuntime(
        SessionState(),
        engine,  # type: ignore[arg-type]
        None,
        NullUI(),
        session_id="group:88",
        learning=LearningSettings(turn_batch_window_seconds=0),
    )
    original = group_message(1)
    conflicting_duplicate = SessionMessage(
        "1",
        "不同内容",
        SenderInfo("2000"),
        GroupInfo("88"),
    )

    assert await runtime.accept_message(original)
    assert not await runtime.accept_message(conflicting_duplicate)
    assert runtime.message_cache["1"] is original
    assert runtime.wake_queue.qsize() == 1


@pytest.mark.asyncio
async def test_main_loop_batches_messages_into_one_ordered_turn():
    engine = RecordingEngine()
    runtime = SessionRuntime(
        SessionState(),
        engine,  # type: ignore[arg-type]
        None,
        NullUI(),
        session_id="group:88",
        learning=LearningSettings(turn_batch_window_seconds=0.02),
    )
    main_task = asyncio.create_task(runtime.main_loop())
    messages = [group_message(index) for index in range(3)]

    for message in messages:
        await runtime.accept_message(message)
    turn = await asyncio.wait_for(runtime.next_turn(), timeout=1)

    assert turn.messages == tuple(messages)
    assert all(
        actual is expected for actual, expected in zip(turn.messages, messages)
    )
    assert runtime.message_cache == {}
    runtime.request_close()
    await asyncio.wait_for(main_task, timeout=1)


@pytest.mark.asyncio
async def test_reasoning_loop_records_metadata_and_keeps_runtime_state_isolated():
    first_engine = RecordingEngine()
    second_engine = RecordingEngine()
    first = SessionRuntime(
        SessionState(),
        first_engine,  # type: ignore[arg-type]
        None,
        NullUI(),
        session_id="group:1",
        learning=LearningSettings(turn_batch_window_seconds=0),
    )
    second = SessionRuntime(
        SessionState(),
        second_engine,  # type: ignore[arg-type]
        None,
        NullUI(),
        session_id="private:2",
        learning=LearningSettings(turn_batch_window_seconds=0),
    )
    first.start()
    second.start()
    group = group_message(10, group_id="1")
    private = private_message(20, user_id="2")

    await asyncio.gather(first.accept_message(group), second.accept_message(private))
    await asyncio.wait_for(first_engine.called.wait(), timeout=1)
    await asyncio.wait_for(second_engine.called.wait(), timeout=1)

    assert first.state is not second.state
    assert [message.source_message_id for message in first.state.messages] == ["10"]
    assert [message.sender_id for message in second.state.messages] == ["2"]
    assert first_engine.turns[0][1].messages == (group,)
    assert second_engine.turns[0][1].messages == (private,)
    await asyncio.gather(first.aclose(), second.aclose())


@pytest.mark.asyncio
async def test_wait_source_consumes_turn_without_reasoning_consumer():
    engine = RecordingEngine()
    runtime = SessionRuntime(
        SessionState(),
        engine,  # type: ignore[arg-type]
        None,
        NullUI(),
        session_id="private:2",
        learning=LearningSettings(turn_batch_window_seconds=0),
    )
    main_task = asyncio.create_task(runtime.main_loop())
    incoming = private_message(1, user_id="2")

    await runtime.accept_message(incoming)
    turn = await asyncio.wait_for(runtime.next_turn(), timeout=1)

    assert turn.messages == (incoming,)
    assert engine.turns == []
    runtime.request_close()
    await asyncio.wait_for(main_task, timeout=1)


@pytest.mark.asyncio
async def test_wait_tool_is_woken_by_runtime_turn_and_does_not_duplicate(tmp_path):
    engine = RecordingEngine()
    runtime = SessionRuntime(
        SessionState(),
        engine,  # type: ignore[arg-type]
        None,
        NullUI(),
        session_id="private:2",
        learning=LearningSettings(turn_batch_window_seconds=0),
    )
    main_task = asyncio.create_task(runtime.main_loop())
    registry = ToolRegistry()
    register_builtin_tools(registry, include_files=False)
    context = ToolContext(
        state=runtime.state,
        replyer=UnusedReplyer(),  # type: ignore[arg-type]
        input_queue=asyncio.Queue(),
        work_dir=tmp_path,
        runtime=RuntimeSettings(wait_time_scale=0.1),
        exit_commands_enabled=False,
        turn_source=runtime.next_turn,
    )
    waiting = asyncio.create_task(
        ToolExecutor(registry).execute(
            ToolCall("wait", "wait", {"seconds": 5}), context
        )
    )

    incoming = private_message(1, user_id="2")
    await runtime.accept_message(incoming)
    result = await asyncio.wait_for(waiting, timeout=1)

    assert result.incoming_turn is not None
    assert result.incoming_turn.messages == (incoming,)
    assert engine.turns == []
    assert runtime.turn_queue.empty()
    runtime.request_close()
    await asyncio.wait_for(main_task, timeout=1)


@pytest.mark.asyncio
async def test_twenty_messages_and_sixty_seconds_start_two_group_learners():
    current_time = [0.0]
    gate = asyncio.Event()
    language = RecordingLearner(gate)
    users = RecordingLearner(gate)
    engine = RecordingEngine()
    settings = LearningSettings(
        min_messages=20,
        min_interval_seconds=60,
        turn_batch_window_seconds=0,
        max_batch_messages=100,
        max_buffer_messages=1000,
    )
    runtime = SessionRuntime(
        SessionState(),
        engine,  # type: ignore[arg-type]
        None,
        NullUI(),
        session_id="group:88",
        learning=settings,
        language_learner=language,
        user_learner=users,
        language_learning_enabled=True,
        user_learning_enabled=True,
        clock=lambda: current_time[0],
    )
    runtime.start()

    for index in range(19):
        await runtime.accept_message(group_message(index))
    await asyncio.wait_for(engine.called.wait(), timeout=1)
    await asyncio.sleep(0)
    assert language.calls == []
    assert users.calls == []

    await runtime.accept_message(group_message(19))
    async with asyncio.timeout(1):
        while runtime.pending_language_messages < 20:
            await asyncio.sleep(0)
    assert language.calls == []
    assert users.calls == []

    current_time[0] = 60.0
    runtime._wake(WakeCommand.LEARNING_DUE)
    await asyncio.wait_for(language.started.wait(), timeout=1)
    await asyncio.wait_for(users.started.wait(), timeout=1)

    assert len(language.calls) == len(users.calls) == 1
    assert len(language.calls[0][1]) == len(users.calls[0][1]) == 20
    gate.set()
    await asyncio.sleep(0)
    await runtime.aclose()


@pytest.mark.asyncio
async def test_private_runtime_only_starts_user_learning():
    user_learner = RecordingLearner()
    language_learner = RecordingLearner()
    runtime = SessionRuntime(
        SessionState(),
        RecordingEngine(),  # type: ignore[arg-type]
        None,
        NullUI(),
        session_id="private:1000",
        learning=LearningSettings(
            min_messages=2,
            min_interval_seconds=0,
            turn_batch_window_seconds=0,
            max_batch_messages=10,
            max_buffer_messages=20,
        ),
        language_learner=language_learner,
        user_learner=user_learner,
        language_learning_enabled=True,
        user_learning_enabled=True,
    )
    runtime.start()

    await runtime.accept_message(private_message(1))
    await runtime.accept_message(private_message(2))
    await asyncio.wait_for(user_learner.started.wait(), timeout=1)

    assert language_learner.calls == []
    assert len(user_learner.calls) == 1
    await runtime.aclose()


@pytest.mark.asyncio
async def test_learning_due_timer_triggers_without_another_message():
    user_learner = RecordingLearner()
    runtime = SessionRuntime(
        SessionState(),
        RecordingEngine(),  # type: ignore[arg-type]
        None,
        NullUI(),
        session_id="private:1000",
        learning=LearningSettings(
            min_messages=2,
            min_interval_seconds=0.02,
            turn_batch_window_seconds=0,
            max_batch_messages=10,
            max_buffer_messages=20,
        ),
        user_learner=user_learner,
        user_learning_enabled=True,
    )
    runtime.start()

    await runtime.accept_message(private_message(1))
    await runtime.accept_message(private_message(2))
    await asyncio.wait_for(user_learner.started.wait(), timeout=1)

    assert len(user_learner.calls) == 1
    await runtime.aclose()
