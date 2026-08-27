from __future__ import annotations

import asyncio

import pytest

from ai_bot.channels.models import GroupInfo, SenderInfo, SessionMessage
from ai_bot.session_manager import ChatSession, SessionManager


def group_message(index: int, *, group_id: str = "10001") -> SessionMessage:
    return SessionMessage(
        message_id=str(index),
        text=f"消息 {index}",
        sender=SenderInfo(str(index), nickname="群友"),
        group_info=GroupInfo(group_id),
    )


def private_message(index: int, *, user_id: str = "123") -> SessionMessage:
    return SessionMessage(
        message_id=str(index),
        text=f"私聊 {index}",
        sender=SenderInfo(user_id, nickname="好友"),
        group_info=None,
    )


class RecordingRuntime:
    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.received: list[SessionMessage] = []
        self.started = False
        self.closed = False

    def start(self) -> None:
        self.started = True

    async def accept_message(self, message: SessionMessage) -> bool:
        self.received.append(message)
        return True

    async def aclose(self) -> None:
        self.closed = True


class RecordingFactory:
    def __init__(self, creation_gate: asyncio.Event | None = None) -> None:
        self.creation_gate = creation_gate
        self.create_count = 0
        self.runtimes: dict[str, RecordingRuntime] = {}

    async def create_runtime(self, session: ChatSession) -> RecordingRuntime:
        self.create_count += 1
        if self.creation_gate is not None:
            await self.creation_gate.wait()
        else:
            await asyncio.sleep(0)
        runtime = RecordingRuntime(session.session_id)
        self.runtimes[session.session_id] = runtime
        return runtime


@pytest.mark.asyncio
async def test_concurrent_creation_publishes_one_session_and_runtime():
    factory = RecordingFactory()
    manager = SessionManager(factory)  # type: ignore[arg-type]
    messages = [group_message(index) for index in range(50)]

    sessions = await asyncio.gather(*(manager.dispatch(msg) for msg in messages))
    runtime = factory.runtimes["group:10001"]

    assert factory.create_count == 1
    assert manager.session_count == 1
    assert manager.runtime_count == 1
    assert manager.lock_count == 1
    assert set(manager.sessions) == set(manager.runtimes) == {"group:10001"}
    assert len({id(session) for session in sessions}) == 1
    assert runtime.started
    assert runtime.received == messages
    await manager.aclose()
    assert runtime.closed


@pytest.mark.asyncio
async def test_group_and_private_same_numeric_id_are_isolated():
    factory = RecordingFactory()
    manager = SessionManager(factory)  # type: ignore[arg-type]
    group = group_message(1, group_id="123")
    private = private_message(2, user_id="123")

    group_session, private_session = await asyncio.gather(
        manager.dispatch(group), manager.dispatch(private)
    )

    assert group_session.session_id == "group:123"
    assert private_session.session_id == "private:123"
    assert group_session is not private_session
    assert manager.get_runtime("group:123") is not manager.get_runtime("private:123")
    assert set(manager.sessions) == set(manager.runtimes) == {
        "group:123",
        "private:123",
    }
    await manager.aclose()


@pytest.mark.asyncio
async def test_different_session_ids_can_be_created_concurrently():
    gate = asyncio.Event()
    factory = RecordingFactory(gate)
    manager = SessionManager(factory)  # type: ignore[arg-type]
    tasks = [
        asyncio.create_task(manager.dispatch(group_message(1, group_id="1"))),
        asyncio.create_task(manager.dispatch(private_message(2, user_id="2"))),
    ]

    async with asyncio.timeout(1):
        while factory.create_count < 2:
            await asyncio.sleep(0)

    assert factory.create_count == 2
    assert manager.lock_count == 2
    gate.set()
    await asyncio.gather(*tasks)
    await manager.aclose()


@pytest.mark.asyncio
async def test_same_group_different_senders_share_runtime_and_original_messages():
    factory = RecordingFactory()
    manager = SessionManager(factory)  # type: ignore[arg-type]
    first_message = SessionMessage(
        "11",
        "你好",
        SenderInfo("11", nickname="甲"),
        GroupInfo("888"),
    )
    second_message = SessionMessage(
        "22",
        "在吗",
        SenderInfo("22", nickname="乙"),
        GroupInfo("888"),
    )

    first = await manager.dispatch(first_message)
    second = await manager.dispatch(second_message)
    runtime = factory.runtimes["group:888"]

    assert first is second
    assert runtime.received[0] is first_message
    assert runtime.received[1] is second_message
    await manager.aclose()


@pytest.mark.asyncio
async def test_close_during_creation_does_not_publish_half_session():
    gate = asyncio.Event()
    factory = RecordingFactory(gate)
    manager = SessionManager(factory)  # type: ignore[arg-type]
    dispatch_task = asyncio.create_task(manager.dispatch(group_message(1)))

    async with asyncio.timeout(1):
        while factory.create_count < 1:
            await asyncio.sleep(0)
    await manager.aclose()
    gate.set()

    with pytest.raises(RuntimeError, match="已关闭"):
        await dispatch_task
    assert manager.sessions == {}
    assert manager.runtimes == {}
    assert factory.runtimes["group:10001"].closed
