from __future__ import annotations

import asyncio

import pytest

from ai_bot.channels.models import ChannelAddress, ChannelMessage, ChatType
from ai_bot.session_manager import MessageSession, SessionManager


class RecordingRuntime:
    def __init__(self, queue: asyncio.Queue[str]) -> None:
        self.queue = queue
        self.received: list[str] = []
        self._closing = False

    async def run_forever(self) -> None:
        while not self._closing:
            text = await self.queue.get()
            self.received.append(text)

    def request_close(self) -> None:
        self._closing = True


class RecordingFactory:
    def __init__(self, creation_gate: asyncio.Event | None = None) -> None:
        self.creation_gate = creation_gate
        self.create_count = 0
        self.runtimes: dict[str, RecordingRuntime] = {}

    async def create(
        self, session_id: str, address: ChannelAddress
    ) -> MessageSession:
        self.create_count += 1
        if self.creation_gate is not None:
            await self.creation_gate.wait()
        else:
            # 主动让出事件循环，扩大并发创建竞态窗口。
            await asyncio.sleep(0)
        queue: asyncio.Queue[str] = asyncio.Queue()
        runtime = RecordingRuntime(queue)
        self.runtimes[session_id] = runtime
        return MessageSession(
            session_id=session_id,
            address=address,
            runtime=runtime,  # type: ignore[arg-type]
            message_queue=queue,
        )


async def _wait_for_count(runtime: RecordingRuntime, count: int) -> None:
    async with asyncio.timeout(1):
        while len(runtime.received) < count:
            await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_concurrent_creation_uses_one_lock_and_one_session():
    factory = RecordingFactory()
    manager = SessionManager(factory)
    address = ChannelAddress(ChatType.GROUP, "10001")
    messages = [
        ChannelMessage(address, str(index), f"消息 {index}", sender_name="群友")
        for index in range(50)
    ]

    sessions = await asyncio.gather(*(manager.dispatch(msg) for msg in messages))
    runtime = factory.runtimes["group:10001"]
    await _wait_for_count(runtime, 50)

    assert factory.create_count == 1
    assert manager.session_count == 1
    assert manager.lock_count == 1
    assert len({id(session) for session in sessions}) == 1
    assert len(runtime.received) == 50
    await manager.aclose()


@pytest.mark.asyncio
async def test_group_and_private_ids_create_isolated_sessions():
    factory = RecordingFactory()
    manager = SessionManager(factory)
    group = ChannelMessage(
        ChannelAddress(ChatType.GROUP, "123"), "123", "群消息"
    )
    private = ChannelMessage(
        ChannelAddress(ChatType.PRIVATE, "123"), "123", "私聊消息"
    )

    group_session, private_session = await asyncio.gather(
        manager.dispatch(group), manager.dispatch(private)
    )

    assert group_session.session_id == "group:123"
    assert private_session.session_id == "private:123"
    assert group_session is not private_session
    assert set(manager.sessions) == {"group:123", "private:123"}
    await manager.aclose()


@pytest.mark.asyncio
async def test_different_session_ids_can_be_created_concurrently():
    gate = asyncio.Event()
    factory = RecordingFactory(gate)
    manager = SessionManager(factory)
    group = ChannelMessage(
        ChannelAddress(ChatType.GROUP, "1"), "10", "群消息"
    )
    private = ChannelMessage(
        ChannelAddress(ChatType.PRIVATE, "2"), "2", "私聊消息"
    )
    tasks = [
        asyncio.create_task(manager.dispatch(group)),
        asyncio.create_task(manager.dispatch(private)),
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
async def test_same_group_different_senders_share_one_session():
    factory = RecordingFactory()
    manager = SessionManager(factory)
    address = ChannelAddress(ChatType.GROUP, "888")

    first = await manager.dispatch(
        ChannelMessage(address, "11", "你好", sender_name="甲")
    )
    second = await manager.dispatch(
        ChannelMessage(address, "22", "在吗", sender_name="乙")
    )
    await _wait_for_count(factory.runtimes["group:888"], 2)

    assert first is second
    assert factory.runtimes["group:888"].received == [
        "[甲，QQ:11] 你好",
        "[乙，QQ:22] 在吗",
    ]
    await manager.aclose()
