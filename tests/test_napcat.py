from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from websockets.asyncio.server import serve

from ai_bot.channels.models import ChannelAddress, ChatType
from ai_bot.config import NapCatSettings
from ai_bot.config import RuntimeSettings
from ai_bot.models import SessionState, ToolCall
from ai_bot.napcat.client import NapCatClient
from ai_bot.napcat.events import NapCatEventError, parse_message_event
from ai_bot.napcat.gateway import NapCatGateway
from ai_bot.session_manager import SessionManager
from ai_bot.tools import ToolContext, ToolExecutor, ToolRegistry, register_builtin_tools
from tests.test_session_manager import RecordingFactory


def group_event(**overrides):
    event = {
        "time": 1,
        "post_type": "message",
        "message_type": "group",
        "self_id": "9000",
        "user_id": "1000",
        "group_id": "2000",
        "message_id": "3000",
        "message": [
            {"type": "at", "data": {"qq": "9000"}},
            {"type": "text", "data": {"text": " 你好 "}},
            {"type": "image", "data": {"file": "a.jpg"}},
        ],
        "raw_message": "[CQ:at,qq=9000] 你好 [CQ:image,file=a.jpg]",
        "sender": {"nickname": "昵称", "card": "群名片"},
    }
    event.update(overrides)
    return event


def test_parse_group_event_uses_group_session_id():
    message = parse_message_event(group_event())

    assert message is not None
    assert message.session_id == "group:2000"
    assert message.group_info is not None
    assert message.group_info.group_id == "2000"
    assert message.user_id == "1000"
    assert message.sender_name == "群名片"
    assert message.text == "你好 [图片]"


def test_parse_private_event_uses_user_session_id():
    message = parse_message_event(
        {
            "post_type": "message",
            "message_type": "private",
            "self_id": 9000,
            "user_id": 1000,
            "message_id": 1,
            "raw_message": "私聊内容",
            "sender": {"nickname": "好友"},
        }
    )

    assert message is not None
    assert message.session_id == "private:1000"
    assert message.group_info is None
    assert message.text == "私聊内容"


def test_parser_ignores_non_message_and_self_message():
    assert parse_message_event({"post_type": "heartbeat"}) is None
    assert parse_message_event(group_event(user_id="9000")) is None


def test_parser_rejects_group_event_without_group_id():
    with pytest.raises(NapCatEventError, match="group_id"):
        parse_message_event(group_event(group_id=None))


def test_parser_rejects_message_without_message_id():
    with pytest.raises(NapCatEventError, match="message_id"):
        parse_message_event(group_event(message_id=None))


@pytest.mark.asyncio
async def test_gateway_creates_background_task_for_each_message():
    gate = asyncio.Event()
    factory = RecordingFactory(gate)
    manager = SessionManager(factory)
    gateway = NapCatGateway(manager)

    await gateway.handle_event(group_event())

    assert gateway.pending_task_count == 1
    assert manager.session_count == 0
    gate.set()
    await gateway.wait_until_idle()
    assert manager.session_count == 1
    await gateway.aclose()


@pytest.mark.asyncio
async def test_napcat_client_selects_correct_send_action():
    client = NapCatClient(NapCatSettings(enabled=True))
    action = AsyncMock(return_value={"message_id": "1"})
    client.call_action = action  # type: ignore[method-assign]

    await client.send_message(
        ChannelAddress(ChatType.GROUP, "2000"), "群回复"
    )
    await client.send_message(
        ChannelAddress(ChatType.PRIVATE, "1000"), "私聊回复"
    )

    assert action.await_args_list[0].args == (
        "send_group_msg",
        {"group_id": "2000", "message": "群回复"},
    )
    assert action.await_args_list[1].args == (
        "send_private_msg",
        {"user_id": "1000", "message": "私聊回复"},
    )


@pytest.mark.asyncio
async def test_napcat_websocket_receives_event_and_correlates_action_response():
    received_events: list[dict] = []
    received_actions: list[dict] = []
    event_received = asyncio.Event()

    async def server_handler(socket):
        await socket.send(json.dumps(group_event()))
        request = json.loads(await socket.recv())
        received_actions.append(request)
        await socket.send(
            json.dumps(
                {
                    "status": "ok",
                    "retcode": 0,
                    "data": {"message_id": "reply-1"},
                    "echo": request["echo"],
                }
            )
        )
        await socket.wait_closed()

    async def event_handler(event):
        received_events.append(event)
        event_received.set()

    async with serve(server_handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        client = NapCatClient(
            NapCatSettings(
                enabled=True,
                websocket_url=f"ws://127.0.0.1:{port}",
                connect_timeout_seconds=1,
                action_timeout_seconds=1,
            )
        )
        run_task = asyncio.create_task(client.run(event_handler))
        await asyncio.wait_for(event_received.wait(), timeout=1)
        await client.send_message(
            ChannelAddress(ChatType.GROUP, "2000"), "真实 WS 回复"
        )
        await client.aclose()
        await asyncio.wait_for(run_task, timeout=1)

    assert received_events[0]["message_type"] == "group"
    assert received_actions[0]["action"] == "send_group_msg"
    assert received_actions[0]["params"] == {
        "group_id": "2000",
        "message": "真实 WS 回复",
    }


class StaticReplyer:
    async def generate(self, reason, history, **kwargs):
        return "实际 QQ 回复"


@pytest.mark.asyncio
async def test_send_message_tool_delivers_reply_to_channel(tmp_path):
    sender = AsyncMock(return_value=None)
    registry = ToolRegistry()
    register_builtin_tools(registry, include_files=False)
    context = ToolContext(
        state=SessionState(),
        replyer=StaticReplyer(),  # type: ignore[arg-type]
        input_queue=asyncio.Queue(),
        work_dir=tmp_path,
        runtime=RuntimeSettings(),
        message_sender=sender,
        exit_commands_enabled=False,
    )

    result = await ToolExecutor(registry).execute(
        ToolCall("send-1", "send_message", {"reason": "回答 QQ 用户"}),
        context,
    )

    sender.assert_awaited_once_with("实际 QQ 回复")
    assert result.user_visible
    assert result.content == "实际 QQ 回复"


@pytest.mark.asyncio
async def test_send_message_tool_preserves_reply_when_delivery_fails(tmp_path):
    sender = AsyncMock(side_effect=RuntimeError("NapCat 断线"))
    registry = ToolRegistry()
    register_builtin_tools(registry, include_files=False)
    context = ToolContext(
        state=SessionState(),
        replyer=StaticReplyer(),  # type: ignore[arg-type]
        input_queue=asyncio.Queue(),
        work_dir=tmp_path,
        runtime=RuntimeSettings(),
        message_sender=sender,
        exit_commands_enabled=False,
    )

    result = await ToolExecutor(registry).execute(
        ToolCall("send-1", "send_message", {"reason": "回答 QQ 用户"}),
        context,
    )

    assert not result.user_visible
    assert "NapCat 断线" in result.content
    assert "实际 QQ 回复" in result.content
