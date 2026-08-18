from __future__ import annotations

from typing import Any

from ai_bot.channels.models import ChannelAddress, ChannelMessage, ChatType


class NapCatEventError(ValueError):
    pass


def _id(value: Any, field_name: str) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise NapCatEventError(f"{field_name} 必须是 QQ/群号字符串或整数")
    normalized = str(value).strip()
    if not normalized:
        raise NapCatEventError(f"{field_name} 不能为空")
    return normalized


def _message_text(event: dict[str, Any], self_id: str) -> str:
    message = event.get("message")
    if not isinstance(message, list):
        raw = event.get("raw_message", message)
        return raw.strip() if isinstance(raw, str) else ""

    parts: list[str] = []
    for segment in message:
        if not isinstance(segment, dict):
            continue
        segment_type = segment.get("type")
        data = segment.get("data")
        if not isinstance(data, dict):
            data = {}
        if segment_type == "text":
            text = data.get("text")
            if isinstance(text, str):
                parts.append(text)
        elif segment_type == "at":
            target = str(data.get("qq", ""))
            if target and target != self_id:
                parts.append(f"@{target}")
        elif segment_type == "image":
            parts.append("[图片]")
        elif segment_type == "face":
            parts.append(f"[表情:{data.get('id', '')}]")
        elif segment_type == "reply":
            parts.append(f"[回复消息:{data.get('id', '')}]")
        elif isinstance(segment_type, str) and segment_type:
            parts.append(f"[{segment_type}]")
    return "".join(parts).strip()


def parse_message_event(
    event: dict[str, Any], *, ignore_self_messages: bool = True
) -> ChannelMessage | None:
    """把 OneBot 11 群/私聊消息转换成内部通道消息。"""

    if event.get("post_type") != "message":
        return None
    message_type = event.get("message_type")
    if message_type not in {"group", "private"}:
        return None

    self_id = _id(event.get("self_id"), "self_id")
    user_id = _id(event.get("user_id"), "user_id")
    if ignore_self_messages and user_id == self_id:
        return None

    if message_type == "group":
        group_id = _id(event.get("group_id"), "group_id")
        address = ChannelAddress(ChatType.GROUP, group_id)
    else:
        address = ChannelAddress(ChatType.PRIVATE, user_id)

    sender = event.get("sender")
    sender_name = ""
    if isinstance(sender, dict):
        card = sender.get("card")
        nickname = sender.get("nickname")
        if isinstance(card, str) and card.strip():
            sender_name = card.strip()
        elif isinstance(nickname, str):
            sender_name = nickname.strip()

    return ChannelMessage(
        address=address,
        user_id=user_id,
        text=_message_text(event, self_id),
        message_id=str(event.get("message_id", "")),
        sender_name=sender_name,
        self_id=self_id,
        raw_event=event,
    )
