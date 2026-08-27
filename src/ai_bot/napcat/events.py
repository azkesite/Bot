from __future__ import annotations

from typing import Any

from ai_bot.channels.models import GroupInfo, SenderInfo, SessionMessage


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
) -> SessionMessage | None:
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

    raw_group_name = event.get("group_name", "")
    group_name = raw_group_name.strip() if isinstance(raw_group_name, str) else ""
    group_info = (
        GroupInfo(
            _id(event.get("group_id"), "group_id"),
            group_name=group_name,
        )
        if message_type == "group"
        else None
    )

    sender = event.get("sender")
    nickname = ""
    card = ""
    role = ""
    if isinstance(sender, dict):
        raw_card = sender.get("card")
        raw_nickname = sender.get("nickname")
        raw_role = sender.get("role")
        card = raw_card.strip() if isinstance(raw_card, str) else ""
        nickname = raw_nickname.strip() if isinstance(raw_nickname, str) else ""
        role = raw_role.strip() if isinstance(raw_role, str) else ""

    return SessionMessage(
        message_id=_id(event.get("message_id"), "message_id"),
        text=_message_text(event, self_id),
        sender=SenderInfo(
            user_id=user_id,
            nickname=nickname,
            card=card,
            role=role,
        ),
        group_info=group_info,
        self_id=self_id,
        raw_event=event,
    )
