from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class ChatType(StrEnum):
    GROUP = "group"
    PRIVATE = "private"


@dataclass(frozen=True, slots=True)
class ChannelAddress:
    """一个外部聊天目标；类型前缀用于避免群号和 QQ 号碰撞。"""

    chat_type: ChatType
    target_id: str

    @property
    def session_id(self) -> str:
        return f"{self.chat_type.value}:{self.target_id}"


@dataclass(frozen=True, slots=True)
class ChannelMessage:
    address: ChannelAddress
    user_id: str
    text: str
    message_id: str = ""
    sender_name: str = ""
    self_id: str = ""
    raw_event: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def session_id(self) -> str:
        return self.address.session_id

    def to_agent_text(self) -> str:
        cleaned = self.text.strip()
        if self.address.chat_type is ChatType.GROUP:
            display_name = self.sender_name.strip() or "群成员"
            return f"[{display_name}，QQ:{self.user_id}] {cleaned}"
        return cleaned
