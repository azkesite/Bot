from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Mapping
from uuid import uuid4


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ChatType(StrEnum):
    GROUP = "group"
    PRIVATE = "private"


class WakeCommand(StrEnum):
    MESSAGES_AVAILABLE = "messages_available"
    LEARNING_DUE = "learning_due"
    CLOSE = "close"


@dataclass(frozen=True, slots=True)
class ChannelAddress:
    """一个外部聊天目标；类型前缀用于避免群号和 QQ 号碰撞。"""

    chat_type: ChatType
    target_id: str

    @property
    def session_id(self) -> str:
        return f"{self.chat_type.value}:{self.target_id}"


@dataclass(frozen=True, slots=True)
class GroupInfo:
    group_id: str
    group_name: str = ""

    def __post_init__(self) -> None:
        if not self.group_id.strip():
            raise ValueError("group_id 不能为空")


@dataclass(frozen=True, slots=True)
class SenderInfo:
    user_id: str
    nickname: str = ""
    card: str = ""
    role: str = ""

    def __post_init__(self) -> None:
        if not self.user_id.strip():
            raise ValueError("user_id 不能为空")

    @property
    def display_name(self) -> str:
        return self.card.strip() or self.nickname.strip() or "群成员"


@dataclass(frozen=True, slots=True)
class SessionMessage:
    """进入会话层的规范消息；群私聊只由 group_info 是否为空决定。"""

    message_id: str
    text: str
    sender: SenderInfo
    group_info: GroupInfo | None = None
    self_id: str = ""
    received_at: datetime = field(default_factory=utc_now)
    raw_event: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({}), repr=False
    )

    def __post_init__(self) -> None:
        if not self.message_id.strip():
            raise ValueError("message_id 不能为空")
        if isinstance(self.raw_event, dict):
            object.__setattr__(self, "raw_event", MappingProxyType(dict(self.raw_event)))

    @property
    def chat_type(self) -> ChatType:
        return ChatType.PRIVATE if self.group_info is None else ChatType.GROUP

    @property
    def address(self) -> ChannelAddress:
        target_id = (
            self.sender.user_id
            if self.group_info is None
            else self.group_info.group_id
        )
        return ChannelAddress(self.chat_type, target_id)

    @property
    def session_id(self) -> str:
        return self.address.session_id

    @property
    def user_id(self) -> str:
        return self.sender.user_id

    @property
    def sender_name(self) -> str:
        return self.sender.display_name

    def to_agent_text(self) -> str:
        cleaned = self.text.strip()
        if self.group_info is not None:
            return f"[{self.sender.display_name}，QQ:{self.sender.user_id}] {cleaned}"
        return cleaned

    @classmethod
    def local(cls, text: str, *, user_id: str = "cli-user") -> SessionMessage:
        return cls(
            message_id=f"local:{uuid4().hex}",
            text=text,
            sender=SenderInfo(user_id=user_id, nickname="终端用户"),
        )


@dataclass(frozen=True, slots=True)
class Turn:
    turn_id: str
    session_id: str
    messages: tuple[SessionMessage, ...]
    created_at: datetime = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        if not self.messages:
            raise ValueError("Turn 至少包含一条消息")
        if any(message.session_id != self.session_id for message in self.messages):
            raise ValueError("Turn 中存在其他 sessionId 的消息")

    @classmethod
    def from_messages(cls, messages: tuple[SessionMessage, ...]) -> Turn:
        if not messages:
            raise ValueError("无法从空消息创建 Turn")
        return cls(
            turn_id=uuid4().hex,
            session_id=messages[0].session_id,
            messages=messages,
        )

    @property
    def participant_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(message.user_id for message in self.messages))

    def to_agent_text(self) -> str:
        return "\n".join(message.to_agent_text() for message in self.messages)
