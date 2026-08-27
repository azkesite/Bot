from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from ai_bot.channels.models import Turn


MessageRole = Literal["system", "user", "assistant", "tool"]
MessageVisibility = Literal["model", "user", "internal"]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(slots=True)
class ToolCall:
    """模型发出的结构化工具调用。"""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(slots=True)
class ToolResult:
    """工具执行结果；可携带 wait 期间收到的新用户消息。"""

    tool_call_id: str
    name: str
    content: str
    user_visible: bool = False
    should_stop: bool = False
    incoming_user_message: str | None = None
    incoming_turn: Turn | None = None
    important: bool = True
    model_failure: bool = False


@dataclass(slots=True)
class Message:
    role: MessageRole
    content: str
    id: str = field(default_factory=lambda: uuid4().hex)
    created_at: datetime = field(default_factory=utc_now)
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    visibility: MessageVisibility = "model"
    important: bool = False
    source_message_id: str | None = None
    sender_id: str | None = None
    session_id: str | None = None

    @classmethod
    def user(
        cls,
        content: str,
        *,
        source_message_id: str | None = None,
        sender_id: str | None = None,
        session_id: str | None = None,
    ) -> Message:
        return cls(
            role="user",
            content=content,
            visibility="user",
            important=True,
            source_message_id=source_message_id,
            sender_id=sender_id,
            session_id=session_id,
        )

    @classmethod
    def assistant_tool_calls(
        cls, calls: list[ToolCall], internal_text: str = ""
    ) -> Message:
        return cls(
            role="assistant",
            content=internal_text,
            tool_calls=calls,
            visibility="internal",
        )

    @classmethod
    def tool_result(cls, result: ToolResult) -> Message:
        return cls(
            role="tool",
            content=result.content,
            tool_call_id=result.tool_call_id,
            visibility="user" if result.user_visible else "model",
            important=result.important,
        )

    def to_llm_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments, ensure_ascii=False),
                    },
                }
                for call in self.tool_calls
            ]
        if self.tool_call_id:
            payload["tool_call_id"] = self.tool_call_id
        return payload


@dataclass(slots=True)
class PerceptionSnapshot:
    emotion: str = "未启用"
    cognition: str = "未启用"
    timing: str = "未启用"
    user_features: str = "未启用"
    expressions: str = "未启用"
    jargon: str = "未启用"
    generated_at: datetime = field(default_factory=utc_now)

    def as_prompt(self) -> str:
        return (
            f"情绪：{self.emotion}\n"
            f"意图：{self.cognition}\n"
            f"Timing：{self.timing}\n"
            f"相关用户特征：{self.user_features}\n"
            f"当前群表达风格：{self.expressions}\n"
            f"当前群黑话：{self.jargon}"
        )

    def as_reply_context(self) -> str:
        return (
            f"用户知识：{self.user_features}\n"
            f"表达风格：{self.expressions}\n"
            f"黑话释义：{self.jargon}"
        )


@dataclass(slots=True)
class TimingState:
    session_started_at: datetime = field(default_factory=utc_now)
    last_input_at: datetime | None = None
    last_reply_at: datetime | None = None
    input_intervals: list[float] = field(default_factory=list)

    def record_input(self, now: datetime | None = None) -> None:
        current = now or utc_now()
        if self.last_input_at is not None:
            self.input_intervals.append((current - self.last_input_at).total_seconds())
            self.input_intervals = self.input_intervals[-50:]
        self.last_input_at = current

    def record_reply(self, now: datetime | None = None) -> None:
        self.last_reply_at = now or utc_now()

    def describe(self, now: datetime | None = None) -> str:
        current = now or utc_now()
        since_input = (
            (current - self.last_input_at).total_seconds()
            if self.last_input_at
            else None
        )
        since_reply = (
            (current - self.last_reply_at).total_seconds()
            if self.last_reply_at
            else None
        )
        average = (
            sum(self.input_intervals) / len(self.input_intervals)
            if self.input_intervals
            else None
        )

        def seconds(value: float | None) -> str:
            return "暂无" if value is None else f"{value:.1f} 秒"

        return (
            f"当前时间 {current.astimezone().isoformat(timespec='seconds')}；"
            f"会话持续 {(current - self.session_started_at).total_seconds():.1f} 秒；"
            f"距上次输入 {seconds(since_input)}；距上次回复 {seconds(since_reply)}；"
            f"平均输入间隔 {seconds(average)}"
        )


@dataclass(slots=True)
class SessionState:
    messages: list[Message] = field(default_factory=list)
    summary: str = ""
    perception: PerceptionSnapshot = field(default_factory=PerceptionSnapshot)
    timing: TimingState = field(default_factory=TimingState)
    round_number: int = 0


@dataclass(slots=True)
class LLMResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)


@dataclass(slots=True)
class PlannerAction:
    calls: list[ToolCall]
    internal_text: str
    summary: str
