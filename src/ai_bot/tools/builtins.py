from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

from ai_bot.models import ToolCall, ToolResult
from ai_bot.tools.registry import (
    ToolContext,
    ToolDefinition,
    ToolParameterError,
    ToolRegistry,
    ToolSecurityError,
)

logger = logging.getLogger(__name__)


def _require_string(arguments: dict[str, Any], key: str) -> str:
    value = arguments.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ToolParameterError(f"{key} 必须是非空字符串")
    return value.strip()


def _safe_path(root: Path, raw_path: str) -> Path:
    if not raw_path or "\x00" in raw_path:
        raise ToolParameterError("path 不能为空或包含空字符")
    resolved_root = root.resolve()
    candidate = (resolved_root / raw_path).resolve()
    if not candidate.is_relative_to(resolved_root):
        raise ToolSecurityError("禁止访问专用工作目录之外的路径")
    return candidate


async def _send_message(
    arguments: dict[str, Any], context: ToolContext, call: ToolCall
) -> ToolResult:
    reason = _require_string(arguments, "reason")
    reply = await context.replyer.generate(
        reason,
        context.state.messages,
        knowledge_context=context.state.perception.as_reply_context(),
    )
    if context.message_sender is not None:
        try:
            await context.message_sender(reply)
        except Exception as exc:  # 外部消息通道的故障隔离边界，保留实际回复文本。
            logger.exception("send_message 投递到外部通道失败：%s", exc)
            return ToolResult(
                call.id,
                call.name,
                f"消息投递失败：{exc}；未发送的实际回复：{reply}",
                user_visible=False,
                important=True,
            )
    return ToolResult(
        call.id,
        call.name,
        reply,
        user_visible=True,
        important=True,
    )


async def _wait(
    arguments: dict[str, Any], context: ToolContext, call: ToolCall
) -> ToolResult:
    seconds = arguments.get("seconds")
    if isinstance(seconds, bool) or not isinstance(seconds, int):
        raise ToolParameterError("seconds 必须是整数")
    if not 5 <= seconds <= 300:
        raise ToolParameterError("seconds 必须在 5～300 之间")
    try:
        timeout = seconds * context.runtime.wait_time_scale
        incoming = await asyncio.wait_for(
            context.turn_source()
            if context.turn_source is not None
            else context.input_queue.get(),
            timeout=timeout,
        )
    except TimeoutError:
        return ToolResult(
            call.id,
            call.name,
            f"等待已超时：{seconds} 秒内没有收到用户输入。",
            important=True,
        )
    if context.turn_source is not None:
        turn = incoming
        text = turn.to_agent_text()
        return ToolResult(
            call.id,
            call.name,
            f"用户说：{text}",
            incoming_turn=turn,
            important=True,
        )

    text = incoming
    if context.exit_commands_enabled and text.strip().lower() in {
        "/exit",
        "/quit",
    }:
        # 交还给 Runtime 统一处理全局退出，避免 wait 吞掉控制命令。
        context.input_queue.put_nowait(text)
        return ToolResult(
            call.id,
            call.name,
            "wait 收到程序退出命令，已结束当前推理轮。",
            should_stop=True,
            important=False,
        )
    return ToolResult(
        call.id,
        call.name,
        f"用户说：{text}",
        incoming_user_message=text,
        important=True,
    )


async def _stop(
    arguments: dict[str, Any], context: ToolContext, call: ToolCall
) -> ToolResult:
    if arguments:
        raise ToolParameterError("stop 不接受参数")
    return ToolResult(
        call.id,
        call.name,
        "当前 Agent 推理轮已结束；会话继续等待下一条用户消息。",
        should_stop=True,
        important=False,
    )


async def _write_file(
    arguments: dict[str, Any], context: ToolContext, call: ToolCall
) -> ToolResult:
    raw_path = _require_string(arguments, "path")
    content = arguments.get("content")
    if not isinstance(content, str):
        raise ToolParameterError("content 必须是字符串")
    encoded = content.encode("utf-8")
    if len(encoded) > context.runtime.file_max_bytes:
        raise ToolParameterError(
            f"文件超过 {context.runtime.file_max_bytes} 字节限制"
        )
    target = _safe_path(context.work_dir, raw_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    relative = target.relative_to(context.work_dir.resolve())
    return ToolResult(call.id, call.name, f"已写入 {relative}（{len(encoded)} 字节）")


async def _read_file(
    arguments: dict[str, Any], context: ToolContext, call: ToolCall
) -> ToolResult:
    raw_path = _require_string(arguments, "path")
    target = _safe_path(context.work_dir, raw_path)
    if not target.is_file():
        raise ToolParameterError(f"文件不存在：{raw_path}")
    size = target.stat().st_size
    if size > context.runtime.file_max_bytes:
        raise ToolParameterError(f"文件超过 {context.runtime.file_max_bytes} 字节限制")
    return ToolResult(call.id, call.name, target.read_text(encoding="utf-8"))


async def _list_files(
    arguments: dict[str, Any], context: ToolContext, call: ToolCall
) -> ToolResult:
    raw_path = arguments.get("path", ".")
    if not isinstance(raw_path, str):
        raise ToolParameterError("path 必须是字符串")
    target = _safe_path(context.work_dir, raw_path)
    if not target.exists() or not target.is_dir():
        raise ToolParameterError(f"目录不存在：{raw_path}")
    root = context.work_dir.resolve()
    entries: list[dict[str, str]] = []
    for item in sorted(target.iterdir(), key=lambda path: path.name):
        if len(entries) >= context.runtime.list_max_entries:
            break
        resolved = item.resolve()
        if not resolved.is_relative_to(root):
            continue
        entries.append(
            {
                "path": str(resolved.relative_to(root)),
                "type": "directory" if item.is_dir() else "file",
            }
        )
    return ToolResult(
        call.id,
        call.name,
        json.dumps(entries, ensure_ascii=False),
    )


def register_builtin_tools(registry: ToolRegistry, *, include_files: bool) -> None:
    registry.register(
        ToolDefinition(
            "send_message",
            "根据回复意图调用 Replyer，向用户发送最终回复。",
            {
                "type": "object",
                "properties": {"reason": {"type": "string"}},
                "required": ["reason"],
                "additionalProperties": False,
            },
            _send_message,
        )
    )
    registry.register(
        ToolDefinition(
            "wait",
            "异步等待用户输入；输入会立即唤醒，超时也会返回明确结果。",
            {
                "type": "object",
                "properties": {
                    "seconds": {"type": "integer", "minimum": 5, "maximum": 300}
                },
                "required": ["seconds"],
                "additionalProperties": False,
            },
            _wait,
        )
    )
    registry.register(
        ToolDefinition(
            "stop",
            "结束当前推理轮，但不关闭 CLI 程序。",
            {"type": "object", "properties": {}, "additionalProperties": False},
            _stop,
        )
    )
    if not include_files:
        return
    for definition in (
        ToolDefinition(
            "write_file",
            "在 Bot 专用工作目录中写入 UTF-8 文本文件。",
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
            _write_file,
        ),
        ToolDefinition(
            "read_file",
            "读取 Bot 专用工作目录中的 UTF-8 文本文件。",
            {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
            _read_file,
        ),
        ToolDefinition(
            "list_files",
            "列出 Bot 专用工作目录中的文件。",
            {
                "type": "object",
                "properties": {"path": {"type": "string", "default": "."}},
                "additionalProperties": False,
            },
            _list_files,
        ),
    ):
        registry.register(definition)
