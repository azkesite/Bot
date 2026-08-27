from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable

from ai_bot.channels.models import Turn
from ai_bot.config import RuntimeSettings
from ai_bot.llm import LLMError
from ai_bot.models import SessionState, ToolCall, ToolResult
from ai_bot.planner import Replyer

logger = logging.getLogger(__name__)

MessageSender = Callable[[str], Awaitable[None]]
TurnSource = Callable[[], Awaitable[Turn]]


class ToolError(RuntimeError):
    pass


class ToolParameterError(ToolError):
    pass


class ToolSecurityError(ToolError):
    pass


@dataclass(slots=True)
class ToolContext:
    state: SessionState
    replyer: Replyer
    input_queue: asyncio.Queue[str]
    work_dir: Path
    runtime: RuntimeSettings
    message_sender: MessageSender | None = None
    exit_commands_enabled: bool = True
    turn_source: TurnSource | None = None


ToolHandler = Callable[[dict[str, Any], ToolContext, ToolCall], Awaitable[ToolResult]]


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler

    def as_llm_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, definition: ToolDefinition) -> None:
        if definition.name in self._tools:
            raise ValueError(f"工具名称冲突：{definition.name}")
        self._tools[definition.name] = definition

    def get(self, name: str) -> ToolDefinition | None:
        return self._tools.get(name)

    def schemas(self) -> list[dict[str, Any]]:
        return [definition.as_llm_schema() for definition in self._tools.values()]

    @property
    def names(self) -> set[str]:
        return set(self._tools)


class ToolExecutor:
    def __init__(self, registry: ToolRegistry) -> None:
        self._registry = registry

    async def execute(self, call: ToolCall, context: ToolContext) -> ToolResult:
        definition = self._registry.get(call.name)
        if definition is None:
            message = f"未知工具：{call.name}"
            logger.error("ToolExecutor.%s 失败：%s", call.name, message)
            return ToolResult(call.id, call.name, message)
        try:
            return await definition.handler(call.arguments, context, call)
        except ToolParameterError as exc:
            logger.error("ToolExecutor.%s 参数错误：%s", call.name, exc)
            return ToolResult(call.id, call.name, f"参数错误：{exc}")
        except ToolSecurityError as exc:
            logger.error("ToolExecutor.%s 安全拒绝：%s", call.name, exc)
            return ToolResult(call.id, call.name, f"安全拒绝：{exc}")
        except LLMError as exc:
            logger.error("ToolExecutor.%s 模型失败：%s", call.name, exc)
            return ToolResult(
                call.id,
                call.name,
                f"模型调用失败：{exc}",
                model_failure=True,
            )
        except (OSError, UnicodeError, ValueError, TypeError) as exc:
            logger.error("ToolExecutor.%s 执行失败：%s", call.name, exc)
            return ToolResult(call.id, call.name, f"工具执行失败：{exc}")
        except Exception as exc:  # 外部 MCP handler 的最后隔离边界，必须记录堆栈。
            logger.exception("ToolExecutor.%s 出现未预期错误：%s", call.name, exc)
            return ToolResult(call.id, call.name, f"工具出现未预期错误：{exc}")
