from __future__ import annotations

import logging
from typing import Protocol

from ai_bot.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class MCPProvider(Protocol):
    """未来 stdio / HTTP(SSE) MCP 适配器必须实现的最小边界。"""

    async def discover_tools(self, registry: ToolRegistry) -> None: ...

    async def aclose(self) -> None: ...


class MCPManager:
    """管理 MCP 生命周期和名称冲突；阶段一默认不加载实际传输实现。"""

    def __init__(self, providers: list[MCPProvider] | None = None) -> None:
        self._providers = providers or []

    async def discover(self, registry: ToolRegistry) -> None:
        for provider in self._providers:
            before = registry.names
            try:
                await provider.discover_tools(registry)
                added = registry.names - before
                logger.info("MCP 发现工具：%s", "、".join(sorted(added)) or "无")
            except (OSError, RuntimeError, ValueError) as exc:
                logger.error("MCP 工具发现失败，已隔离：%s", exc)
            except Exception as exc:  # 第三方 provider 的故障隔离边界。
                logger.exception("MCP provider 出现未预期错误，已隔离：%s", exc)

    async def aclose(self) -> None:
        for provider in reversed(self._providers):
            try:
                await provider.aclose()
            except (OSError, RuntimeError) as exc:
                logger.error("MCP 资源释放失败：%s", exc)
            except Exception as exc:  # 第三方 provider 的故障隔离边界。
                logger.exception("MCP provider 释放时出现未预期错误：%s", exc)
