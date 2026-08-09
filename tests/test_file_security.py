from __future__ import annotations

import asyncio

import pytest

from ai_bot.models import SessionState, ToolCall
from ai_bot.tools import ToolContext, ToolExecutor, ToolRegistry, register_builtin_tools
from tests.helpers import make_config


class UnusedReplyer:
    async def generate(self, reason, history):
        raise AssertionError("本测试不应调用 Replyer")


@pytest.mark.asyncio
async def test_file_tools_reject_path_traversal(tmp_path):
    config = make_config(tmp_path)
    registry = ToolRegistry()
    register_builtin_tools(registry, include_files=True)
    executor = ToolExecutor(registry)
    context = ToolContext(
        SessionState(),
        UnusedReplyer(),  # type: ignore[arg-type]
        asyncio.Queue(),
        config.work_dir,
        config.runtime,
    )

    result = await executor.execute(
        ToolCall("write-1", "write_file", {"path": "../escape.txt", "content": "no"}),
        context,
    )

    assert result.content.startswith("安全拒绝：")
    assert not (tmp_path / "escape.txt").exists()


@pytest.mark.asyncio
async def test_file_tools_can_write_and_read_inside_workspace(tmp_path):
    config = make_config(tmp_path)
    registry = ToolRegistry()
    register_builtin_tools(registry, include_files=True)
    executor = ToolExecutor(registry)
    context = ToolContext(
        SessionState(),
        UnusedReplyer(),  # type: ignore[arg-type]
        asyncio.Queue(),
        config.work_dir,
        config.runtime,
    )
    written = await executor.execute(
        ToolCall("write-1", "write_file", {"path": "notes/a.txt", "content": "安全内容"}),
        context,
    )
    read = await executor.execute(
        ToolCall("read-1", "read_file", {"path": "notes/a.txt"}), context
    )

    assert "已写入" in written.content
    assert read.content == "安全内容"
