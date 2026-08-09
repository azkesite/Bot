from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

from rich.console import Console

from ai_bot.config import BotConfig
from ai_bot.context import ContextManager
from ai_bot.input_reader import InputReader
from ai_bot.knowledge import KnowledgeStore
from ai_bot.llm import OpenAICompatibleLLMClient
from ai_bot.mcp import MCPManager
from ai_bot.models import SessionState
from ai_bot.perception import PerceptionService
from ai_bot.planner import Planner, Replyer
from ai_bot.prompt_manager import PromptManager
from ai_bot.reasoning_engine import ReasoningEngine
from ai_bot.runtime import SessionRuntime
from ai_bot.tools import ToolContext, ToolExecutor, ToolRegistry, register_builtin_tools
from ai_bot.ui import RichUI


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="阶段一：独立 CLI Agent 原型")
    parser.add_argument("--config", type=Path, help="TOML 配置文件路径")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


async def _run(config: BotConfig, console: Console) -> None:
    data_dir = config.data_dir.resolve()
    work_dir = config.work_dir.resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    ui = RichUI(console)
    input_queue: asyncio.Queue[str] = asyncio.Queue()
    input_reader = InputReader(input_queue, console)
    llm = OpenAICompatibleLLMClient(config.llm)
    prompts = PromptManager()
    knowledge = KnowledgeStore(data_dir / "user_features.json")
    state = SessionState()
    planner = Planner(llm, prompts, config)
    replyer = Replyer(llm, prompts, config)
    perception = PerceptionService(llm, prompts, knowledge, config)
    context_manager = ContextManager(llm, prompts, knowledge, config)
    registry = ToolRegistry()
    register_builtin_tools(registry, include_files=config.features.file_tools)
    executor = ToolExecutor(registry)
    tool_context = ToolContext(
        state=state,
        replyer=replyer,
        input_queue=input_queue,
        work_dir=work_dir,
        runtime=config.runtime,
    )
    mcp = MCPManager()
    if config.features.mcp:
        ui.show_status("MCP 开关已开启，但阶段一未配置 transport provider；继续使用内置工具。")
    await mcp.discover(registry)
    engine = ReasoningEngine(
        state=state,
        planner=planner,
        perception=perception,
        context_manager=context_manager,
        registry=registry,
        executor=executor,
        tool_context=tool_context,
        ui=ui,
        config=config,
    )
    runtime = SessionRuntime(state, engine, input_queue, ui)

    ui.show_status(
        f"{config.bot_name} 已启动。输入 /exit 或 /quit 退出；文件目录：{work_dir}"
    )
    input_reader.start(asyncio.get_running_loop())
    try:
        await runtime.run_forever()
    finally:
        input_reader.stop()
        await mcp.aclose()
        await llm.aclose()
        ui.show_status("资源已释放，程序结束。")


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    console = Console()
    try:
        config = BotConfig.load(args.config)
    except (OSError, ValueError) as exc:
        console.print(f"[bold red]配置读取失败：[/bold red]{exc}")
        raise SystemExit(2) from exc
    missing = config.validate_for_cli()
    if missing:
        console.print("[bold red]缺少有效配置：[/bold red]" + "、".join(missing))
        console.print("复制 config.example.toml 并填写，或设置对应 BOT_* 环境变量。")
        raise SystemExit(2)
    try:
        asyncio.run(_run(config, console))
    except KeyboardInterrupt:
        console.print("\n[dim]收到中断，程序结束。[/dim]")
