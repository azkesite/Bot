from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

from rich.console import Console

from ai_bot.config import BotConfig
from ai_bot.llm import OpenAICompatibleLLMClient
from ai_bot.learning import (
    LanguageLearningService,
    LearningDatabase,
    UserLearningService,
)
from ai_bot.mcp import MCPManager
from ai_bot.napcat import NapCatClient, NapCatGateway
from ai_bot.napcat.client import public_websocket_url
from ai_bot.prompt_manager import PromptManager
from ai_bot.session_factory import AgentSessionFactory
from ai_bot.session_manager import SessionManager
from ai_bot.tools import ToolRegistry, register_builtin_tools
from ai_bot.ui import RichUI


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="阶段二：NapCat QQ 多会话 Agent")
    parser.add_argument("--config", type=Path, help="TOML 配置文件路径")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


async def _run(config: BotConfig, console: Console) -> None:
    data_dir = config.data_dir.resolve()
    work_dir = config.work_dir.resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    ui = RichUI(console)
    llm = OpenAICompatibleLLMClient(config.llm)
    prompts = PromptManager()
    learning_database = LearningDatabase(data_dir / "learning.sqlite3")
    await learning_database.initialize()
    language_learner = LanguageLearningService(
        llm, prompts, learning_database, config
    )
    user_learner = UserLearningService(llm, prompts, learning_database, config)
    registry = ToolRegistry()
    register_builtin_tools(registry, include_files=config.features.file_tools)
    mcp = MCPManager()
    if config.features.mcp:
        ui.show_status("MCP 已开启，但尚未配置 transport provider。")
    await mcp.discover(registry)

    client = NapCatClient(config.napcat)
    factory = AgentSessionFactory(
        config=config,
        llm=llm,
        prompts=prompts,
        registry=registry,
        sender=client,
        ui=ui,
        learning_database=learning_database,
        language_learner=language_learner,
        user_learner=user_learner,
    )
    manager = SessionManager(factory)
    gateway = NapCatGateway(
        manager,
        ignore_self_messages=config.napcat.ignore_self_messages,
    )

    ui.show_status(
        f"{config.bot_name} NapCat 模式已启动，连接 "
        f"{public_websocket_url(config.napcat.websocket_url)}"
    )
    try:
        await client.run(gateway.handle_event)
    finally:
        await client.aclose()
        await gateway.aclose()
        await mcp.aclose()
        await learning_database.aclose()
        await llm.aclose()
        ui.show_status("NapCat、会话和模型资源已释放。")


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
    missing = config.validate_for_napcat()
    if missing:
        console.print("[bold red]缺少有效配置：[/bold red]" + "、".join(missing))
        console.print("请在 config.toml 的 [napcat] 中启用并配置 WebSocket。")
        raise SystemExit(2)
    try:
        asyncio.run(_run(config, console))
    except KeyboardInterrupt:
        console.print("\n[dim]收到中断，NapCat Bot 已结束。[/dim]")


if __name__ == "__main__":
    main()
