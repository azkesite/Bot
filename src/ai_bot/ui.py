from __future__ import annotations

from typing import Protocol

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ai_bot.models import PerceptionSnapshot, ToolResult


class UI(Protocol):
    def show_user(self, text: str) -> None: ...

    def show_perception(self, snapshot: PerceptionSnapshot) -> None: ...

    def show_action(self, summary: str) -> None: ...

    def show_tool_result(self, result: ToolResult) -> None: ...

    def show_reply(self, bot_name: str, text: str) -> None: ...

    def show_error(self, text: str) -> None: ...

    def show_status(self, text: str) -> None: ...


class RichUI:
    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()

    def show_user(self, text: str) -> None:
        self.console.print(Panel(text, title="用户", border_style="cyan"))

    def show_perception(self, snapshot: PerceptionSnapshot) -> None:
        table = Table(show_header=False, box=None, padding=(0, 1))
        table.add_column(style="magenta", no_wrap=True)
        table.add_column(style="dim")
        table.add_row("情绪", snapshot.emotion)
        table.add_row("意图", snapshot.cognition)
        table.add_row("Timing", snapshot.timing)
        table.add_row("用户特征", snapshot.user_features)
        self.console.print(Panel(table, title="临时感知", border_style="magenta"))

    def show_action(self, summary: str) -> None:
        self.console.print(f"[yellow]Planner[/yellow]  {summary}")

    def show_tool_result(self, result: ToolResult) -> None:
        preview = result.content if len(result.content) <= 500 else result.content[:500] + "…"
        self.console.print(f"[blue]Tool · {result.name}[/blue]  {preview}")

    def show_reply(self, bot_name: str, text: str) -> None:
        self.console.print(Panel(text, title=bot_name, border_style="green"))

    def show_error(self, text: str) -> None:
        self.console.print(f"[bold red]错误[/bold red]  {text}")

    def show_status(self, text: str) -> None:
        self.console.print(f"[dim]{text}[/dim]")


class NullUI:
    """测试和嵌入式运行使用的无输出 UI。"""

    def show_user(self, text: str) -> None:
        pass

    def show_perception(self, snapshot: PerceptionSnapshot) -> None:
        pass

    def show_action(self, summary: str) -> None:
        pass

    def show_tool_result(self, result: ToolResult) -> None:
        pass

    def show_reply(self, bot_name: str, text: str) -> None:
        pass

    def show_error(self, text: str) -> None:
        pass

    def show_status(self, text: str) -> None:
        pass

