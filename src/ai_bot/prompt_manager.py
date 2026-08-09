from __future__ import annotations

from pathlib import Path
from string import Template


class PromptManager:
    def __init__(self, prompt_dir: Path | None = None) -> None:
        self._prompt_dir = prompt_dir or Path(__file__).parent / "prompts"
        self._cache: dict[str, str] = {}

    def render(self, name: str, **values: str) -> str:
        if name not in self._cache:
            path = self._prompt_dir / f"{name}.txt"
            self._cache[name] = path.read_text(encoding="utf-8")
        return Template(self._cache[name]).safe_substitute(values)
