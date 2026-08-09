from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class UserFact:
    text: str
    updated_at: str


class KnowledgeStore:
    """轻量 JSON 用户特征库；写入采用临时文件替换，避免半写状态。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = asyncio.Lock()

    async def retrieve(self, topic: str, limit: int = 5) -> list[str]:
        async with self._lock:
            facts = await asyncio.to_thread(self._load_sync)
        tokens = self._tokens(topic)
        ranked = sorted(
            facts,
            key=lambda fact: len(tokens & self._tokens(fact.text)),
            reverse=True,
        )
        relevant = [fact.text for fact in ranked if tokens & self._tokens(fact.text)]
        return (relevant or [fact.text for fact in ranked])[:limit]

    async def merge(self, facts: list[str]) -> None:
        cleaned = [fact.strip() for fact in facts if isinstance(fact, str) and fact.strip()]
        if not cleaned:
            return
        async with self._lock:
            existing = await asyncio.to_thread(self._load_sync)
            by_text = {fact.text: fact for fact in existing}
            now = datetime.now(timezone.utc).isoformat()
            for text in cleaned:
                by_text[text] = UserFact(text=text[:500], updated_at=now)
            try:
                await asyncio.to_thread(
                    self._save_sync, list(by_text.values())[-200:]
                )
            except OSError as exc:
                logger.error("KnowledgeStore 写入失败：%s", exc)

    def _load_sync(self) -> list[UserFact]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return [
                UserFact(text=str(item["text"]), updated_at=str(item["updated_at"]))
                for item in data.get("facts", [])
            ]
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
            logger.error("KnowledgeStore 读取失败：%s", exc)
            return []

    def _save_sync(self, facts: list[UserFact]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(f"{self.path.suffix}.tmp")
        payload = {"version": 1, "facts": [asdict(fact) for fact in facts]}
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(self.path)

    @staticmethod
    def _tokens(text: str) -> set[str]:
        latin = re.findall(r"[a-zA-Z0-9_]{2,}", text.lower())
        chinese = re.findall(r"[\u4e00-\u9fff]", text)
        return set(latin + chinese)
