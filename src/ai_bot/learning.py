from __future__ import annotations

import asyncio
import json
import logging
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from ai_bot.channels.models import SessionMessage
from ai_bot.config import BotConfig
from ai_bot.llm import LLMClient
from ai_bot.prompt_manager import PromptManager

logger = logging.getLogger(__name__)


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalized(value: str, *, limit: int = 300) -> str:
    return " ".join(value.strip().lower().split())[:limit]


def _json_payload(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        stripped = "\n".join(lines[1:-1]).strip()
        if stripped.lower().startswith("json"):
            stripped = stripped[4:].lstrip()
    payload = json.loads(stripped)
    if not isinstance(payload, dict):
        raise TypeError("学习模型输出必须是 JSON 对象")
    return payload


@dataclass(frozen=True, slots=True)
class ExpressionEntry:
    key: str
    description: str
    example: str = ""


@dataclass(frozen=True, slots=True)
class JargonEntry:
    term: str
    meaning: str
    example: str = ""


@dataclass(frozen=True, slots=True)
class UserKnowledgeEntry:
    user_id: str
    fact: str
    category: str = "general"


@dataclass(frozen=True, slots=True)
class LearningContext:
    expressions: tuple[str, ...] = ()
    jargon: tuple[str, ...] = ()
    user_facts: tuple[str, ...] = ()


class LearningDatabase:
    """共享 SQLite 学习库；连接按操作创建，写操作通过异步锁串行化。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._write_lock = asyncio.Lock()
        self._init_lock = asyncio.Lock()
        self._initialized = False

    async def initialize(self) -> None:
        if self._initialized:
            return
        async with self._init_lock:
            if self._initialized:
                return
            await asyncio.to_thread(self._initialize_sync)
            self._initialized = True

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=5.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 5000")
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize_sync(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS schema_version (
                    version INTEGER NOT NULL
                );
                INSERT INTO schema_version(version)
                SELECT 1 WHERE NOT EXISTS (SELECT 1 FROM schema_version);

                CREATE TABLE IF NOT EXISTS expressions (
                    session_id TEXT NOT NULL,
                    normalized_key TEXT NOT NULL,
                    expression_key TEXT NOT NULL,
                    description TEXT NOT NULL,
                    example TEXT NOT NULL DEFAULT '',
                    source_message_ids TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (session_id, normalized_key)
                );

                CREATE TABLE IF NOT EXISTS jargon (
                    session_id TEXT NOT NULL,
                    normalized_key TEXT NOT NULL,
                    term TEXT NOT NULL,
                    meaning TEXT NOT NULL,
                    example TEXT NOT NULL DEFAULT '',
                    source_message_ids TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (session_id, normalized_key)
                );

                CREATE TABLE IF NOT EXISTS user_knowledge (
                    user_id TEXT NOT NULL,
                    normalized_fact TEXT NOT NULL,
                    fact TEXT NOT NULL,
                    category TEXT NOT NULL,
                    source_message_ids TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, normalized_fact)
                );

                CREATE INDEX IF NOT EXISTS idx_expressions_updated
                    ON expressions(session_id, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_jargon_updated
                    ON jargon(session_id, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_user_knowledge_updated
                    ON user_knowledge(user_id, updated_at DESC);
                """
            )

    async def merge_language(
        self,
        session_id: str,
        expressions: Sequence[ExpressionEntry],
        jargon: Sequence[JargonEntry],
        source_message_ids: Sequence[str],
    ) -> None:
        await self.initialize()
        async with self._write_lock:
            await asyncio.to_thread(
                self._merge_language_sync,
                session_id,
                tuple(expressions),
                tuple(jargon),
                tuple(source_message_ids),
            )

    def _merge_language_sync(
        self,
        session_id: str,
        expressions: tuple[ExpressionEntry, ...],
        jargon: tuple[JargonEntry, ...],
        source_message_ids: tuple[str, ...],
    ) -> None:
        now = _utc_iso()
        sources = json.dumps(source_message_ids, ensure_ascii=False)
        with self._connect() as connection:
            for entry in expressions:
                key = _normalized(entry.key)
                if not key or not entry.description.strip():
                    continue
                connection.execute(
                    """
                    INSERT INTO expressions(
                        session_id, normalized_key, expression_key, description,
                        example, source_message_ids, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id, normalized_key) DO UPDATE SET
                        expression_key=excluded.expression_key,
                        description=excluded.description,
                        example=excluded.example,
                        source_message_ids=excluded.source_message_ids,
                        updated_at=excluded.updated_at
                    """,
                    (
                        session_id,
                        key,
                        entry.key.strip()[:300],
                        entry.description.strip()[:1000],
                        entry.example.strip()[:1000],
                        sources,
                        now,
                    ),
                )
            for entry in jargon:
                key = _normalized(entry.term)
                if not key or not entry.meaning.strip():
                    continue
                connection.execute(
                    """
                    INSERT INTO jargon(
                        session_id, normalized_key, term, meaning, example,
                        source_message_ids, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id, normalized_key) DO UPDATE SET
                        term=excluded.term,
                        meaning=excluded.meaning,
                        example=excluded.example,
                        source_message_ids=excluded.source_message_ids,
                        updated_at=excluded.updated_at
                    """,
                    (
                        session_id,
                        key,
                        entry.term.strip()[:300],
                        entry.meaning.strip()[:1000],
                        entry.example.strip()[:1000],
                        sources,
                        now,
                    ),
                )

    async def merge_user_knowledge(
        self,
        entries: Sequence[UserKnowledgeEntry],
        source_ids_by_user: dict[str, Sequence[str]],
    ) -> None:
        await self.initialize()
        async with self._write_lock:
            await asyncio.to_thread(
                self._merge_user_knowledge_sync,
                tuple(entries),
                {key: tuple(value) for key, value in source_ids_by_user.items()},
            )

    def _merge_user_knowledge_sync(
        self,
        entries: tuple[UserKnowledgeEntry, ...],
        source_ids_by_user: dict[str, tuple[str, ...]],
    ) -> None:
        now = _utc_iso()
        with self._connect() as connection:
            for entry in entries:
                normalized_fact = _normalized(entry.fact, limit=500)
                if not entry.user_id.strip() or not normalized_fact:
                    continue
                sources = json.dumps(
                    source_ids_by_user.get(entry.user_id, ()), ensure_ascii=False
                )
                connection.execute(
                    """
                    INSERT INTO user_knowledge(
                        user_id, normalized_fact, fact, category,
                        source_message_ids, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(user_id, normalized_fact) DO UPDATE SET
                        fact=excluded.fact,
                        category=excluded.category,
                        source_message_ids=excluded.source_message_ids,
                        updated_at=excluded.updated_at
                    """,
                    (
                        entry.user_id,
                        normalized_fact,
                        entry.fact.strip()[:1000],
                        entry.category.strip()[:100] or "general",
                        sources,
                        now,
                    ),
                )

    async def retrieve(
        self,
        session_id: str,
        user_ids: Sequence[str],
        topic: str,
        *,
        limit: int = 5,
    ) -> LearningContext:
        await self.initialize()
        return await asyncio.to_thread(
            self._retrieve_sync,
            session_id,
            tuple(dict.fromkeys(user_ids)),
            topic,
            limit,
        )

    def _retrieve_sync(
        self,
        session_id: str,
        user_ids: tuple[str, ...],
        topic: str,
        limit: int,
    ) -> LearningContext:
        with self._connect() as connection:
            expression_rows = connection.execute(
                """
                SELECT expression_key, description FROM expressions
                WHERE session_id = ? ORDER BY updated_at DESC LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
            jargon_rows = connection.execute(
                """
                SELECT term, meaning FROM jargon
                WHERE session_id = ? ORDER BY updated_at DESC LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
            user_rows: list[sqlite3.Row] = []
            if user_ids:
                placeholders = ",".join("?" for _ in user_ids)
                user_rows = connection.execute(
                    f"""
                    SELECT user_id, fact FROM user_knowledge
                    WHERE user_id IN ({placeholders})
                    ORDER BY updated_at DESC LIMIT ?
                    """,
                    (*user_ids, limit * max(1, len(user_ids))),
                ).fetchall()

        topic_tokens = _tokens(topic)
        facts = [f"QQ:{row['user_id']} {row['fact']}" for row in user_rows]
        if topic_tokens:
            matching = [fact for fact in facts if topic_tokens & _tokens(fact)]
            if matching:
                facts = matching
        return LearningContext(
            expressions=tuple(
                f"{row['expression_key']}：{row['description']}"
                for row in expression_rows
            ),
            jargon=tuple(f"{row['term']}：{row['meaning']}" for row in jargon_rows),
            user_facts=tuple(facts[: limit * max(1, len(user_ids))]),
        )

    async def count(self, table: str) -> int:
        if table not in {"expressions", "jargon", "user_knowledge"}:
            raise ValueError("不支持的数据表")
        await self.initialize()
        return await asyncio.to_thread(self._count_sync, table)

    def _count_sync(self, table: str) -> int:
        with self._connect() as connection:
            row = connection.execute(f"SELECT COUNT(*) AS total FROM {table}").fetchone()
        return int(row["total"])

    async def aclose(self) -> None:
        """连接按操作释放，此方法用于统一生命周期接口。"""


class LanguageLearningService:
    def __init__(
        self,
        llm: LLMClient,
        prompts: PromptManager,
        database: LearningDatabase,
        config: BotConfig,
    ) -> None:
        self._llm = llm
        self._prompts = prompts
        self._database = database
        self._config = config

    async def learn(
        self, session_id: str, messages: tuple[SessionMessage, ...]
    ) -> None:
        prompt = self._prompts.render(
            "language_learning", persona=self._config.persona
        )
        response = await self._llm.complete(
            model=self._config.llm.perception_model,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": _learning_transcript(messages)},
            ],
            temperature=0.1,
        )
        payload = _json_payload(response.content)
        expressions = _expression_entries(payload.get("expressions"))
        jargon = _jargon_entries(payload.get("jargon"))
        await self._database.merge_language(
            session_id,
            expressions,
            jargon,
            [message.message_id for message in messages],
        )


class UserLearningService:
    def __init__(
        self,
        llm: LLMClient,
        prompts: PromptManager,
        database: LearningDatabase,
        config: BotConfig,
    ) -> None:
        self._llm = llm
        self._prompts = prompts
        self._database = database
        self._config = config

    async def learn(
        self, session_id: str, messages: tuple[SessionMessage, ...]
    ) -> None:
        del session_id
        prompt = self._prompts.render(
            "user_learning", persona=self._config.persona
        )
        response = await self._llm.complete(
            model=self._config.llm.perception_model,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": _learning_transcript(messages)},
            ],
            temperature=0.1,
        )
        payload = _json_payload(response.content)
        valid_users = {message.user_id for message in messages}
        entries = _user_entries(payload.get("users"), valid_users)
        source_ids = {
            user_id: [
                message.message_id
                for message in messages
                if message.user_id == user_id
            ]
            for user_id in valid_users
        }
        await self._database.merge_user_knowledge(entries, source_ids)


def _learning_transcript(messages: Sequence[SessionMessage]) -> str:
    rows = [
        {
            "message_id": message.message_id,
            "user_id": message.user_id,
            "sender_name": message.sender_name,
            "text": message.text[:2000],
        }
        for message in messages
    ]
    return json.dumps(rows, ensure_ascii=False)


def _expression_entries(raw: Any) -> tuple[ExpressionEntry, ...]:
    if not isinstance(raw, list):
        raise TypeError("expressions 必须是数组")
    result: list[ExpressionEntry] = []
    for item in raw[:50]:
        if not isinstance(item, dict):
            continue
        key = item.get("key")
        description = item.get("description")
        example = item.get("example", "")
        if isinstance(key, str) and isinstance(description, str):
            result.append(
                ExpressionEntry(
                    key=key,
                    description=description,
                    example=example if isinstance(example, str) else "",
                )
            )
    return tuple(result)


def _jargon_entries(raw: Any) -> tuple[JargonEntry, ...]:
    if not isinstance(raw, list):
        raise TypeError("jargon 必须是数组")
    result: list[JargonEntry] = []
    for item in raw[:50]:
        if not isinstance(item, dict):
            continue
        term = item.get("term")
        meaning = item.get("meaning")
        example = item.get("example", "")
        if isinstance(term, str) and isinstance(meaning, str):
            result.append(
                JargonEntry(
                    term=term,
                    meaning=meaning,
                    example=example if isinstance(example, str) else "",
                )
            )
    return tuple(result)


def _user_entries(raw: Any, valid_users: set[str]) -> tuple[UserKnowledgeEntry, ...]:
    if not isinstance(raw, list):
        raise TypeError("users 必须是数组")
    result: list[UserKnowledgeEntry] = []
    for user in raw[:100]:
        if not isinstance(user, dict):
            continue
        user_id = str(user.get("user_id", "")).strip()
        if user_id not in valid_users:
            continue
        facts = user.get("facts")
        if not isinstance(facts, list):
            continue
        for fact in facts[:20]:
            if not isinstance(fact, dict):
                continue
            text = fact.get("fact")
            category = fact.get("category", "general")
            if isinstance(text, str):
                result.append(
                    UserKnowledgeEntry(
                        user_id=user_id,
                        fact=text,
                        category=category if isinstance(category, str) else "general",
                    )
                )
    return tuple(result)


def _tokens(text: str) -> set[str]:
    latin = re.findall(r"[a-zA-Z0-9_]{2,}", text.lower())
    chinese = re.findall(r"[\u4e00-\u9fff]", text)
    return set(latin + chinese)
