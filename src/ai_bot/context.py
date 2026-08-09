from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from ai_bot.config import BotConfig
from ai_bot.knowledge import KnowledgeStore
from ai_bot.llm import LLMClient, LLMError
from ai_bot.models import Message, SessionState
from ai_bot.prompt_manager import PromptManager

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class MessageBlock:
    messages: list[Message]

    @property
    def important(self) -> bool:
        return any(message.important for message in self.messages)


class ContextManager:
    def __init__(
        self,
        llm: LLMClient,
        prompts: PromptManager,
        knowledge: KnowledgeStore,
        config: BotConfig,
    ) -> None:
        self._llm = llm
        self._prompts = prompts
        self._knowledge = knowledge
        self._config = config

    @staticmethod
    def build_complete_blocks(messages: list[Message]) -> list[MessageBlock]:
        """剔除孤立结果和不完整调用，返回不可拆分的消息块。"""

        blocks: list[MessageBlock] = []
        index = 0
        while index < len(messages):
            message = messages[index]
            if message.role == "tool":
                logger.warning("ContextManager 清除孤立 Tool Result：%s", message.tool_call_id)
                index += 1
                continue
            if message.role == "assistant" and message.tool_calls:
                expected = {call.id for call in message.tool_calls}
                results: list[Message] = []
                cursor = index + 1
                while cursor < len(messages) and messages[cursor].role == "tool":
                    candidate = messages[cursor]
                    if candidate.tool_call_id in expected:
                        results.append(candidate)
                    cursor += 1
                found = {result.tool_call_id for result in results}
                if found == expected and len(results) == len(expected):
                    ordered = [message]
                    by_id = {result.tool_call_id: result for result in results}
                    ordered.extend(by_id[call.id] for call in message.tool_calls)
                    blocks.append(MessageBlock(ordered))
                else:
                    logger.warning(
                        "ContextManager 清除不完整 Tool Call 块：expected=%s found=%s",
                        expected,
                        found,
                    )
                index = cursor
                continue
            blocks.append(MessageBlock([message]))
            index += 1
        return blocks

    async def maybe_compact(self, state: SessionState) -> bool:
        blocks = self.build_complete_blocks(state.messages)
        state.messages = [message for block in blocks for message in block.messages]
        message_count = len(state.messages)
        char_count = sum(len(message.content) for message in state.messages)
        settings = self._config.runtime
        if (
            message_count <= settings.context_max_messages
            and char_count <= settings.context_max_chars
        ):
            return False

        recent = list(
            range(max(0, len(blocks) - settings.keep_recent_blocks), len(blocks))
        )
        recent_start = recent[0] if recent else len(blocks)
        older_important = [
            index
            for index, block in enumerate(blocks[:recent_start])
            if block.important
        ][-4:]
        # 最近块优先，再在预算允许时补入最近的重要旧块；块本身永不拆分。
        priority = list(reversed(recent)) + list(reversed(older_important))
        keep_indices: set[int] = set()
        kept_message_count = 0
        kept_char_count = 0
        for index in priority:
            block = blocks[index]
            block_message_count = len(block.messages)
            block_char_count = sum(len(message.content) for message in block.messages)
            fits = (
                kept_message_count + block_message_count <= settings.context_max_messages
                and kept_char_count + block_char_count <= settings.context_max_chars
            )
            if fits or not keep_indices:
                keep_indices.add(index)
                kept_message_count += block_message_count
                kept_char_count += block_char_count
        old_blocks = [block for index, block in enumerate(blocks) if index not in keep_indices]
        kept_blocks = [block for index, block in enumerate(blocks) if index in keep_indices]
        if not old_blocks:
            # 极端情况下重要消息本身超限，也必须按完整块保留最近部分。
            kept_blocks = blocks[-max(1, settings.keep_recent_blocks) :]
            old_blocks = blocks[: -len(kept_blocks)]

        old_messages = [message for block in old_blocks for message in block.messages]
        if old_messages and self._config.features.context_summary:
            summary, facts = await self._summarize(old_messages, state.summary)
            state.summary = summary
            await self._knowledge.merge(facts)
        state.messages = [message for block in kept_blocks for message in block.messages]
        return True

    async def _summarize(
        self, messages: list[Message], existing_summary: str
    ) -> tuple[str, list[str]]:
        prompt = self._prompts.render(
            "context_summary", persona=self._config.persona
        )
        transcript = "\n".join(
            f"{message.role}: {message.content[:2000]}" for message in messages
        )
        try:
            response = await self._llm.complete(
                model=self._config.llm.perception_model,
                messages=[
                    {"role": "system", "content": prompt},
                    {
                        "role": "user",
                        "content": f"已有摘要：{existing_summary or '无'}\n旧消息：\n{transcript}",
                    },
                ],
                temperature=0.1,
            )
            payload = self._parse_summary_json(response.content)
            summary = str(payload.get("summary") or "").strip()
            facts = payload.get("stable_user_facts") or []
            if not summary or not isinstance(facts, list):
                raise ValueError("摘要 JSON 缺少有效字段")
            return summary, [str(fact) for fact in facts if str(fact).strip()]
        except (LLMError, ValueError, TypeError, json.JSONDecodeError) as exc:
            logger.error("ContextManager.context_summary 失败：%s", exc)
            fallback = transcript[-4000:]
            return f"{existing_summary}\n旧对话压缩记录：\n{fallback}".strip(), []

    @staticmethod
    def _parse_summary_json(text: str) -> dict[str, Any]:
        stripped = text.strip()
        if stripped.startswith("```"):
            lines = stripped.splitlines()
            stripped = "\n".join(lines[1:-1])
            if stripped.lstrip().startswith("json"):
                stripped = stripped.lstrip()[4:].lstrip()
        payload = json.loads(stripped)
        if not isinstance(payload, dict):
            raise TypeError("摘要输出必须是 JSON 对象")
        return payload
