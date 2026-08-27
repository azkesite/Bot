from __future__ import annotations

import asyncio

import pytest

from ai_bot.channels.models import GroupInfo, SenderInfo, SessionMessage
from ai_bot.config import FeatureFlags
from ai_bot.knowledge import KnowledgeStore
from ai_bot.learning import (
    ExpressionEntry,
    JargonEntry,
    LanguageLearningService,
    LearningDatabase,
    UserKnowledgeEntry,
    UserLearningService,
)
from ai_bot.models import LLMResponse, PerceptionSnapshot, SessionState, ToolCall
from ai_bot.perception import PerceptionService
from ai_bot.planner import Replyer
from ai_bot.prompt_manager import PromptManager
from ai_bot.tools import ToolContext, ToolExecutor, ToolRegistry, register_builtin_tools
from tests.helpers import ScriptedLLM, make_config


def message(index: int, *, user_id: str = "1000") -> SessionMessage:
    return SessionMessage(
        message_id=str(index),
        text=f"消息 {index}",
        sender=SenderInfo(user_id, nickname="成员"),
        group_info=GroupInfo("88"),
    )


@pytest.mark.asyncio
async def test_sqlite_learning_is_persistent_scoped_and_global_by_qq(tmp_path):
    path = tmp_path / "learning.sqlite3"
    database = LearningDatabase(path)
    await database.merge_language(
        "group:88",
        [ExpressionEntry("短句", "喜欢使用简短句子", "收到")],
        [JargonEntry("开香槟", "过早庆祝", "先别开香槟")],
        ["1"],
    )
    await database.merge_language(
        "group:99",
        [ExpressionEntry("长文", "经常发送长段说明")],
        [],
        ["2"],
    )
    await database.merge_user_knowledge(
        [UserKnowledgeEntry("1000", "喜欢 Python", "preference")],
        {"1000": ["1"]},
    )

    reopened = LearningDatabase(path)
    group_88 = await reopened.retrieve("group:88", ["1000"], "Python")
    group_99 = await reopened.retrieve("group:99", ["1000"], "Python")

    assert any("简短" in item for item in group_88.expressions)
    assert not any("长文" in item for item in group_88.expressions)
    assert any("长文" in item for item in group_99.expressions)
    assert group_88.jargon == ("开香槟：过早庆祝",)
    assert group_88.user_facts == ("QQ:1000 喜欢 Python",)
    assert group_99.user_facts == group_88.user_facts


@pytest.mark.asyncio
async def test_sqlite_concurrent_upserts_do_not_lose_user_facts(tmp_path):
    database = LearningDatabase(tmp_path / "learning.sqlite3")

    await asyncio.gather(
        *(
            database.merge_user_knowledge(
                [UserKnowledgeEntry("1000", f"稳定事实 {index}")],
                {"1000": [str(index)]},
            )
            for index in range(30)
        )
    )
    await database.merge_user_knowledge(
        [UserKnowledgeEntry("1000", "稳定事实 1")],
        {"1000": ["new"]},
    )

    assert await database.count("user_knowledge") == 30


@pytest.mark.asyncio
async def test_learning_services_parse_strict_json_and_write_three_tables(tmp_path):
    config = make_config(tmp_path)
    llm = ScriptedLLM(
        [
            LLMResponse(
                '{"expressions":[{"key":"省略主语","description":"常用短句"}],'
                '"jargon":[{"term":"开香槟","meaning":"提前庆祝"}]}'
            ),
            LLMResponse(
                '{"users":[{"user_id":"1000","facts":'
                '[{"fact":"喜欢异步编程","category":"preference"}]}]}'
            ),
        ]
    )
    database = LearningDatabase(tmp_path / "learning.sqlite3")
    messages = (message(1), message(2))

    await LanguageLearningService(
        llm, PromptManager(), database, config
    ).learn("group:88", messages)
    await UserLearningService(
        llm, PromptManager(), database, config
    ).learn("group:88", messages)

    assert await database.count("expressions") == 1
    assert await database.count("jargon") == 1
    assert await database.count("user_knowledge") == 1


@pytest.mark.asyncio
async def test_perception_retrieves_learned_context_for_current_participant(tmp_path):
    features = FeatureFlags(
        emotion=False,
        cognition=False,
        timing=False,
        user_profile=False,
        file_tools=False,
        context_summary=False,
        mcp=False,
        language_learning=True,
        user_learning=True,
    )
    config = make_config(tmp_path, features=features)
    database = LearningDatabase(tmp_path / "learning.sqlite3")
    await database.merge_language(
        "group:88",
        [ExpressionEntry("短句", "偏好简短表达")],
        [JargonEntry("开香槟", "提前庆祝")],
        ["1"],
    )
    await database.merge_user_knowledge(
        [UserKnowledgeEntry("1000", "喜欢 Python")],
        {"1000": ["1"]},
    )
    service = PerceptionService(
        ScriptedLLM([]),
        PromptManager(),
        KnowledgeStore(tmp_path / "legacy.json"),
        config,
        learning_database=database,
        session_id="group:88",
    )

    snapshot = await service.refresh(
        SessionState(), "Python", participant_ids=("1000",)
    )

    assert "喜欢 Python" in snapshot.user_features
    assert "偏好简短表达" in snapshot.expressions
    assert "提前庆祝" in snapshot.jargon


@pytest.mark.asyncio
async def test_send_message_injects_learning_context_into_replyer_prompt(tmp_path):
    config = make_config(tmp_path)
    llm = ScriptedLLM([LLMResponse("收到，先不急着开香槟。")])
    state = SessionState(
        perception=PerceptionSnapshot(
            user_features="QQ:1000 喜欢 Python",
            expressions="偏好简短表达",
            jargon="开香槟：提前庆祝",
        )
    )
    registry = ToolRegistry()
    register_builtin_tools(registry, include_files=False)
    context = ToolContext(
        state=state,
        replyer=Replyer(llm, PromptManager(), config),
        input_queue=asyncio.Queue(),
        work_dir=tmp_path,
        runtime=config.runtime,
    )

    result = await ToolExecutor(registry).execute(
        ToolCall("send", "send_message", {"reason": "回应用户"}), context
    )

    system_prompt = llm.calls[0]["messages"][0]["content"]
    assert result.content == "收到，先不急着开香槟。"
    assert "偏好简短表达" in system_prompt
    assert "开香槟：提前庆祝" in system_prompt
