"""Tests for durable memory expansion (depot/campaign/friend_supports) and ContextManager."""

from __future__ import annotations

from pathlib import Path

from ak_v3.brain.context_manager import (
    ContextManager,
    filter_meaningful_diary,
    select_relevant_lessons,
)
from ak_v3.brain.memory import CoalaMemory
from ak_v3.contracts import (
    CampaignMilestone,
    CampaignState,
    DiaryEntry,
    FriendSupportUnit,
    LessonEntry,
)


def test_memory_depot_campaign_and_friends_persistence(tmp_path: Path) -> None:
    mem_dir = tmp_path / "mem"
    mem = CoalaMemory(mem_dir)

    saved = mem.save_depot(
        {
            "items": [
                {"id": "2001", "name": "基础作战记录", "count": 5},   # 1,000 EXP
                {"id": "2002", "name": "初级作战记录", "count": 4},   # 1,600 EXP
                {"id": "2003", "name": "中级作战记录", "count": 2},   # 2,000 EXP
                {"id": "2004", "name": "高级作战记录", "count": 1},   # 2,000 EXP
                {"id": "7003", "name": "寻访凭证", "count": 4},
                {"id": "7004", "name": "十连寻访凭证", "count": 1},
                {"id": "pick_5", "name": "5★干员自选券", "count": 1},
            ]
        }
    )
    assert saved.total_exp == 6600
    assert saved.permits_single == 4
    assert saved.permits_ten == 1
    assert saved.selector_tickets == ["5★干员自选券"]

    mem.consume_depot_exp(2200)
    reloaded = CoalaMemory(mem_dir)
    depot = reloaded.get_depot()
    assert depot.total_exp == 4400
    assert depot.permits_ten == 1

    c_state = CampaignState(
        phase_label="early_progression",
        active_milestone_id="newbie_gacha_6star",
        target_stage="TR-8",
        milestones=[CampaignMilestone(id="newbie_gacha_6star", title="新手十连", status="in_progress")],
        core_squad=["阿米娅", "白面鸮"],
        pending_user_decisions=["问博士5星自选券"],
        last_strategy_summary="先抽十连再推TR-8",
    )
    mem.save_campaign_state(c_state)
    loaded_c = reloaded.load_campaign_state()
    assert loaded_c.active_milestone_id == "newbie_gacha_6star"
    assert loaded_c.core_squad == ["阿米娅", "白面鸮"]
    assert loaded_c.pending_user_decisions == ["问博士5星自选券"]

    mem.save_friend_supports(
        [
            FriendSupportUnit(name="银灰", elite=2, level=80, skill=3, owner="TheLeiXie#8005"),
            {"name": "艾雅法拉", "elite": 2, "level": 70, "skill": 3, "owner": "12900ks#5185"},
        ]
    )
    friends = reloaded.get_friend_supports()
    assert [f.name for f in friends] == ["银灰", "艾雅法拉"]


def test_filter_diary_removes_boilerplate_and_ranks_lessons() -> None:
    diary = [
        DiaryEntry(summary="我先把资源补起来：刷 3 把 LS-1 拿作战记录。", phase="idle"),
        DiaryEntry(summary="这一轮已经走满步数上限，我先歇几秒马上接着往下推进。", phase="idle"),
        DiaryEntry(summary="救援操作已将画面恢复至 HOME，交回本地任务编排器。", phase="idle"),
        DiaryEntry(summary="停止无效试探，转去刷 LS-1 自产经验书。", phase="idle"),
    ]
    kept = filter_meaningful_diary(diary, limit=3)
    summaries = [d.summary for d in kept]
    assert len(summaries) == 2
    assert all("走满步数上限" not in s and "交回本地任务编排器" not in s for s in summaries)

    lessons = [
        LessonEntry(stage="0-9", lesson="0-9 旧章节心得"),
        LessonEntry(stage="", lesson="通用经验：先锋开局站蓝门前"),
        LessonEntry(stage="1-4", lesson="1-4 同章经验"),
        LessonEntry(stage="1-6", lesson="1-6 高甲需要阿米娅法伤"),
    ]
    ranked = select_relevant_lessons(
        lessons,
        target_stage="1-6",
        cleared_3star={"0-9", "1-4"},
        limit=3,
    )
    assert ranked[0].stage == "1-6"
    assert ranked[1].stage == ""  # generic stays above 3★-cleared stage
    assert all(item.stage != "0-9" for item in ranked)


def test_context_manager_compacts_25_turns_within_budget_preserving_tool_pairs() -> None:
    cm = ContextManager(budgets={"rescue": 6000, "strategic": 4000, "full": 10000})
    messages: list[dict] = [
        {"role": "system", "content": "SYS" * 100},
        {"role": "user", "content": "推进主线"},
    ]
    big_marks = [{"id": idx, "cls": "btn", "text": f"按钮{idx}"} for idx in range(30)]
    for step in range(25):
        tc_id = f"call_{step}"
        messages.append(
            {
                "role": "assistant",
                "content": f"第 {step} 步观察与思考，这里故意写一段较长的分析文本用来模拟真实长轮次上下文增长。",
                "tool_calls": [
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {"name": "ui_observe", "arguments": "{}"},
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tc_id,
                "content": (
                    f'{{"ok":true,"code":"OK","data":{{"scene":"STAGE_MAP","changed":true,'
                    f'"marks":{big_marks}}},"latency_ms":120}}'
                ),
            }
        )

    compacted = cm.compact_messages(messages, mode="rescue", keep_recent_tool_turns=2)
    total_chars = sum(len(str(m.get("content") or "")) for m in compacted)
    assert total_chars <= 6500  # strictly bounded far below original ~25k+ chars

    # Every role="tool" message MUST immediately follow an assistant with its matching tool_call_id.
    known_ids: set[str] = set()
    for idx, msg in enumerate(compacted):
        if msg.get("role") == "assistant":
            for tc in msg.get("tool_calls") or ():
                known_ids.add(tc["id"])
        elif msg.get("role") == "tool":
            assert msg["tool_call_id"] in known_ids
            assert idx > 0
