"""Automated factual integrity tests for the Arknights operational Knowledge Base (`kb/`).

Cross-checks every referenced operator, stage code, promotion LMD cost, level cap,
and core game mechanic in `kb/*.md` against official `data/` extracts and known
anti-hallucination invariants.
"""

from __future__ import annotations

import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent.parent
KB_DIR = ROOT / "kb"
DATA_DIR = ROOT / "data"

EXPECTED_KB_FILES = (
    "00_master_playbook.md",
    "01_campaign_milestones.md",
    "02_operators_and_squad.md",
    "03_combat_and_leak_diagnosis.md",
    "04_sanity_events_and_shops.md",
    "05_base_243_and_daily.md",
    "06_gacha_and_recruit.md",
    "07_unknown_situations_playbook.md",
    "08_tools_and_guardrails.md",
    "09_endgame_and_extra_systems.md",
)

# Verified key operators that appear in `kb/` guides with their official rarity & profession.
KEY_OPERATORS_EXPECTED: dict[str, tuple[int, str]] = {
    "芬": (3, "先锋"),
    "克洛丝": (3, "狙击"),
    "玫兰莎": (3, "近卫"),
    "史都华德": (3, "术师"),
    "斑点": (3, "重装"),
    "米格鲁": (3, "重装"),
    "安赛尔": (3, "医疗"),
    "桃金娘": (4, "先锋"),
    "蛇屠箱": (4, "重装"),
    "古米": (4, "重装"),
    "调香师": (4, "医疗"),
    "苏苏洛": (4, "医疗"),
    "砾": (4, "特种"),
    "深海色": (4, "辅助"),
    "伊桑": (4, "特种"),
    "阿米娅": (5, "术师"),
    "白面鸮": (5, "医疗"),
    "拉普兰德": (5, "近卫"),
    "德克萨斯": (5, "先锋"),
    "幽灵鲨": (5, "近卫"),
    "蜜莓": (5, "医疗"),
    "维什戴尔": (6, "狙击"),
    "逻各斯": (6, "术师"),
    "玛恩纳": (6, "近卫"),
    "纯烬艾雅法拉": (6, "医疗"),
    "棘刺": (6, "近卫"),
    "山": (6, "近卫"),
    "泥岩": (6, "重装"),
    "塞雷娅": (6, "重装"),
    "黍": (6, "重装"),
    "伊内丝": (6, "先锋"),
    "风笛": (6, "先锋"),
    "银灰": (6, "近卫"),
    "能天使": (6, "狙击"),
}


def _load_operators_by_name() -> dict[str, dict]:
    raw = json.loads((DATA_DIR / "operators_compact.json").read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        return {str(v.get("name", k)): v for k, v in raw.items() if isinstance(v, dict)}
    return {str(v["name"]): v for v in raw if isinstance(v, dict) and v.get("name")}


def _load_stages() -> dict[str, dict]:
    raw = json.loads((DATA_DIR / "stages_compact.json").read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    return raw


def test_kb_completeness_size_and_hygiene() -> None:
    assert KB_DIR.is_dir(), "kb/ directory must exist"
    present = sorted(p.name for p in KB_DIR.glob("*.md"))
    assert present == sorted(EXPECTED_KB_FILES)

    master_txt = (KB_DIR / "00_master_playbook.md").read_text(encoding="utf-8")
    # Master playbook must be substantive yet compact enough to sit in Prefix-Cached System Prompt.
    assert 4000 <= len(master_txt.encode("utf-8")) <= 14000

    total_bytes = sum((KB_DIR / name).stat().st_size for name in EXPECTED_KB_FILES)
    assert total_bytes >= 55000, f"Expected rich KB >= 55KB, got {total_bytes} bytes"

    # Zero private NAS / hardware leakage across all KB files.
    forbidden_host = re.compile(r"\b(?:nas|n100|fnos|beelink|eq13|m4_host)\b|nas_|nas本地", re.IGNORECASE)
    for name in EXPECTED_KB_FILES:
        txt = (KB_DIR / name).read_text(encoding="utf-8")
        assert not forbidden_host.search(txt), f"Unexpected host-specific wording in kb/{name}"


def test_kb_anti_hallucination_and_zero_known_myths() -> None:
    all_text = "\n".join((KB_DIR / name).read_text(encoding="utf-8") for name in EXPECTED_KB_FILES)

    # Typo guard: official CN name is 安赛尔 (not 安塞尔).
    assert "安塞尔" not in all_text
    assert "安赛尔" in all_text

    # Recruitment summoner guard: 4★ summoner is 深海色 (never confuse with 深靛).
    assert "深靛" not in all_text
    assert "深海色" in all_text

    # Base 243 guard: must be 2 贸易站 + 4 制造站 + 3 发电站 (never 2 发电站).
    base_txt = (KB_DIR / "05_base_243_and_daily.md").read_text(encoding="utf-8")
    assert "2 贸易站 + 4 制造站 + 3 发电站" in base_txt
    assert not re.search(r"2\s*个?发电站", base_txt)

    # Economy & annihilation guards.
    econ_txt = (KB_DIR / "04_sanity_events_and_shops.md").read_text(encoding="utf-8")
    for token in ("1200", "1600", "1700", "1800", "258", "38", "180"):
        assert token in econ_txt, f"Missing verified economy/annihilation milestone {token}"

    # Hard P0 safety guards in master playbook & gacha guide.
    gacha_txt = (KB_DIR / "06_gacha_and_recruit.md").read_text(encoding="utf-8")
    assert "380" in gacha_txt and "21" in gacha_txt
    assert "至纯源石" in gacha_txt and "自选" in gacha_txt


def test_kb_operators_and_rules_match_official_gamedata() -> None:
    ops = _load_operators_by_name()
    rules = json.loads((DATA_DIR / "progression_rules_compact.json").read_text(encoding="utf-8"))

    # Verify every key operator cited in KB matches official rarity & profession.
    all_text = "\n".join((KB_DIR / name).read_text(encoding="utf-8") for name in EXPECTED_KB_FILES)
    for op_name, (exp_rarity, exp_prof) in KEY_OPERATORS_EXPECTED.items():
        assert op_name in all_text, f"Expected key operator {op_name} to be covered in kb/"
        assert op_name in ops, f"Operator {op_name} missing from official operators_compact.json"
        assert int(ops[op_name]["rarity"]) == exp_rarity
        assert str(ops[op_name]["profession"]) == exp_prof

    # Verify promotion LMD costs and level caps in kb/02_operators_and_squad.md match official progression rules.
    op_guide = (KB_DIR / "02_operators_and_squad.md").read_text(encoding="utf-8")
    evolve_gold = rules["evolve_gold_cost"]
    expected_gold_strs = [
        f"{evolve_gold[2][0]:,}",  # 3★ E1: 10,000
        f"{evolve_gold[3][0]:,}",  # 4★ E1: 15,000
        f"{evolve_gold[3][1]:,}",  # 4★ E2: 60,000
        f"{evolve_gold[4][0]:,}",  # 5★ E1: 20,000
        f"{evolve_gold[4][1]:,}",  # 5★ E2: 120,000
        f"{evolve_gold[5][0]:,}",  # 6★ E1: 30,000
        f"{evolve_gold[5][1]:,}",  # 6★ E2: 180,000
    ]
    for g_str in expected_gold_strs:
        assert g_str in op_guide, f"Official promotion cost {g_str} missing from kb/02_operators_and_squad.md"

    max_lv = rules["max_level"]
    for rarity_caps in max_lv:
        for cap in rarity_caps:
            assert str(cap) in op_guide, f"Official level cap {cap} missing from kb/02_operators_and_squad.md"


def test_kb_stages_and_ap_costs_match_official_gamedata() -> None:
    stages = _load_stages()
    stage_re = re.compile(r"^(?:[0-9]+-[0-9]+|JT8-[0-9]+|(?:LS|CE|CA|SK|AP)-[1-6]|PR-[A-D]-[12])$")

    cited_stages: set[str] = set()
    for name in EXPECTED_KB_FILES:
        txt = (KB_DIR / name).read_text(encoding="utf-8")
        for tok in re.findall(r"`([^`]+)`", txt):
            if stage_re.match(tok):
                assert tok in stages, f"Unknown stage code `{tok}` cited in kb/{name}"
                cited_stages.add(tok)

    # Confirm core milestone and resource stages are covered and verify exact AP costs stated in kb/01 & kb/04.
    for required_code in ("0-11", "1-5", "1-7", "1-10", "2-7", "2-10", "3-8", "4-10", "JT8-2", "LS-5", "CE-5", "PR-A-1", "PR-B-2"):
        assert required_code in cited_stages

    milestone_txt = (KB_DIR / "01_campaign_milestones.md").read_text(encoding="utf-8")
    for line in milestone_txt.splitlines():
        m = re.match(r"^\|\s*`([^`]+)`\s*\|\s*([^|]+?)\s*\|\s*(\d+)\s*\|", line)
        if m:
            code, sname, ap_str = m.group(1), m.group(2).strip(), int(m.group(3))
            assert code in stages
            assert stages[code]["name"] == sname, f"Stage name mismatch for {code}: {sname} != {stages[code]['name']}"
            assert int(stages[code]["ap_cost"]) == ap_str, f"AP cost mismatch for {code}: {ap_str} != {stages[code]['ap_cost']}"

    econ_txt = (KB_DIR / "04_sanity_events_and_shops.md").read_text(encoding="utf-8")
    for code, ap_str in re.findall(r"`((?:LS|CE|CA|SK|AP)-[1-6]|PR-[A-D]-[12])`\((\d+)\)", econ_txt):
        assert int(stages[code]["ap_cost"]) == int(ap_str), f"Resource AP mismatch for {code}"
