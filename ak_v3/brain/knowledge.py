"""Arknights Operational Knowledge Base loader, search, and stage-aware auto-attachment.

Architecture:
- Tier 1 (Static Prefix-Cached System Prompt): ``kb/00_master_playbook.md`` + ``kb/08_tools_and_guardrails.md``
  Loaded once and kept 100% static so LLM providers hit Prompt Prefix Caching on every turn.
- Tier 2 (Dynamic Stage-Aware Auto-Attached & Queryable Guides): ``kb/01~07,09_*.md``
  Automatically attaches the 1-2 most relevant topic guides to the dynamic User Message
  based on live account facts (chapter, 6★ presence, sanity overflow, failures, active events),
  and supports on-demand lookup via ``query_knowledge(kind="kb", ...)``.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

DEFAULT_KB_DIR = Path(__file__).resolve().parents[2] / "kb"

_CHAPTER_RE = re.compile(r"^(?:[A-Z]*?)(\d+)-\d+$", re.IGNORECASE)


def _extract_chapter_num(stage_code: str) -> int | None:
    clean = str(stage_code or "").strip().upper()
    if not clean or clean.startswith(("TR-", "LS-", "CE-", "CA-", "SK-", "AP-", "PR-")):
        return None
    if clean.startswith("JT8-"):
        return 8
    m = _CHAPTER_RE.match(clean)
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


class ArknightsKnowledgeBase:
    """Thread-safe read-only loader for verified ``kb/*.md`` guides."""

    def __init__(self, kb_dir: Path | str | None = None) -> None:
        self.kb_dir = Path(kb_dir).resolve() if kb_dir is not None else DEFAULT_KB_DIR.resolve()
        self._cache: dict[str, str] = {}
        self._static_system_cache: str | None = None

    def _read_raw(self, filename: str) -> str:
        if filename in self._cache:
            return self._cache[filename]
        if not self.kb_dir.is_dir():
            return ""
        candidate = (self.kb_dir / filename).resolve()
        if not candidate.is_relative_to(self.kb_dir) or candidate.is_symlink() or not candidate.is_file():
            return ""
        text = candidate.read_text(encoding="utf-8").strip()
        self._cache[filename] = text
        return text

    def list_guides(self) -> list[dict[str, str]]:
        """List all available topic guides (excluding static 00/08 system files by default or listing all)."""
        if not self.kb_dir.is_dir():
            return []
        items: list[dict[str, str]] = []
        for path in sorted(self.kb_dir.glob("*.md")):
            resolved = path.resolve()
            if not resolved.is_relative_to(self.kb_dir) or resolved.is_symlink():
                continue
            raw = self._read_raw(path.name)
            lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            title = lines[0].lstrip("#").strip() if lines else path.stem
            items.append({"name": path.stem, "filename": path.name, "title": title})
        return items

    def get_static_system_playbook(self) -> str:
        """Return 100% static Master Playbook + Guardrails text for System Prompt Prefix Caching."""
        if self._static_system_cache is not None:
            return self._static_system_cache
        master = self._read_raw("00_master_playbook.md")
        guardrails = self._read_raw("08_tools_and_guardrails.md")
        parts = [p for p in (master, guardrails) if p]
        self._static_system_cache = "\n\n---\n\n".join(parts)
        return self._static_system_cache

    def read_guide(self, name: str, *, max_chars: int = 10000) -> dict[str, Any]:
        """Read a specific guide by stem, prefix (e.g. '03', 'combat'), or keyword."""
        clean = str(name or "").strip().lower()
        if not clean:
            return {"ok": False, "error": "请指定知识专题名称或关键词", "available": self.list_guides()}
        guides = self.list_guides()
        matched: dict[str, str] | None = None
        for g in guides:
            if clean in (g["name"].lower(), g["filename"].lower()):
                matched = g
                break
        if matched is None:
            for g in guides:
                if clean in g["name"].lower() or clean in g["title"].lower():
                    matched = g
                    break
        if matched is None:
            return {"ok": False, "error": f"未找到知识专题：{name}", "available": guides}
        content = self._read_raw(matched["filename"])
        if max_chars > 0 and len(content) > max_chars:
            content = content[: max_chars - 20] + "\n...[已截断]"
        return {"ok": True, "name": matched["name"], "title": matched["title"], "content": content}

    def search_guides(self, query: str, *, limit: int = 3) -> list[dict[str, str]]:
        """Keyword search across all ``kb/*.md`` guides returning matching sections."""
        q = str(query or "").strip()
        if not q or not self.kb_dir.is_dir():
            return []
        terms = [t.lower() for t in re.split(r"[\s,，、/+]+", q) if t.strip()]
        if not terms:
            return []
        hits: list[tuple[int, dict[str, str]]] = []
        for g in self.list_guides():
            raw = self._read_raw(g["filename"])
            sections = re.split(r"(?m)^(?=##\s)", raw)
            for sec in sections:
                low = sec.lower()
                score = sum(low.count(t) for t in terms)
                if score > 0:
                    first_ln = sec.splitlines()[0].lstrip("#").strip() if sec.splitlines() else g["title"]
                    hits.append(
                        (
                            score,
                            {
                                "guide": g["name"],
                                "section": first_ln[:80],
                                "excerpt": sec.strip()[:1200],
                            },
                        )
                    )
        hits.sort(key=lambda x: -x[0])
        return [item for _, item in hits[: max(1, limit)]]

    def select_auto_guides(self, fact_card: dict[str, Any], *, max_guides: int = 2) -> list[dict[str, str]]:
        """Auto-select the 1-2 most contextually relevant guides for the current account state."""
        chosen_names: list[str] = []

        def _add(stem: str) -> None:
            if stem not in chosen_names and len(chosen_names) < max_guides:
                chosen_names.append(stem)

        snap = fact_card.get("snapshot") if isinstance(fact_card.get("snapshot"), dict) else {}
        squad = fact_card.get("squad") if isinstance(fact_card.get("squad"), dict) else {}
        unlocks = fact_card.get("unlocks") if isinstance(fact_card.get("unlocks"), dict) else {}
        last_rep = fact_card.get("last_mission_report") if isinstance(fact_card.get("last_mission_report"), dict) else {}
        stage_failures = fact_card.get("stage_failures") if isinstance(fact_card.get("stage_failures"), dict) else {}
        stage_code = str(snap.get("stage") or "")
        chapter = _extract_chapter_num(stage_code)
        has_six = bool(squad.get("has_6star", True))
        sanity_overflow = bool(snap.get("sanity_overflow", False))
        has_failures = bool(
            last_rep.get("status") in ("failed", "need_rescue")
            or any(
                isinstance(v, dict) and int(v.get("fail_count", 0) or 0) >= 1
                for v in stage_failures.values()
            )
        )
        infrast_unlocked = bool(unlocks.get("infrast_unlocked", False))
        active_events = bool(fact_card.get("active_events"))

        # Priority 1: Recent failure / unknown roadblock -> combat diagnosis + unknown situations playbook.
        if has_failures:
            _add("07_unknown_situations_playbook")
            _add("03_combat_and_leak_diagnosis")
        # Priority 2: No 6★ yet -> early milestones + newbie gacha/reward loop.
        if not has_six:
            _add("06_gacha_and_recruit")
            _add("01_campaign_milestones")
        # Priority 3: Sanity overflow or active event -> sanity/resource/event shop economics.
        if sanity_overflow or active_events:
            _add("04_sanity_events_and_shops")
        # Priority 4: Early chapters (0-3) -> milestones + operator squad/training.
        if chapter is not None and chapter <= 3:
            _add("01_campaign_milestones")
            _add("02_operators_and_squad")
        elif chapter is not None and chapter >= 4:
            _add("02_operators_and_squad")
            _add("09_endgame_and_extra_systems")
        # Fallback: operator guide + base/economy.
        if infrast_unlocked:
            _add("05_base_243_and_daily")
        _add("02_operators_and_squad")
        _add("04_sanity_events_and_shops")

        results: list[dict[str, str]] = []
        for stem in chosen_names[:max_guides]:
            res = self.read_guide(stem, max_chars=5500)
            if res.get("ok"):
                results.append(
                    {
                        "name": str(res["name"]),
                        "title": str(res["title"]),
                        "content": str(res["content"]),
                    }
                )
        return results
