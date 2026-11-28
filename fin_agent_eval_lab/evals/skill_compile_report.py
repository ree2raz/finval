"""Build-time skill compilation report ($0 GPU).

Quantifies the cost of installing skills into an agent: prompt tokens added to the
static KV prefix vs the per-state tail, which states a skill binds to, and any
conflicts. Also verifies the static prefix is byte-stable across states for a given
skill set (the property that makes prompt caching work).

    python3 run_skill_report.py
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Iterable

from voice_harness.fsm_runtime import build_fsm
from voice_harness.skills import SKILLS, skill_ids
from voice_harness.sqlite_backend import DEFAULT_PROFILE_BY_VERTICAL

VERTICALS = tuple(DEFAULT_PROFILE_BY_VERTICAL)


def _prefix_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def report_for(vertical: str, skills: Iterable[str]) -> dict[str, Any]:
    fsm = build_fsm(vertical)
    skills = list(skills)
    states: dict[str, Any] = {}
    prefix_hashes: set[str] = set()
    total_static = total_tail = 0

    for state_id in fsm.states:
        bundle = fsm.assemble(state_id, slots={}, installed_skills=skills)
        prefix_hashes.add(_prefix_hash(bundle.static_prefix))
        total_static += bundle.static_prefix_tokens
        total_tail += bundle.dynamic_tail_tokens
        states[state_id] = {
            "staticPrefixTokens": bundle.static_prefix_tokens,
            "dynamicTailTokens": bundle.dynamic_tail_tokens,
            "tools": [t["name"] for t in bundle.tools],
            "appliedSkills": bundle.applied_skills,
            "conflicts": bundle.conflicts,
        }

    return {
        "vertical": vertical,
        "skills": skills,
        "states": states,
        "totalStaticTokens": total_static,
        "totalTailTokens": total_tail,
        "totalTokens": total_static + total_tail,
        "prefixStable": len(prefix_hashes) == 1,
        "conflicts": sorted({c for s in states.values() for c in s["conflicts"]}),
    }


def build_report() -> dict[str, Any]:
    subsets: list[list[str]] = [[]]
    subsets += [[s] for s in skill_ids()]
    subsets.append(skill_ids())

    rows = []
    for vertical in VERTICALS:
        baseline = report_for(vertical, [])
        for subset in subsets:
            row = report_for(vertical, subset)
            row["installOverheadTokens"] = row["totalTokens"] - baseline["totalTokens"]
            rows.append(row)

    return {
        "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "skillCatalog": {sid: SKILLS[sid].manifest() for sid in skill_ids()},
        "rows": rows,
    }


def main() -> None:
    report = build_report()
    Path("runs").mkdir(exist_ok=True)
    path = Path("runs/skill_compile_report.json")
    path.write_text(json.dumps(report, indent=2))

    print(f"Wrote {path}")
    print(f"{'vertical':18} {'skills':>2} {'tokens':>7} {'overhead':>9} {'stable':>7} {'conflicts':>10}")
    for row in report["rows"]:
        print(
            f"{row['vertical']:18} {len(row['skills']):>2} {row['totalTokens']:>7} "
            f"{row['installOverheadTokens']:>9} {str(row['prefixStable']):>7} "
            f"{len(row['conflicts']):>10}"
        )


if __name__ == "__main__":
    main()
