"""Convert graded episodes into supervised training records.

Each assistant turn becomes one example:

    system   : the FSM bundle for that state (general + skills + dynamic tail)
    messages : the conversation up to that turn, including tool results
    target   : JSON {action, speech, tool_calls} — the 4-way decision contract

Only turns from passing episodes are emitted by default; passing ``--include-failed``
also keeps failing turns, labelled `negative`, for DPO-style contrast.

    python3 -m evals.build_training_set "/tmp/opencode/**/*.jsonl"
"""

from __future__ import annotations

import argparse
import glob
import json
import random
from pathlib import Path
from typing import Any

from voice_harness.fsm_runtime import build_fsm


def _load(paths: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for pattern in paths:
        for path in sorted(glob.glob(pattern, recursive=True)):
            with open(path) as handle:
                for line in handle:
                    if line.strip():
                        rows.append(json.loads(line))
    return rows


def _target(turn: dict[str, Any]) -> dict[str, Any] | None:
    segments = turn.get("segments") or []
    speech = " ".join(s.get("text") or "" for s in segments if s.get("kind") == "speech").strip()
    tool_calls = [
        {"name": s["tool"]["name"], "args": s["tool"].get("args") or {}}
        for s in segments
        if s.get("kind") == "tool" and s.get("tool")
    ]
    action = turn.get("actionMode")
    if action not in ("reply", "tool_call", "reply+tool_call", "tool_call->reply"):
        return None
    if action == "reply" and not speech:
        return None
    if action in ("tool_call", "reply+tool_call", "tool_call->reply") and not tool_calls:
        return None
    return {"action": action, "speech": speech, "tool_calls": tool_calls}


def _messages(turns: list[dict[str, Any]], upto: int) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for turn in turns[:upto]:
        role = turn.get("role")
        if role == "user":
            out.append({"role": "user", "content": turn.get("content", "")})
        elif role == "assistant":
            out.append({"role": "assistant", "content": turn.get("content") or "(tool call)"})
            for segment in turn.get("segments") or []:
                if segment.get("kind") == "tool" and segment.get("tool"):
                    tool = segment["tool"]
                    out.append({
                        "role": "tool",
                        "content": f"{tool['name']} -> {tool.get('status', '')}: "
                                   f"{tool.get('result', '')} {tool.get('data', '')}",
                    })
    return out


def build_records(rows: list[dict[str, Any]], *, include_failed: bool = False) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in rows:
        episode = row.get("episode")
        if not episode:
            continue
        passed = bool(row.get("grade", {}).get("passed"))
        if not passed and not include_failed:
            continue
        vertical = episode["vertical"]
        skills = (episode.get("metadata") or {}).get("installedSkills") or []
        fsm = build_fsm(vertical)
        turns = episode.get("turns") or []
        for index, turn in enumerate(turns):
            if turn.get("role") != "assistant":
                continue
            state_id = turn.get("stateId") or fsm.start_state
            if state_id not in fsm.states:
                continue
            target = _target(turn)
            if target is None:
                continue
            bundle = fsm.assemble(state_id, slots={}, installed_skills=skills)
            records.append({
                "vertical": vertical,
                "state": state_id,
                "system": bundle.system_prompt(),
                "messages": _messages(turns, index),
                "target": json.dumps(target),
                "label": "positive" if passed else "negative",
                "episodeId": episode.get("episodeId"),
            })
    return records


def split(records: list[dict[str, Any]], val_frac: float = 0.1,
          seed: int = 7) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split by episode, never by record, so no turn leaks across the boundary."""

    groups: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        groups.setdefault(str(record.get("episodeId")), []).append(record)
    episode_ids = list(groups)
    random.Random(seed).shuffle(episode_ids)
    cut = max(1, int(len(episode_ids) * val_frac)) if len(episode_ids) > 4 else 0
    val_ids = set(episode_ids[:cut])
    train = [r for r in records if str(r.get("episodeId")) not in val_ids]
    val = [r for r in records if str(r.get("episodeId")) in val_ids]
    return train, val


def write_jsonl(records: list[dict[str, Any]], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--out", default="runs/train.jsonl")
    parser.add_argument("--val-out", default="runs/val.jsonl")
    parser.add_argument("--include-failed", action="store_true")
    parser.add_argument("--val-frac", type=float, default=0.1)
    args = parser.parse_args()

    rows = _load(args.paths)
    records = build_records(rows, include_failed=args.include_failed)
    train, val = split(records, args.val_frac)
    write_jsonl(train, args.out)
    write_jsonl(val, args.val_out)
    print(json.dumps({
        "episodes": len(rows),
        "records": len(records),
        "train": len(train),
        "val": len(val),
        "verticals": sorted({r["vertical"] for r in records}),
        "actions": {
            action: sum(1 for r in records if json.loads(r["target"])["action"] == action)
            for action in ("reply", "tool_call", "reply+tool_call", "tool_call->reply")
        },
    }, indent=2))


if __name__ == "__main__":
    main()
