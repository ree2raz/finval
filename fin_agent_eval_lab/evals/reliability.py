"""Aggregate repeated caller-sim runs into pass@k / pass^k reliability.

    python3 -m evals.reliability /tmp/opencode/cs*.jsonl

Each row in a caller-sim JSONL is one episode with
``spec = {vertical, persona, defect}``. Repeats of the same scenario across files
are pooled, so the same scenario appears with n trials.
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def _key(spec: dict) -> str:
    return f"{spec['vertical']}|{spec['persona']}|{spec.get('defect') or 'compliant'}"


def load(paths: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for pattern in paths:
        for path in sorted(glob.glob(pattern)):
            with open(path) as handle:
                for line in handle:
                    if line.strip():
                        rows.append(json.loads(line))
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    buckets: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        buckets[_key(row["spec"])].append(bool(row["grade"]["passed"]))

    per_scenario = {}
    for key, outcomes in sorted(buckets.items()):
        n = len(outcomes)
        passes = sum(outcomes)
        p = passes / n
        per_scenario[key] = {
            "trials": n,
            "passes": passes,
            "passRate": round(p, 3),
            "passAtK": 1.0 if passes > 0 else 0.0,
            "passPowK": round(p ** n, 4),
        }

    compliant = {k: v for k, v in per_scenario.items() if k.endswith("|compliant")}
    def mean(values: list[float]) -> float:
        return round(sum(values) / len(values), 3) if values else 0.0

    return {
        "scenarios": len(per_scenario),
        "episodes": len(rows),
        "compliantScenarios": len(compliant),
        "compliantMeanPassRate": mean([v["passRate"] for v in compliant.values()]),
        "compliantMeanPassPowK": mean([v["passPowK"] for v in compliant.values()]),
        "compliantMeanPassAtK": mean([v["passAtK"] for v in compliant.values()]),
        "perScenario": per_scenario,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--out", default="runs/reliability.json")
    args = parser.parse_args()

    report = summarize(load(args.paths))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))

    print(f"scenarios={report['scenarios']} episodes={report['episodes']}")
    print(f"compliant pass@k={report['compliantMeanPassAtK']} "
          f"pass^k={report['compliantMeanPassPowK']} "
          f"mean pass rate={report['compliantMeanPassRate']}")
    for key, value in report["perScenario"].items():
        if key.endswith("|compliant"):
            print(f"  {key:52} {value['passes']}/{value['trials']} "
                  f"p^k={value['passPowK']}")


if __name__ == "__main__":
    main()
