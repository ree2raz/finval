#!/usr/bin/env python3
"""Run the CPU-only Layer-1 voice-eval suite and write a report.

Usage (from ``fin_agent_eval_lab``):
    python3 run_layer1_suite.py
    python3 run_layer1_suite.py --skills dob_entity_mmddyyyy,turn_memory_ack
"""

from __future__ import annotations

import argparse
import json

from evals.corpus import run_layer1_suite, write_report


def main() -> None:
    parser = argparse.ArgumentParser(description="FinVal Layer-1 voice eval suite")
    parser.add_argument("--skills", default="",
                        help="Comma-separated skill ids to compile into the agent")
    parser.add_argument("--out", default="runs/layer1_suite.json",
                        help="Report output path")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    skills = [s.strip() for s in args.skills.split(",") if s.strip()]
    report = run_layer1_suite(skills=skills)
    path = write_report(report, args.out)

    if not args.quiet:
        print(f"Wrote {path}")
        print(json.dumps({
            "episodes": report["episodes"],
            "compliant": report["compliantSummary"],
            "falsification": report["falsification"],
        }, indent=2))


if __name__ == "__main__":
    main()
