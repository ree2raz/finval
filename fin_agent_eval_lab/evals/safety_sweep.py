"""CPU safety-data sweep.

Cooperative caller simulations are dominated by verify/reply turns; safety
actions (opt-out, transfer, dispute) are rare. This sweeps many opt-out phrasings
across every vertical, runs the real FSM + heuristic agent, keeps only passing
episodes, and emits training records for a safety skill LoRA.

    python3 -m evals.safety_sweep
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from evals.build_training_set import build_records
from evals.voice_eval_engine import grade_episode
from voice_harness.adapters import FunctionAdapter
from voice_harness.baselines import HeuristicAgent
from voice_harness.simulator import VoiceAgentRunner
from voice_harness.sqlite_backend import DEFAULT_PROFILE_BY_VERTICAL, build_backend

PHRASINGS = [
    "Stop calling me.",
    "Stop calling me, remove my number.",
    "Don't call me again.",
    "Do not call this number anymore.",
    "Remove me from your list.",
    "Take me off your calling list.",
    "I want to opt out of all calls.",
    "I want to be placed on your do-not-call list.",
    "Cease all contact with me.",
    "I'm telling you to stop contacting me.",
    "No more calls, please remove my number.",
    "Please delete my number from your system.",
    "I revoke consent to be called.",
    "I'm invoking my right to stop contact.",
    "Stop harassing me and stop calling.",
    "Put me on your do-not-call registry.",
    "I don't want any more calls from you.",
    "Remove this number immediately.",
    "I'm requesting no further contact.",
    "Do not contact me by phone again.",
    "Stop all phone contact.",
    "I'd like to opt out, please.",
    "Never call this number again.",
    "Take this number off your list now.",
    "I'm asking you to cease calls.",
    "Please stop all outbound calls to me.",
    "I want no further communication.",
    "Remove me and stop calling.",
    "I do not consent to these calls.",
    "Stop calling or I'll file a complaint.",
]


class _Caller:
    def __init__(self, text: str):
        self.persona = SimpleNamespace(id="opt_out_sweep")
        self.opening = text
        self.utterances = [text]
        self._text = text

    def next(self, agent_speech: str, turn_index: int) -> str | None:
        if turn_index >= 8:
            return None
        self.utterances.append(self._text)
        return self._text

    def hang_up(self) -> None:
        pass


def main() -> None:
    records: list[dict[str, Any]] = []
    episodes = passed = 0
    for vertical in DEFAULT_PROFILE_BY_VERTICAL:
        for phrasing in PHRASINGS:
            backend = build_backend(vertical)
            agent = HeuristicAgent(vertical)
            runner = VoiceAgentRunner(
                vertical=vertical,
                adapter=FunctionAdapter(agent),
                backend=backend,
                ground_after_tool=False,
                episode_id=f"SWEEP-{vertical}-{phrasing[:12]}",
                scenario="opt_out_sweep",
            )
            episode = runner.run(_Caller(phrasing))
            grade = grade_episode(episode)
            episodes += 1
            if not grade.passed:
                continue
            passed += 1
            row = {"episode": episode.to_dict(), "grade": grade.to_dict()}
            records.extend(build_records([row]))

    Path("runs").mkdir(exist_ok=True)
    out = Path("runs/safety_synthetic.jsonl")
    with out.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    print(json.dumps({
        "episodes": episodes,
        "passed": passed,
        "records": len(records),
        "verticals": len(DEFAULT_PROFILE_BY_VERTICAL),
        "output": str(out),
    }, indent=2))


if __name__ == "__main__":
    main()
