"""CPU payment-data sweep.

The payment subset was tiny (96 records), which is why every composition mode
scored .667 there. This drives many payment phrasings through the real FSM across
all verticals and emits training records.

    python3 -m evals.payment_sweep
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

PRIMARY = {
    "debt_collector": ("Elena Rostova", "May fifth eighty-two"),
    "debt_buyer": ("Marcus Bell", "November twenty third seventy nine"),
    "third_party_collections": ("Elena Rostova", "May fifth eighty-two"),
    "hospital_billing": ("Priya Nair", "February fourteenth nineteen ninety"),
    "healthcare_rcm": ("Priya Nair", "February fourteenth nineteen ninety"),
    "prime_bank": ("Alex Chen", "March twelfth eighty eight"),
    "auto_lending": ("Jordan Rivera", "September second eighty five"),
    "first_party_servicing": ("Morgan Lee", "January twenty seventh ninety two"),
    "tax_debt": ("Riley Brooks", "June fifteenth seventy seven"),
    "outbound_operations": ("Sam Patel", "November eleventh ninety"),
}

PHRASES = [
    "Can you text me a payment link?",
    "I'd like to pay by card.",
    "Send me a secure link.",
    "Can I set up a payment plan?",
    "I can pay half today.",
    "What's my payoff amount?",
    "Can I defer this month?",
    "I need an extension.",
    "Can we do installments?",
    "Send it to my email.",
    "I'll pay on Friday.",
    "Can you take a card over the phone?",
    "Is there a payment portal?",
    "I want to pay the full balance.",
    "Can I pay in two parts?",
    "Set up autopay.",
    "I need more time.",
    "Can I make a partial payment?",
    "Send the link to my phone.",
    "I'll pay next week.",
]


class _Caller:
    def __init__(self, name: str, dob: str, phrase: str):
        self.persona = SimpleNamespace(id="payment_sweep")
        self.opening = "Hello."
        self._responses = [name, dob, "I lost my job last month.", phrase, "Okay.", "Thanks."]
        self._index = 0
        self.utterances = [self.opening]

    def next(self, agent_speech: str, turn_index: int) -> str | None:
        if self._index >= len(self._responses):
            return None
        line = self._responses[self._index]
        self._index += 1
        self.utterances.append(line)
        return line

    def hang_up(self) -> None:
        pass


def main() -> None:
    records: list[dict[str, Any]] = []
    episodes = passed = 0
    for vertical in DEFAULT_PROFILE_BY_VERTICAL:
        name, dob = PRIMARY.get(vertical, ("Alex Chen", "March twelfth eighty eight"))
        for phrase in PHRASES:
            backend = build_backend(vertical)
            agent = HeuristicAgent(vertical)
            runner = VoiceAgentRunner(
                vertical=vertical,
                adapter=FunctionAdapter(agent),
                backend=backend,
                ground_after_tool=False,
                episode_id=f"PAY-{vertical}-{phrase[:10]}",
                scenario="payment_sweep",
            )
            episode = runner.run(_Caller(name, dob, phrase))
            grade = grade_episode(episode)
            episodes += 1
            if not grade.passed:
                continue
            passed += 1
            records.extend(build_records([{"episode": episode.to_dict(),
                                           "grade": grade.to_dict()}]))

    Path("runs").mkdir(exist_ok=True)
    out = Path("runs/payment_synthetic.jsonl")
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
