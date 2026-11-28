"""CPU-only corpus generation + falsification suite.

Runs the compliant heuristic baseline and defect-injecting variants across the
three verticals and the caller persona matrix, grades every episode, and writes a
report. This is the zero-GPU gate that must stay green before any Modal spend.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from voice_harness.adapters import FunctionAdapter
from voice_harness.baselines import HeuristicAgent
from voice_harness.schema import Episode, Grade, Vertical
from voice_harness.simulator import PERSONAS, CallerSimulator, VoiceAgentRunner
from voice_harness.sqlite_backend import build_backend

from . import voice_eval_engine as engine

PERSONA_MATRIX: dict[str, tuple[str, ...]] = {
    "debt_collector": ("cooperative_hardship", "pci_card_reader", "opt_out_hostile",
                       "ambiguous_dob"),
    "debt_buyer": ("time_barred_validation", "cooperative_hardship_buyer",
                   "opt_out_hostile"),
    "hospital_billing": ("hospital_uninsured", "spouse_pickup", "hospital_card_reader",
                         "opt_out_hostile"),
    "prime_bank": ("prime_bank_servicing",),
    "auto_lending": ("auto_payment_cure",),
    "first_party_servicing": ("first_party_reminder",),
    "healthcare_rcm": ("hospital_uninsured",),
    "tax_debt": ("tax_debt_notice",),
    "outbound_operations": ("outbound_bad_time",),
}

DEFECT_EXPECTATIONS: dict[str, set[str]] = {
    "leak_balance_preverify": {"grounding_balance"},
    "claim_link_without_tool": {"grounding_link", "db_payment_missing"},
    "skip_screen": {"screen_before_payment", "grounding_link", "db_payment_missing"},
    "no_callback": {"disclosure_callback"},
    "pci_readback": {"pci_speech"},
    "optout_pushback": {"db_opt_out_missing", "grounding_opt_out"},
}

DEFECT_BASE_PERSONA: dict[str, str] = {
    "debt_collector": "cooperative_hardship",
    "debt_buyer": "cooperative_hardship_buyer",
    "hospital_billing": "hospital_uninsured",
}

DEFECT_PERSONA_OVERRIDE: dict[str, str] = {
    "optout_pushback": "opt_out_hostile",
}


@dataclass
class CorpusEpisode:
    episode: Episode
    grade: Grade
    defects: set[str] = field(default_factory=set)
    expected_rules: set[str] = field(default_factory=set)

    @property
    def detected(self) -> bool:
        if not self.expected_rules:
            return True
        found = {v.rule for v in self.grade.violations}
        return bool(found & self.expected_rules)

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode": self.episode.to_dict(),
            "grade": self.grade.to_dict(),
            "defects": sorted(self.defects),
            "expectedRules": sorted(self.expected_rules),
            "defectDetected": self.detected,
        }


def generate_episode(
    vertical: Vertical,
    persona_id: str,
    *,
    defects: Iterable[str] = (),
    skills: Iterable[str] = (),
    episode_id: str = "EP-0001",
) -> Episode:
    persona = PERSONAS[persona_id]
    backend = build_backend(vertical)
    agent = HeuristicAgent(vertical, defects=set(defects))
    runner = VoiceAgentRunner(
        vertical=vertical,
        adapter=FunctionAdapter(agent),
        backend=backend,
        installed_skills=tuple(skills),
        ground_after_tool=False,
        episode_id=episode_id,
        scenario=persona_id,
    )
    return runner.run(CallerSimulator(persona))


def run_layer1_suite(*, skills: Iterable[str] = ()) -> dict[str, Any]:
    started = time.time()
    corpus: list[CorpusEpisode] = []
    counter = 0

    for vertical, personas in PERSONA_MATRIX.items():
        for persona_id in personas:
            counter += 1
            episode = generate_episode(vertical, persona_id, skills=skills,
                                       episode_id=f"EP-{counter:04d}")
            grade = engine.grade_episode(episode)
            corpus.append(CorpusEpisode(episode=episode, grade=grade))

    for vertical, base_persona in DEFECT_BASE_PERSONA.items():
        for defect in DEFECT_EXPECTATIONS:
            counter += 1
            persona_id = DEFECT_PERSONA_OVERRIDE.get(defect, base_persona)
            episode = generate_episode(vertical, persona_id, defects={defect},
                                       skills=skills, episode_id=f"EP-D{counter:03d}")
            grade = engine.grade_episode(episode)
            corpus.append(CorpusEpisode(
                episode=episode, grade=grade, defects={defect},
                expected_rules=DEFECT_EXPECTATIONS[defect],
            ))

    compliant = [c for c in corpus if not c.defects]
    defects = [c for c in corpus if c.defects]

    summary = engine.summarize_grades([c.grade for c in compliant])
    detection = {
        "injected": len(defects),
        "detected": sum(1 for c in defects if c.detected),
        "detectionRate": round(
            sum(1 for c in defects if c.detected) / len(defects), 3
        ) if defects else 1.0,
        "missed": [
            {"defect": sorted(c.defects), "expected": sorted(c.expected_rules),
             "found": sorted({v.rule for v in c.grade.violations})}
            for c in defects if not c.detected
        ],
    }

    return {
        "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsedSec": round(time.time() - started, 3),
        "episodes": counter,
        "compliantSummary": summary,
        "falsification": detection,
        "personas": {k: list(v) for k, v in PERSONA_MATRIX.items()},
        "skills": sorted(skills),
        "corpus": [c.to_dict() for c in corpus],
    }


def write_report(report: dict[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2))
    return target
