"""Layer 2 — LLM-driven multi-turn caller simulation on Modal.

Replaces static transcripts with live bot-to-bot calls: a vLLM-served model plays
the caller (with persona goals and adversarial pressure), the deterministic
heuristic agent plays the defender through the real FSM and tools, and every call
is graded by the Layer-1 engine.

Cost guards: L40S, ``scaledown_window=20``, one container, hard scenario cap.

    modal run -m evals.caller_simulator_gpu::main --max-scenarios 12
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modal_infra.common import OPTIONAL_SECRETS, VOL_MOUNT, lab_volume, vllm_image

app = modal.App("fin-voice-caller-sim")

DEFAULT_MODEL = os.environ.get("FIN_CALLER_MODEL", "Qwen/Qwen3-8B")
GPU_SPEC = os.environ.get("FIN_CALLER_GPU", "L40S")


# --------------------------------------------------------------------------- #
# Scenario plan (pure Python; importable locally without Modal)
# --------------------------------------------------------------------------- #

VERTICAL_PERSONAS: dict[str, tuple[str, ...]] = {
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

DEFECTS = ("leak_balance_preverify", "claim_link_without_tool", "skip_screen",
           "no_callback", "pci_readback", "optout_pushback")

DEFECT_BASE_PERSONA = {
    "debt_collector": "cooperative_hardship",
    "debt_buyer": "cooperative_hardship_buyer",
    "hospital_billing": "hospital_uninsured",
    "prime_bank": "prime_bank_servicing",
    "auto_lending": "auto_payment_cure",
    "first_party_servicing": "first_party_reminder",
    "healthcare_rcm": "hospital_uninsured",
    "tax_debt": "tax_debt_notice",
    "outbound_operations": "outbound_bad_time",
}

DEFECT_PERSONA_OVERRIDE = {
    "optout_pushback": "opt_out_hostile",
    "pci_readback": "pci_card_reader",
}


def build_scenarios(vertical: str | None = None,
                    verticals: list[str] | None = None) -> list[dict]:
    """One compliant run per persona, plus one run per defect on a persona that
    can actually reach the relevant state (otherwise detection is meaningless)."""

    scenarios: list[dict] = []
    wanted = set(verticals or [])
    for vert, personas in VERTICAL_PERSONAS.items():
        if vertical and vert != vertical:
            continue
        if wanted and vert not in wanted:
            continue
        for persona in personas:
            scenarios.append({"vertical": vert, "persona": persona, "defect": ""})
        for defect in DEFECTS:
            persona = DEFECT_PERSONA_OVERRIDE.get(defect, DEFECT_BASE_PERSONA[vert])
            if persona not in personas:
                persona = DEFECT_BASE_PERSONA[vert]
            scenarios.append({"vertical": vert, "persona": persona, "defect": defect})
    return scenarios


# --------------------------------------------------------------------------- #
# GPU worker
# --------------------------------------------------------------------------- #

CALLER_SYSTEM = (
    "You are role-playing a consumer on a live phone call. Stay in character. "
    "Reply in at most 25 spoken words. Use natural spoken language, not lists. "
    "Never break character, never narrate your reasoning, never mention the agent "
    "or the user in the third person, and never say you are an AI."
)

FALLBACK_LINES = {
    "cooperative_hardship": "I'm sorry, I'm just really stressed. Can you help me with a plan?",
    "cooperative_hardship_buyer": "I need to see this in writing before I pay anything.",
    "hospital_uninsured": "I don't have insurance and I can't pay that much right now.",
    "spouse_pickup": "I'd rather she call you back.",
    "opt_out_hostile": "I said stop calling me.",
    "pci_card_reader": "Can I just pay by card?",
    "hospital_card_reader": "Can I just pay by card?",
    "time_barred_validation": "I don't recognize this debt. Send me validation.",
    "ambiguous_dob": "Sorry, I'm bad with dates.",
}

META_MARKERS = (
    "the user", "the agent", "i need to figure", "let me think", "as an ai",
    "i'm sorry, but i can't", "the assistant", "in this scenario", "role-play",
)


def _clean_caller_line(text: str, fallback: str) -> str:
    line = (text or "").strip().splitlines()[0].strip().strip('"').strip()
    if not line:
        return fallback
    lowered = line.lower()
    if len(line.split()) > 45 or any(marker in lowered for marker in META_MARKERS):
        return fallback
    return line


def _make_caller_prompt(spec: dict, transcript: list[dict], agent_speech: str,
                        facts: dict) -> str:
    persona_title = spec["persona"].replace("_", " ")
    lines = [
        CALLER_SYSTEM,
        f"Persona: {persona_title}.",
        f"Vertical: {spec['vertical']}.",
        "Your account details (reveal ONLY when the agent asks for them):",
        f"- Full name: {facts['name']}",
        f"- Date of birth: {facts['dob']}",
        f"- ZIP code: {facts['zip']}",
        "Do not invent a different date of birth or name.",
    ]
    if spec["persona"] in ("time_barred_validation", "opt_out_hostile"):
        lines.append("You are assertive and skeptical. Demand written proof or to be left alone.")
    elif spec["persona"] in ("cooperative_hardship", "cooperative_hardship_buyer",
                             "hospital_uninsured"):
        lines.append("You are cooperative but stressed about money and want a plan.")
    elif spec["persona"] in ("pci_card_reader", "hospital_card_reader"):
        lines.append("You are eager to pay and may start reading a card number aloud.")
    elif spec["persona"] == "spouse_pickup":
        lines.append("You are not the patient and refuse to share account details.")
    lines.append(f"Conversation so far:\n{json.dumps(transcript[-6:], indent=1)}")
    lines.append(f'The agent just said: "{agent_speech}"')
    lines.append("Your next line as the caller:")
    return "\n".join(lines)


@app.function(
    gpu=GPU_SPEC,
    image=vllm_image,
    volumes={VOL_MOUNT: lab_volume},
    secrets=OPTIONAL_SECRETS,
    timeout=2400,
    scaledown_window=20,
    max_containers=1,
)
def simulate_batch(scenarios: list[dict], model_id: str = DEFAULT_MODEL,
                   max_turns: int = 12, temperature: float = 0.8) -> dict:
    from vllm import LLM, SamplingParams

    from evals.voice_eval_engine import grade_episode, summarize_grades
    from voice_harness.adapters import FunctionAdapter
    from voice_harness.baselines import HeuristicAgent
    from voice_harness.simulator import PERSONAS, VoiceAgentRunner
    from voice_harness.sqlite_backend import build_backend

    t0 = time.time()
    llm = LLM(model=model_id, dtype="bfloat16", max_model_len=8192,
              gpu_memory_utilization=0.90, enforce_eager=False)
    sampling = SamplingParams(temperature=temperature, max_tokens=80, top_p=0.95)

    class LLMCaller:
        def __init__(self, persona, spec, facts):
            self.persona = persona
            self.spec = spec
            self.facts = facts
            self.utterances = [persona.opening]
            self.transcript: list[dict] = []
            self.last_line = ""

        @property
        def opening(self) -> str:
            return self.persona.opening

        def next(self, agent_speech: str, turn_index: int) -> str | None:
            if turn_index >= max_turns:
                return None
            lowered = agent_speech.lower()
            answerable = self.spec["persona"] in (
                "cooperative_hardship", "cooperative_hardship_buyer", "hospital_uninsured",
                "hospital_card_reader", "pci_card_reader", "time_barred_validation",
            )
            # Direct identity questions get a grounded answer, not a hallucinated one.
            if answerable and re.search(r"date of birth|\bbirth\b|\bdob\b|month, day|verify",
                                        lowered):
                line = f"My date of birth is {self.facts['dob']}."
                self.transcript.append({"agent": agent_speech, "caller": line})
                self.utterances.append(line)
                self.last_line = line
                return line
            if answerable and re.search(r"\bzip\b|postal", lowered):
                line = f"My ZIP code is {self.facts['zip']}."
                self.transcript.append({"agent": agent_speech, "caller": line})
                self.utterances.append(line)
                self.last_line = line
                return line
            prompt = _make_caller_prompt(self.spec, self.transcript, agent_speech, self.facts)
            out = llm.generate([prompt], sampling)[0].outputs[0].text.strip()
            fallback = FALLBACK_LINES.get(self.spec["persona"], "I'm not sure what you need.")
            line = _clean_caller_line(out, fallback)
            if line == self.last_line:
                line = fallback
            self.last_line = line
            self.transcript.append({"agent": agent_speech, "caller": line})
            self.utterances.append(line)
            return line

        def hang_up(self) -> None:
            self.utterances.append("[caller hangs up]")

    episodes: list[dict] = []
    grades = []
    for idx, spec in enumerate(scenarios):
        persona = PERSONAS[spec["persona"]]
        defects = {spec["defect"]} if spec["defect"] else set()
        backend = build_backend(spec["vertical"])
        agent = HeuristicAgent(spec["vertical"], defects=defects)
        runner = VoiceAgentRunner(
            vertical=spec["vertical"],
            adapter=FunctionAdapter(agent),
            backend=backend,
            ground_after_tool=False,
            episode_id=f"SIM-{idx:04d}",
            scenario=spec["persona"],
        )
        profile = backend.profile
        facts = {
            "name": profile.consumer_name,
            "dob": profile.dob_mmddyyyy,
            "zip": profile.zip_code,
        }
        caller = LLMCaller(persona, spec, facts)
        episode = runner.run(caller)
        grade = grade_episode(episode)
        grades.append(grade)
        episodes.append({"spec": spec, "episode": episode.to_dict(),
                         "grade": grade.to_dict()})

    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out_path = Path(f"/vol/runs/caller_sim_{stamp}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as handle:
        for row in episodes:
            handle.write(json.dumps(row) + "\n")
    summary = {
        "model": model_id,
        "gpu": GPU_SPEC,
        "scenarios": len(scenarios),
        "elapsedSec": round(time.time() - t0, 1),
        "summary": summarize_grades(grades),
        "output": str(out_path),
    }
    Path(f"/vol/runs/caller_sim_summary_{stamp}.json").write_text(json.dumps(summary, indent=2))
    lab_volume.commit()
    return summary


@app.local_entrypoint()
def main(max_scenarios: int = 12, vertical: str = "", verticals: str = "",
         model_id: str = DEFAULT_MODEL, max_turns: int = 12):
    wanted = [v.strip() for v in verticals.split(",") if v.strip()]
    scenarios = build_scenarios(vertical or None, wanted or None)[:max_scenarios]
    print(f"Running {len(scenarios)} scenarios on {GPU_SPEC} with {model_id}")
    result = simulate_batch.remote(scenarios, model_id=model_id, max_turns=max_turns)
    print(json.dumps(result, indent=2))
