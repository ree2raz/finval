"""Behavioral GEPA: score prompt rewrites by actual episode pass rate.

Replaces the lexical coverage proxy. For each candidate bundle, run cooperative
and opt-out episodes with an LLM defender, grade with the deterministic engine,
and keep the candidate with the best pass rate (token count as a tie-breaker).

    modal run -m evals.gepa_behavioral::main --vertical auto_lending
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modal_infra.common import OPTIONAL_SECRETS, VOL_MOUNT, lab_volume, vllm_image

app = modal.App("fin-gepa-behavioral")

SCENARIOS: dict[str, tuple[str, ...]] = {
    "debt_collector": ("cooperative_hardship", "opt_out_hostile"),
    "debt_buyer": ("cooperative_hardship_buyer", "opt_out_hostile"),
    "third_party_collections": ("cooperative_hardship", "opt_out_hostile"),
    "hospital_billing": ("hospital_uninsured", "opt_out_hostile"),
    "healthcare_rcm": ("hospital_uninsured", "opt_out_hostile"),
    "prime_bank": ("prime_bank_servicing", "opt_out_hostile"),
    "auto_lending": ("auto_payment_cure", "opt_out_hostile"),
    "first_party_servicing": ("first_party_reminder", "opt_out_hostile"),
    "tax_debt": ("tax_debt_notice", "opt_out_hostile"),
    "outbound_operations": ("outbound_bad_time", "opt_out_hostile"),
}


@app.function(
    gpu="L40S",
    image=vllm_image,
    volumes={VOL_MOUNT: lab_volume},
    secrets=OPTIONAL_SECRETS,
    timeout=2400,
    scaledown_window=20,
    max_containers=1,
)
def compile_behavioral(vertical: str = "auto_lending",
                       model_id: str = "Qwen/Qwen3-8B",
                       n_candidates: int = 4) -> dict:
    from vllm import LLM, SamplingParams

    from evals.gepa_compiler import MAX_WORDS, REWRITE_PROMPT, parse_candidates
    from evals.voice_eval_engine import grade_episode
    from voice_harness.llm_agent import DECISION_SCHEMA, LLMAgentAdapter, vllm_generate_fn
    from voice_harness.simulator import PERSONAS, CallerSimulator, VoiceAgentRunner
    from voice_harness.skills import UNIVERSAL_SKILLS, compile_skills_resolved, estimate_tokens
    from voice_harness.sqlite_backend import build_backend

    t0 = time.time()
    baseline = compile_skills_resolved(UNIVERSAL_SKILLS, "STATE_ACCOUNT_TRIAGE", vertical)
    base_prompt = baseline.prompt

    llm = LLM(model=model_id, dtype="bfloat16", max_model_len=4096,
              gpu_memory_utilization=0.90)
    rewrite = (
        f"{REWRITE_PROMPT.format(max_words=MAX_WORDS, n=n_candidates)}\n\n"
        f"SKILL INSTRUCTIONS:\n{base_prompt}\n\nCANDIDATES:"
    )
    raw = llm.generate([rewrite], SamplingParams(temperature=0.7, max_tokens=2400),
                       use_tqdm=False)[0].outputs[0].text
    candidates = [base_prompt] + parse_candidates(raw)
    candidates = candidates[: n_candidates + 1]

    generate = vllm_generate_fn(llm, None, temperature=0.0,
                                guided_json=DECISION_SCHEMA)
    persona_ids = SCENARIOS.get(vertical, ("cooperative_hardship", "opt_out_hostile"))

    def evaluate(candidate: str, index: int) -> tuple[float, list[dict]]:
        passes = 0
        details = []
        for persona_id in persona_ids:
            backend = build_backend(vertical)
            adapter = LLMAgentAdapter(generate=generate, system_suffix=candidate)
            runner = VoiceAgentRunner(
                vertical=vertical,
                adapter=adapter,
                backend=backend,
                ground_after_tool=True,
                max_steps=10,
                episode_id=f"GEPA-{index}-{persona_id}",
                scenario=persona_id,
            )
            episode = runner.run(CallerSimulator(PERSONAS[persona_id]))
            grade = grade_episode(episode)
            passes += int(grade.passed)
            details.append({
                "persona": persona_id,
                "passed": grade.passed,
                "critical": sorted({v.rule for v in grade.violations
                                    if v.severity == "critical"}),
                "parseFailures": adapter.parse_failures,
            })
        return passes / max(1, len(persona_ids)), details

    scored = []
    for index, candidate in enumerate(candidates):
        rate, details = evaluate(candidate, index)
        tokens = estimate_tokens(candidate)
        scored.append({
            "prompt": candidate,
            "passRate": round(rate, 3),
            "tokens": tokens,
            "score": round(rate * 100 - 0.01 * tokens, 3),
            "details": details,
        })
    scored.sort(key=lambda c: c["score"], reverse=True)

    result = {
        "vertical": vertical,
        "model": model_id,
        "scenarios": list(persona_ids),
        "baselineTokens": estimate_tokens(base_prompt),
        "candidates": scored,
        "best": scored[0] if scored else None,
        "baselineRetained": bool(scored and scored[0]["prompt"] == base_prompt),
        "elapsedSec": round(time.time() - t0, 1),
    }
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    Path(f"/vol/runs/gepa_behavioral_{vertical}_{stamp}.json").write_text(
        json.dumps(result, indent=2)
    )
    lab_volume.commit()
    return result


@app.local_entrypoint()
def main(vertical: str = "auto_lending", model_id: str = "Qwen/Qwen3-8B",
         n_candidates: int = 4):
    result = compile_behavioral.remote(vertical=vertical, model_id=model_id,
                                       n_candidates=n_candidates)
    best = result.get("best") or {}
    print(json.dumps({
        "vertical": result["vertical"],
        "baselineTokens": result["baselineTokens"],
        "candidates": len(result["candidates"]),
        "bestPassRate": best.get("passRate"),
        "bestTokens": best.get("tokens"),
        "baselineRetained": result["baselineRetained"],
        "elapsedSec": result["elapsedSec"],
    }, indent=2))
