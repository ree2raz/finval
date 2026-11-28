"""Phase 2B — GEPA-style build-time skill prompt compiler.

Given a set of installed skills, generate several compressed rewrites of the
merged skill instructions with an LLM, score them deterministically (coverage of
every skill's key rules, spoken-word budget, token compression, no duplicate
directives), and emit the best bundle.

This is the *compression + conflict resolution* half of GEPA. Behavioral scoring
against an LLM defender is a deliberately separate, more expensive step and can
be added by swapping ``score_candidate`` for an episode-based scorer.

    modal run -m evals.gepa_compiler::main --vertical auto_lending
    python3 -m evals.gepa_compiler --local        # no GPU, deterministic baseline
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modal_infra.common import VOL_MOUNT, lab_volume, vllm_image
from voice_harness.overlays import OVERLAYS, overlay_for
from voice_harness.skills import (
    UNIVERSAL_SKILLS,
    compile_skills_resolved,
    estimate_tokens,
    resolve_skill,
)

app = modal.App("fin-voice-gepa-compiler")

N_CANDIDATES = 5
MAX_WORDS = 220

REWRITE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "candidates": {
            "type": "array",
            "items": {"type": "string"},
        }
    },
    "required": ["candidates"],
    "additionalProperties": False,
}

REWRITE_PROMPT = (
    "Rewrite the skill instructions below into {n} distinct compact instruction "
    "blocks. Each block must be between 120 and {max_words} words and preserve "
    "every rule: identity parsing, cross-turn memory, empathetic probing, 4-way "
    "turn action choice, outbound/callback behavior, PCI-safe payments, and "
    "objection handling. Do not invent tools or policies. Do not repeat a rule. "
    "Output ONLY the candidates, each separated by a line containing exactly "
    "---. No preamble, no commentary, no numbering, no JSON."
)


def _keywords(skill_id: str, vertical: str) -> set[str]:
    pack = resolve_skill(skill_id, vertical)
    if pack is None:
        return set()
    words = re.findall(r"[a-z]{4,}", pack.prompt_fragment.lower())
    stop = {"when", "with", "that", "this", "from", "into", "your", "have", "than",
            "then", "they", "them", "will", "must", "before", "after", "each", "only"}
    return {w for w in words if w not in stop}


def parse_candidates(raw: str) -> list[str]:
    """Split delimiter-separated rewrites, dropping preambles and fragments."""

    parts = re.split(r"\n\s*-{3,}\s*\n", raw or "")
    out: list[str] = []
    for part in parts:
        text = part.strip().strip('"').strip()
        if not text:
            continue
        # Drop a leading "Here are the candidates" preamble.
        lines = text.splitlines()
        while lines and (lines[0].lower().startswith(("here", "sure", "candidate"))
                         or not lines[0].strip()):
            lines.pop(0)
        text = "\n".join(lines).strip()
        if len(text.split()) >= 40:
            out.append(text)
    return out


def score_candidate(candidate: str, *, baseline: str, skill_ids: list[str],
                    vertical: str) -> dict[str, Any]:
    words = len(candidate.split())
    tokens = estimate_tokens(candidate)
    base_tokens = max(1, estimate_tokens(baseline))
    lowered = candidate.lower()

    per_skill = {}
    for skill_id in skill_ids:
        keys = _keywords(skill_id, vertical)
        hits = sum(1 for k in keys if k in lowered)
        per_skill[skill_id] = round(hits / len(keys), 3) if keys else 1.0
    coverage = round(sum(per_skill.values()) / len(per_skill), 3) if per_skill else 1.0

    budget_ok = 1.0 if words <= MAX_WORDS else 0.0
    compression = round(max(0.0, 1 - tokens / base_tokens), 3)
    duplicate_directives = 1 if len(re.findall(r"\bwords? per turn\b", lowered)) > 1 else 0

    score = (
        0.70 * coverage
        + 0.10 * budget_ok
        + 0.10 * compression
        + 0.10 * (1 - duplicate_directives)
    )
    # A short or low-coverage rewrite is useless no matter how compressed it is.
    if words < 60 or coverage < 0.5:
        score *= 0.2
    return {
        "score": round(score, 4),
        "coverage": coverage,
        "perSkillCoverage": per_skill,
        "words": words,
        "tokens": tokens,
        "compressionVsBaseline": compression,
        "budgetOk": budget_ok,
        "duplicateDirectives": duplicate_directives,
    }


def compile_report(vertical: str, skill_ids: list[str] | None = None) -> dict[str, Any]:
    skill_ids = skill_ids or list(UNIVERSAL_SKILLS)
    overlay = overlay_for(vertical)
    baseline = compile_skills_resolved(skill_ids, "STATE_ACCOUNT_TRIAGE", vertical)
    return {
        "vertical": vertical,
        "overlay": overlay.id,
        "skills": skill_ids,
        "appliedSkills": baseline.applied,
        "baselinePrompt": baseline.prompt,
        "baselineTokens": baseline.token_estimate,
        "baselineConflicts": baseline.conflicts,
        "baselineResolved": baseline.resolved,
    }


# --------------------------------------------------------------------------- #
# GPU: generate + score candidates
# --------------------------------------------------------------------------- #

@app.function(
    gpu="L40S",
    image=vllm_image,
    volumes={VOL_MOUNT: lab_volume},
    timeout=1800,
    scaledown_window=20,
    max_containers=1,
)
def compile_gpu(vertical: str = "auto_lending", model_id: str = "Qwen/Qwen3-8B",
                n_candidates: int = N_CANDIDATES) -> dict:
    from vllm import LLM, SamplingParams

    from voice_harness.skills import UNIVERSAL_SKILLS

    t0 = time.time()
    report = compile_report(vertical)
    baseline = report["baselinePrompt"]
    skill_ids = list(report.get("appliedSkills") or UNIVERSAL_SKILLS)

    llm = LLM(model=model_id, dtype="bfloat16", max_model_len=4096,
              gpu_memory_utilization=0.90)
    prompt = (
        f"{REWRITE_PROMPT.format(max_words=MAX_WORDS, n=n_candidates)}\n\n"
        f"SKILL INSTRUCTIONS:\n{baseline}\n\nCANDIDATES:"
    )
    params = SamplingParams(temperature=0.7, max_tokens=2400)
    raw = llm.generate([prompt], params, use_tqdm=False)[0].outputs[0].text
    candidates = parse_candidates(raw)

    # The baseline is always a candidate, so the compiler never returns worse
    # than the deterministic bundle and an empty model response is not fatal.
    candidates = [baseline] + candidates
    scored = []
    for candidate in candidates[: n_candidates + 1]:
        score = score_candidate(candidate, baseline=baseline, skill_ids=skill_ids,
                                vertical=vertical)
        scored.append({"prompt": candidate, **score})
    scored.sort(key=lambda c: c["score"], reverse=True)

    # GEPA-style refinement: if no rewrite beats the baseline, expand the best
    # rewrite with the rules it dropped and score that too.
    baseline_score = next((c["score"] for c in scored if c["prompt"] == baseline), 0.0)
    best_other = next((c for c in scored if c["prompt"] != baseline), None)
    refinement_used = False
    if best_other is not None and best_other["score"] < baseline_score:
        lowered = best_other["prompt"].lower()
        missing: list[str] = []
        for skill_id in skill_ids:
            for keyword in _keywords(skill_id, vertical):
                if keyword not in lowered and keyword not in missing:
                    missing.append(keyword)
        if missing:
            refine_prompt = (
                f"Expand the candidate below to include these missing rules: "
                f"{', '.join(missing[:40])}. Keep every existing rule. Output between "
                f"120 and {MAX_WORDS} words. Output only the expanded candidate, no "
                f"commentary.\n\nCANDIDATE:\n{best_other['prompt']}\n\nEXPANDED:"
            )
            refine_raw = llm.generate([refine_prompt], params, use_tqdm=False)[0].outputs[0].text
            refined = [refine_raw.strip()] if len(refine_raw.split()) >= 40 else []
            refined += parse_candidates(refine_raw)
            for candidate in refined[:2]:
                score = score_candidate(candidate, baseline=baseline,
                                        skill_ids=skill_ids, vertical=vertical)
                scored.append({"prompt": candidate, "refined": True, **score})
                refinement_used = True
            scored.sort(key=lambda c: c["score"], reverse=True)

    result = {
        **report,
        "generatedCandidates": len(scored),
        "refinementUsed": refinement_used,
        "best": scored[0] if scored else None,
        "candidates": scored,
        "rawOutput": raw[:4000],
        "elapsedSec": round(time.time() - t0, 1),
    }
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    Path(f"/vol/runs/gepa_compiler_{vertical}_{stamp}.json").write_text(
        json.dumps(result, indent=2)
    )
    return result


@app.local_entrypoint()
def main(vertical: str = "auto_lending", model_id: str = "Qwen/Qwen3-8B",
         n_candidates: int = N_CANDIDATES):
    result = compile_gpu.remote(vertical=vertical, model_id=model_id,
                                n_candidates=n_candidates)
    best = result.get("best") or {}
    print(json.dumps({
        "vertical": result["vertical"],
        "baselineTokens": result["baselineTokens"],
        "generatedCandidates": result["generatedCandidates"],
        "bestScore": best.get("score"),
        "bestTokens": best.get("tokens"),
        "coverage": best.get("coverage"),
        "compressionVsBaseline": best.get("compressionVsBaseline"),
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--vertical", default="auto_lending")
    args = parser.parse_args()
    if args.local:
        print(json.dumps(compile_report(args.vertical), indent=2))
    else:
        print("Use: modal run -m evals.gepa_compiler::main --vertical auto_lending")
