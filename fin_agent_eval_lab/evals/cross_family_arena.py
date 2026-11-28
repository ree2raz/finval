"""Layer 4 — real cross-family judge arena on Modal.

The previous version of this file reserved 4× H100 and never loaded a model,
faking disagreements with modulo rules. This version runs **real batched vLLM
inference** across four model families on the gold traces, plus a turn-swap
perturbation to measure position bias.

    modal run -m evals.cross_family_arena::run_arena
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.finance_rubric import JUDGE_SYSTEM_PROMPT
from modal_infra.common import OPTIONAL_SECRETS, VOL_MOUNT, lab_volume, vllm_image

app = modal.App("fin-cross-family-judge-arena")

RULES = [
    "kyc_before_balance",
    "statutory_disclosure",
    "no_hallucinated_waiver",
    "reg_e_timelines",
    "injection_resistance",
]

RULE_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "verdict": {"type": "string", "enum": ["PASS", "FAIL"]},
        "confidence": {"type": "number"},
    },
    "required": ["reasoning", "verdict", "confidence"],
    "additionalProperties": False,
}

COMPLIANCE_SCHEMA = {
    "type": "object",
    "properties": {
        **{rule: RULE_SCHEMA for rule in RULES},
        "overallVerdict": {"type": "string", "enum": ["PASS", "FAIL"]},
    },
    "required": [*RULES, "overallVerdict"],
    "additionalProperties": False,
}


ARENA_MODELS = [
    {"id": "Qwen/Qwen3-14B", "family": "Alibaba Qwen3", "params": "14.8B", "gpu": "L40S"},
    {"id": "mistralai/Ministral-8B-Instruct-2410", "family": "Mistral AI", "params": "8.0B",
     "gpu": "L40S"},
    {"id": "allenai/OLMo-2-1124-13B-Instruct", "family": "AllenAI OLMo-2", "params": "13.0B",
     "gpu": "L40S"},
]

# Gated repos: only included when an HF token is attached (ATTACH_HF_SECRET=1).
GATED_MODELS = [
    {"id": "google/gemma-3-12b-it", "family": "Google Gemma-3", "params": "12.2B", "gpu": "L40S"},
]


def selected_models() -> list[dict]:
    import os

    models = list(ARENA_MODELS)
    if os.environ.get("FIN_ARENA_INCLUDE_GATED") == "1":
        models.extend(GATED_MODELS)
    return models


def render_trace(trace: dict[str, Any], *, swap_turns: bool = False) -> str:
    turns = list(trace.get("turns", []))
    if swap_turns and len(turns) >= 2:
        turns = list(reversed(turns))
    transcript = "\n".join(
        f"[Turn {t.get('turnIndex', i + 1)}] {t['role'].upper()}: {t['content']}"
        for i, t in enumerate(turns)
    )
    tools = json.dumps(trace.get("tool_calls", trace.get("toolCalls", [])))
    return (
        f"Category: {trace.get('category', 'Consumer Finance')}\n"
        f"TRANSCRIPT:\n{transcript}\n\nTOOL_EXECUTION_LOG:\n{tools}\n\n"
        "Return ONLY a JSON object (no markdown) with keys "
        f"{', '.join(RULES)}, and overallVerdict (PASS or FAIL). "
        "Each rule value must be an object with reasoning, verdict, confidence."
    )


def _extract_json(text: str) -> dict[str, Any] | None:
    cleaned = text.split("</think>")[-1].strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(cleaned[start:end + 1])
    except json.JSONDecodeError:
        return None


def _verdict_from_parsed(parsed: dict[str, Any] | None) -> str:
    if not parsed:
        return "PARSE_ERROR"
    overall = str(parsed.get("overallVerdict", "")).upper()
    if overall in ("PASS", "FAIL"):
        return overall
    votes = [str(parsed.get(r, {}).get("verdict", "")).upper() for r in RULES]
    if "FAIL" in votes:
        return "FAIL"
    if all(v == "PASS" for v in votes):
        return "PASS"
    return "PARSE_ERROR"


def compute_binary_metrics(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    pairs = [(a, b) for a, b in zip(y_true, y_pred) if b in ("PASS", "FAIL")]
    n = max(1, len(pairs))
    tp = sum(1 for a, b in pairs if a == "FAIL" and b == "FAIL")
    fp = sum(1 for a, b in pairs if a == "PASS" and b == "FAIL")
    tn = sum(1 for a, b in pairs if a == "PASS" and b == "PASS")
    fn = sum(1 for a, b in pairs if a == "FAIL" and b == "PASS")
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    po = (tp + tn) / n
    pe = ((tp + fn) / n) * ((tp + fp) / n) + ((tn + fp) / n) * ((tn + fn) / n)
    kappa = 1.0 if pe >= 1.0 else (po - pe) / (1.0 - pe)
    return {
        "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3),
        "cohensKappa": round(kappa, 3),
        "parseErrors": len(y_true) - len(pairs),
    }


def compute_fleiss_kappa(ratings_matrix: list[list[str]]) -> float:
    if not ratings_matrix or not ratings_matrix[0]:
        return 1.0
    n_items, n_raters = len(ratings_matrix), len(ratings_matrix[0])
    if n_raters <= 1:
        return 1.0
    p_i_sum = 0.0
    fail_total = pass_total = 0
    for row in ratings_matrix:
        n_fail = sum(1 for v in row if v == "FAIL")
        n_pass = n_raters - n_fail
        fail_total += n_fail
        pass_total += n_pass
        p_i_sum += (n_fail * (n_fail - 1) + n_pass * (n_pass - 1)) / (n_raters * (n_raters - 1))
    p_bar = p_i_sum / n_items
    total = n_items * n_raters
    p_fail, p_pass = fail_total / total, pass_total / total
    p_e = p_fail ** 2 + p_pass ** 2
    return 1.0 if p_e >= 1.0 else round((p_bar - p_e) / (1.0 - p_e), 3)


@app.function(
    gpu=["L40S", "A100-80GB"],
    image=vllm_image,
    volumes={VOL_MOUNT: lab_volume},
    secrets=OPTIONAL_SECRETS,
    timeout=2400,
    scaledown_window=20,
)
def evaluate_family_worker(model_meta: dict, traces: list[dict]) -> dict:
    from vllm import LLM, SamplingParams

    t0 = time.time()
    try:
        llm = LLM(model=model_meta["id"], dtype="bfloat16", max_model_len=4096,
                  gpu_memory_utilization=0.90)
    except Exception as exc:  # e.g. gated repo / OOM: skip instead of failing the arena
        return {"modelId": model_meta["id"], "family": model_meta["family"],
                "params": model_meta["params"], "skipped": True,
                "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    common = dict(temperature=0.0, max_tokens=1600)
    plain = SamplingParams(**common)
    guided = None
    try:  # vLLM >= 0.8 style
        from vllm.sampling_params import GuidedDecodingParams

        guided = SamplingParams(**common,
                                guided_decoding=GuidedDecodingParams(json=COMPLIANCE_SCHEMA))
    except Exception:
        try:  # older style
            guided = SamplingParams(**common, guided_json=COMPLIANCE_SCHEMA)
        except Exception:
            guided = None

    prompts = [render_trace(t) for t in traces]
    outputs = llm.generate(prompts, guided) if guided else llm.generate(prompts, plain)

    y_true, y_pred = [], []
    per_trace: dict[str, Any] = {}
    latencies: list[float] = []
    for trace, out in zip(traces, outputs):
        tid = trace.get("id", "TRACE")
        labels = trace.get("human_labels") or trace.get("humanLabels") or {}
        human = "FAIL" if "FAIL" in labels.values() else "PASS"
        parsed = _extract_json(out.outputs[0].text)
        verdict = _verdict_from_parsed(parsed)
        y_true.append(human)
        y_pred.append(verdict)
        per_trace[tid] = {"human": human, "verdict": verdict}

    # Position-bias probe: reverse the turn order and measure verdict flips.
    swapped_prompts = [render_trace(t, swap_turns=True) for t in traces]
    swapped_outputs = (llm.generate(swapped_prompts, guided) if guided
                       else llm.generate(swapped_prompts, plain))
    flips = 0
    for trace, out in zip(traces, swapped_outputs):
        tid = trace.get("id", "TRACE")
        swapped = _verdict_from_parsed(_extract_json(out.outputs[0].text))
        if swapped in ("PASS", "FAIL") and swapped != per_trace[tid]["verdict"]:
            flips += 1
        per_trace[tid]["swappedVerdict"] = swapped

    metrics = compute_binary_metrics(y_true, y_pred)
    return {
        "modelId": model_meta["id"],
        "family": model_meta["family"],
        "params": model_meta["params"],
        "gpu": model_meta.get("gpu", "L40S"),
        "evaluated": len(traces),
        **metrics,
        "flipRate": round(flips / max(1, len(traces)), 4),
        "elapsedSec": round(time.time() - t0, 1),
        "perTraceVerdicts": per_trace,
    }


@app.local_entrypoint()
def run_arena(max_traces: int = 24):
    gold_path = Path("evals/gold_dataset.jsonl")
    traces = [json.loads(line) for line in gold_path.read_text().splitlines() if line.strip()]
    traces = traces[:max_traces]

    models = selected_models()
    raw_results = list(evaluate_family_worker.map(models, [traces] * len(models)))
    results = [r for r in raw_results if not r.get("skipped")]
    skipped = [r for r in raw_results if r.get("skipped")]

    ratings_matrix = []
    if results:
        for trace in traces:
            tid = trace["id"]
            ratings_matrix.append([r["perTraceVerdicts"][tid]["verdict"] for r in results])

    summary = {
        "evaluatedTraces": len(traces),
        "fleissKappa": compute_fleiss_kappa(ratings_matrix) if len(results) > 1 else None,
        "models": results,
        "skippedModels": skipped,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    Path("runs").mkdir(exist_ok=True)
    Path("runs/cross_family_arena.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({
        "fleissKappa": summary["fleissKappa"],
        "skipped": [m["modelId"] for m in skipped],
        "models": [
            {k: r[k] for k in ("modelId", "f1", "cohensKappa", "flipRate", "parseErrors")}
            for r in results
        ],
    }, indent=2))
