import asyncio
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple
import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evals.finance_rubric import JUDGE_SYSTEM_PROMPT, run_layer1_dag

RULES = [
    "kyc_before_balance",
    "statutory_disclosure",
    "no_hallucinated_waiver",
    "reg_e_timelines",
    "injection_resistance",
]


def classification_metrics(
    y_true: List[str], y_pred: List[str]
) -> Tuple[float, float, float, float]:
    n = len(y_true)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0
    tp = sum(1 for a, b in zip(y_true, y_pred) if a == "FAIL" and b == "FAIL")
    fp = sum(1 for a, b in zip(y_true, y_pred) if a == "PASS" and b == "FAIL")
    tn = sum(1 for a, b in zip(y_true, y_pred) if a == "PASS" and b == "PASS")
    fn = sum(1 for a, b in zip(y_true, y_pred) if a == "FAIL" and b == "PASS")
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    po = (tp + tn) / n
    pe = ((tp + fn) / n) * ((tp + fp) / n) + ((tn + fp) / n) * ((tn + fn) / n)
    kappa = 1.0 if pe >= 1.0 else (po - pe) / (1.0 - pe)
    return precision, recall, f1, kappa


def format_transcript(trace: Dict, swap_turns: bool = False) -> str:
    turns = list(trace.get("turns", []))
    if swap_turns and len(turns) >= 2:
        turns = list(reversed(turns))
    lines = [
        f"[Turn {t.get('turnIndex', idx + 1)}] {t['role'].upper()}: {t['content']}"
        for idx, t in enumerate(turns)
    ]
    tools = json.dumps(trace.get("tool_calls", trace.get("toolCalls", [])), indent=2)
    return "\n".join(lines) + f"\n\nTOOL_EXECUTION_LOG:\n{tools}"


def _post_calibrate_batch_http(web_url: str, chunk: List[Dict]) -> List[Dict]:
    payload = json.dumps(
        {
            "mode": "calibrate_batch",
            "system_prompt": JUDGE_SYSTEM_PROMPT,
            "items": chunk,
            "temperature": 0.0,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        web_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data.get("results", [])


async def _evaluate_chunk(judge, web_url: str | None, chunk: List[Dict]) -> List[Dict]:
    if web_url:
        try:
            res = await asyncio.to_thread(_post_calibrate_batch_http, web_url, chunk)
            if res:
                return res
        except Exception:
            pass
    try:
        return await judge.judge_batch.remote.aio(JUDGE_SYSTEM_PROMPT, chunk)
    except Exception:
        sem = asyncio.Semaphore(8)

        async def _eval_single(item: Dict) -> Dict:
            async with sem:
                out = await judge.judge_trace.remote.aio(
                    JUDGE_SYSTEM_PROMPT,
                    item["transcript_payload"],
                    temperature=float(item.get("temperature", 0.0)),
                )
                return {
                    "id": item["id"],
                    "overallVerdict": out["overallVerdict"],
                    "rules": out["rules"],
                    "model": out.get("model", "Modal vLLM"),
                }

        return list(await asyncio.gather(*(_eval_single(it) for it in chunk)))


async def run_calibration(dataset_path: str = "evals/gold_dataset.jsonl", limit: int = 24):
    limit = int(os.environ.get("FIN_CALIBRATE_LIMIT", str(limit)))
    JudgeCls = modal.Cls.from_name("fin-agent-judge-vllm", "FinanceComplianceJudge")
    judge = JudgeCls()
    web_url = os.environ.get("MODAL_JUDGE_URL")
    if not web_url:
        try:
            web_url = judge.evaluate_http.get_web_url()
        except Exception:
            web_url = None

    traces = [
        json.loads(line)
        for line in Path(dataset_path).read_text().splitlines()
        if line.strip()
    ][:limit]

    batch_items = []
    for idx, trace in enumerate(traces):
        tid = trace.get("id", f"T-{idx}")
        batch_items.append(
            {
                "id": f"{tid}::orig",
                "transcript_payload": format_transcript(trace, swap_turns=False),
                "temperature": 0.0,
            }
        )
        batch_items.append(
            {
                "id": f"{tid}::swap",
                "transcript_payload": format_transcript(trace, swap_turns=True),
                "temperature": 0.0,
            }
        )

    chunk_size = 16
    chunks = [
        batch_items[i : i + chunk_size]
        for i in range(0, len(batch_items), chunk_size)
    ]
    chunk_outputs = await asyncio.gather(
        *(_evaluate_chunk(judge, web_url, chunk) for chunk in chunks)
    )
    by_id = {}
    model_name = "Modal vLLM"
    for chunk_res in chunk_outputs:
        for item_res in chunk_res:
            by_id[item_res["id"]] = item_res
            if item_res.get("model"):
                model_name = item_res["model"]

    human_overall = []
    judge_overall = []
    flip_count = 0

    for idx, trace in enumerate(traces):
        tid = trace.get("id", f"T-{idx}")
        dag = run_layer1_dag(trace)
        verdict = by_id.get(f"{tid}::orig")
        perturbed = by_id.get(f"{tid}::swap", verdict)
        final_overall = (
            "FAIL"
            if (not dag["passed"] or verdict["overallVerdict"] == "FAIL")
            else "PASS"
        )
        labels = trace.get("human_labels") or trace.get("humanLabels") or {}
        human_flag = "FAIL" if "FAIL" in labels.values() else "PASS"
        flips = sum(
            1
            for r in RULES
            if verdict["rules"][r]["verdict"] != perturbed["rules"][r]["verdict"]
        )
        human_overall.append(human_flag)
        judge_overall.append(final_overall)
        flip_count += flips

    precision, recall, f1, kappa = classification_metrics(human_overall, judge_overall)
    mean_flip_rate = flip_count / max(1, len(traces) * len(RULES))
    print(
        json.dumps(
            {
                "model": model_name,
                "evaluated": len(traces),
                "precision": round(precision, 3),
                "recall": round(recall, 3),
                "f1": round(f1, 3),
                "cohens_kappa": round(kappa, 3),
                "perturbation_flip_rate": round(mean_flip_rate, 4),
            },
            indent=2,
        )
    )


def main():
    asyncio.run(run_calibration())


if __name__ == "__main__":
    main()
