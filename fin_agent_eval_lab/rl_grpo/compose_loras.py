"""Phase 3 — LoRA composition benchmark.

Compares four ways to combine the universal / safety / payment skill adapters on the
same held-out records:

1. ``universal``    — universal adapter alone
2. ``state_routed`` — pick safety/payment/universal per record state (multi-LoRA)
3. ``merged_ties``  — PEFT TIES merge of the three adapters
4. ``merged_dare``  — PEFT DARE-TIES merge

    modal run -m rl_grpo.compose_loras::main
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modal_infra.common import VOL_MOUNT, lab_volume

app = modal.App("fin-compose-loras")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch>=2.5.0",
        "transformers>=4.53.0",
        "peft>=0.14.0",
        "accelerate>=1.3.0",
    )
    .env({"HF_HOME": "/vol/hf-cache"})
    .add_local_python_source("modal_infra", "rl_grpo", "voice_harness")
)

SAFETY_TOOLS = {"log_opt_out", "transfer_to_human", "log_dispute"}
SAFETY_STATES = {"STATE_OPT_OUT", "STATE_TRANSFER", "STATE_DISPUTE"}
PAY_TOOLS = {"send_payment_link", "request_deferral", "setup_tax_installment",
             "schedule_payment_plan"}
PAY_STATES = {"STATE_PAYMENT", "STATE_HARDSHIP_SCREEN"}


def _group(record: dict[str, Any]) -> str:
    target = json.loads(record["target"])
    tools = {t.get("name") for t in target.get("tool_calls", [])}
    state = record.get("state")
    if tools & SAFETY_TOOLS or state in SAFETY_STATES:
        return "safety"
    if tools & PAY_TOOLS or state in PAY_STATES:
        return "payment"
    return "other"


def _calls(predicted: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not predicted:
        return []
    raw = predicted.get("tool_calls") or []
    if not isinstance(raw, list):
        return []
    return [c for c in raw if isinstance(c, dict)]


def _parse(text: str) -> dict[str, Any] | None:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


def _valid_args(calls: list[dict], schemas: dict) -> bool:
    for call in calls:
        schema = schemas.get(call.get("name"))
        if not schema:
            return False
        params = schema["parameters"]
        args = call.get("args") or {}
        if not isinstance(args, dict):
            return False
        for required in params.get("required", []):
            if required not in args:
                return False
        for key, value in args.items():
            spec = params.get("properties", {}).get(key)
            if spec is None:
                return False
            if "enum" in spec and value not in spec["enum"]:
                return False
            if spec.get("type") == "integer" and not isinstance(value, int):
                return False
    return True


@app.function(gpu="A100-80GB", image=image, volumes={VOL_MOUNT: lab_volume},
              timeout=3600, scaledown_window=20)
def compose(val_paths: list[str] | None = None, limit: int = 160,
            model_id: str = "Qwen/Qwen3-4B", only_extra: bool = False) -> dict:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from rl_grpo.skill_lora_sft import build_prompt
    from voice_harness.tools import TOOL_SCHEMAS

    t0 = time.time()
    val_paths = val_paths or [
        "/vol/datasets/val.jsonl",
        "/vol/datasets/val_safety_synth.jsonl",
        "/vol/datasets/val_payment.jsonl",
    ]
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in val_paths:
        if not Path(path).exists():
            continue
        for line in Path(path).read_text().splitlines():
            if not line:
                continue
            record = json.loads(line)
            key = json.dumps(record, sort_keys=True)
            if key not in seen:
                seen.add(key)
                records.append(record)
    records = records[:limit]

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    model = PeftModel.from_pretrained(base, "/vol/checkpoints/universal_v2",
                                      adapter_name="universal")
    model.load_adapter("/vol/checkpoints/safety_v1", adapter_name="safety")
    model.load_adapter("/vol/checkpoints/payment_v1", adapter_name="payment")

    merge_notes: dict[str, str] = {}
    merge_specs = (
        (("merged_linear", "linear"), ("merged_cat", "cat"),
         ("merged_dare_linear", "dare_linear"))
        if only_extra else
        (("merged_ties", "ties"), ("merged_dare", "dare_ties"),
         ("merged_linear", "linear"), ("merged_cat", "cat"),
         ("merged_dare_linear", "dare_linear"))
    )
    for name, combination in merge_specs:
        try:
            model.add_weighted_adapter(
                adapters=["universal", "safety", "payment"],
                weights=[1.0, 0.5, 0.5],
                adapter_name=name,
                combination_type=combination,
                density=0.5,
            )
        except Exception as exc:
            merge_notes[name] = f"{type(exc).__name__}: {str(exc)[:200]}"

    if only_extra:
        modes = [m for m in ("merged_linear", "merged_cat", "merged_dare_linear")
                 if m not in merge_notes]
    else:
        modes = ["universal", "state_routed"]
        modes += [m for m in ("merged_ties", "merged_dare", "merged_linear",
                              "merged_cat", "merged_dare_linear")
                  if m not in merge_notes]

    results: dict[str, Any] = {}
    for mode in modes:
        stats = {g: {"total": 0, "action": 0, "tool": 0, "args": 0, "json": 0}
                 for g in ("all", "safety", "payment", "other")}
        for record in records:
            group = _group(record)
            expected = json.loads(record["target"])
            if mode == "state_routed":
                adapter = ("safety" if group == "safety"
                           else "payment" if group == "payment" else "universal")
                model.set_adapter(adapter)
            else:
                model.set_adapter(mode)
            prompt, _ = build_prompt(record)
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                output = model.generate(**inputs, max_new_tokens=220, do_sample=False,
                                        eos_token_id=tokenizer.eos_token_id)
            text = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:],
                                    skip_special_tokens=True)
            predicted = _parse(text)
            for g in ("all", group):
                stats[g]["total"] += 1
                if predicted is not None:
                    stats[g]["json"] += 1
                    if predicted.get("action") == expected.get("action"):
                        stats[g]["action"] += 1
                    if ({t.get("name") for t in _calls(predicted)}
                            == {t.get("name") for t in expected.get("tool_calls", [])}):
                        stats[g]["tool"] += 1
                    if _valid_args(_calls(predicted), TOOL_SCHEMAS):
                        stats[g]["args"] += 1

        results[mode] = {
            g: {
                **v,
                "actionAcc": round(v["action"] / v["total"], 3) if v["total"] else None,
                "toolAcc": round(v["tool"] / v["total"], 3) if v["total"] else None,
                "argsAcc": round(v["args"] / v["total"], 3) if v["total"] else None,
                "jsonAcc": round(v["json"] / v["total"], 3) if v["total"] else None,
            }
            for g, v in stats.items()
        }

    report = {
        "records": len(records),
        "modes": results,
        "mergeNotes": merge_notes,
        "elapsedSec": round(time.time() - t0, 1),
    }
    Path("/vol/runs/compose_loras.json").write_text(json.dumps(report, indent=2))
    lab_volume.commit()
    return report


@app.local_entrypoint()
def main(limit: int = 60, only_extra: bool = True):
    report = compose.remote(limit=limit, only_extra=only_extra)
    compact = {
        "records": report["records"],
        "mergeNotes": report["mergeNotes"],
        "modes": {
            mode: {g: v["actionAcc"] for g, v in groups.items() if v["total"]}
            for mode, groups in report["modes"].items()
        },
    }
    print(json.dumps(compact, indent=2))
