"""Evaluate a trained skill LoRA on focused subsets.

Overall val accuracy is dominated by easy reply turns. This reports:
- all records
- safety records (opt-out / transfer / dispute tools or states)
- payment records (payment / deferral / installment tools or states)

    modal run -m rl_grpo.eval_lora::main --name safety_v1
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

app = modal.App("fin-eval-lora")

eval_image = (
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


def _group(record: dict[str, Any], target: dict[str, Any]) -> str:
    tools = {t.get("name") for t in target.get("tool_calls", [])}
    state = record.get("state")
    if tools & SAFETY_TOOLS or state in SAFETY_STATES:
        return "safety"
    if tools & PAY_TOOLS or state in PAY_STATES:
        return "payment"
    return "other"


def _valid_call(call: dict[str, Any], schemas: dict[str, Any]) -> bool:
    name = call.get("name")
    schema = schemas.get(name)
    if not schema:
        return False
    params = schema["parameters"]
    args = call.get("args") or {}
    if not isinstance(args, dict):
        return False
    for required in params.get("required", []):
        if required not in args:
            return False
    properties = params.get("properties", {})
    for key, value in args.items():
        spec = properties.get(key)
        if spec is None:
            return False
        if "enum" in spec and value not in spec["enum"]:
            return False
        if spec.get("type") == "integer" and not isinstance(value, int):
            return False
        if spec.get("type") == "boolean" and not isinstance(value, bool):
            return False
    return True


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


@app.function(gpu="A100-80GB", image=eval_image, volumes={VOL_MOUNT: lab_volume},
              timeout=2400, scaledown_window=20)
def evaluate(name: str, val_path: str = "/vol/datasets/val.jsonl",
             model_id: str = "Qwen/Qwen3-4B", limit: int = 120) -> dict:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from rl_grpo.skill_lora_sft import build_prompt
    from voice_harness.tools import TOOL_SCHEMAS

    t0 = time.time()
    records = [json.loads(line) for line in Path(val_path).read_text().splitlines() if line]
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    model = PeftModel.from_pretrained(base, f"/vol/checkpoints/{name}")
    model.eval()

    stats = {g: {"total": 0, "action": 0, "tools": 0, "json": 0, "args": 0}
             for g in ("all", "safety", "payment", "other")}
    samples = []

    for record in records[:limit]:
        prompt, target_text = build_prompt(record)
        expected = json.loads(target_text)
        group = _group(record, expected)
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
                    stats[g]["tools"] += 1
                if all(_valid_call(t, TOOL_SCHEMAS)
                       for t in _calls(predicted)):
                    stats[g]["args"] += 1
        if len(samples) < 3 and group == "safety":
            samples.append({"target": target_text, "predicted": text[:300]})

    report = {
        "name": name,
        "valPath": val_path,
        "elapsedSec": round(time.time() - t0, 1),
        "groups": {
            g: {
                **v,
                "actionAcc": round(v["action"] / v["total"], 3) if v["total"] else None,
                "toolAcc": round(v["tools"] / v["total"], 3) if v["total"] else None,
                "jsonAcc": round(v["json"] / v["total"], 3) if v["total"] else None,
                "argsAcc": round(v["args"] / v["total"], 3) if v["total"] else None,
            }
            for g, v in stats.items()
        },
        "samples": samples,
    }
    stem = Path(val_path).stem
    Path(f"/vol/runs/eval_lora_{name}_{stem}.json").write_text(
        json.dumps(report, indent=2)
    )
    lab_volume.commit()
    return report


@app.local_entrypoint()
def main(name: str = "safety_v1", val_path: str = "/vol/datasets/val.jsonl"):
    print(json.dumps(evaluate.remote(name=name, val_path=val_path), indent=2))
