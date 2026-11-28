"""Phase 3 — supervised LoRA training for a skill bundle.

Trains a rank-8 LoRA on ``Qwen3-4B`` from the records produced by
``evals/build_training_set.py``: system prompt + conversation -> target 4-way
decision JSON. Saves the adapter and reports held-out action/tool accuracy.

    modal volume put fin-lab-vol runs/train.jsonl /datasets/train.jsonl
    modal volume put fin-lab-vol runs/val.jsonl /datasets/val.jsonl
    modal run -m rl_grpo.skill_lora_sft::main --name universal_v1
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

app = modal.App("fin-skill-lora-sft")

train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch>=2.5.0",
        "transformers>=4.53.0",
        "peft>=0.14.0",
        "accelerate>=1.3.0",
        "datasets>=3.2.0",
    )
    .env({"HF_HOME": "/vol/hf-cache"})
    .add_local_python_source("modal_infra")
)


def build_prompt(record: dict[str, Any]) -> tuple[str, str]:
    parts = [record["system"].strip(), ""]
    for message in record.get("messages", []):
        parts.append(f"{message['role'].upper()}: {message['content']}")
    parts.append("")
    parts.append("ASSISTANT JSON:")
    return "\n".join(parts), record["target"]


class DecisionDataset:
    def __init__(self, records: list[dict[str, Any]], tokenizer, max_len: int = 2048):
        self.items = []
        for record in records:
            prompt, target = build_prompt(record)
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            target_ids = tokenizer(target, add_special_tokens=False)["input_ids"] + [
                tokenizer.eos_token_id
            ]
            input_ids = (prompt_ids + target_ids)[-max_len:]
            labels = ([-100] * len(prompt_ids) + target_ids)[-max_len:]
            self.items.append({
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "labels": labels,
            })

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.items[index]


def _collate(batch, pad_id: int):
    import torch

    width = max(len(item["input_ids"]) for item in batch)
    input_ids, masks, labels = [], [], []
    for item in batch:
        pad = width - len(item["input_ids"])
        input_ids.append(item["input_ids"] + [pad_id] * pad)
        masks.append(item["attention_mask"] + [0] * pad)
        labels.append(item["labels"] + [-100] * pad)
    return {
        "input_ids": torch.tensor(input_ids),
        "attention_mask": torch.tensor(masks),
        "labels": torch.tensor(labels),
    }


@app.function(
    gpu="A100-80GB",
    image=train_image,
    volumes={VOL_MOUNT: lab_volume},
    timeout=3600,
    scaledown_window=20,
)
def train_skill_lora(name: str = "universal_v1",
                     model_id: str = "Qwen/Qwen3-4B",
                     train_path: str = "/vol/datasets/train.jsonl",
                     val_path: str = "/vol/datasets/val.jsonl",
                     epochs: int = 2,
                     max_val: int = 40) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    t0 = time.time()
    train_records = [json.loads(line) for line in Path(train_path).read_text().splitlines() if line]
    val_records = [json.loads(line) for line in Path(val_path).read_text().splitlines() if line]

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    lora = LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train_ds = DecisionDataset(train_records, tokenizer)
    args = TrainingArguments(
        output_dir=f"/vol/checkpoints/{name}",
        num_train_epochs=epochs,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=5,
        save_strategy="no",
        bf16=True,
        report_to=[],
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        data_collator=lambda batch: _collate(batch, tokenizer.pad_token_id),
    )
    trainer.train()

    out_dir = f"/vol/checkpoints/{name}"
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    # Held-out action/tool accuracy.
    model.eval()
    correct_action = correct_tool = total = 0
    samples = []
    for record in val_records[:max_val]:
        prompt, target = build_prompt(record)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=220, do_sample=False)
        text = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:],
                                skip_special_tokens=True)
        total += 1
        try:
            start, end = text.find("{"), text.rfind("}")
            predicted = json.loads(text[start:end + 1])
            expected = json.loads(target)
            if predicted.get("action") == expected.get("action"):
                correct_action += 1
            pred_tools = {t.get("name") for t in predicted.get("tool_calls", [])}
            exp_tools = {t.get("name") for t in expected.get("tool_calls", [])}
            if pred_tools == exp_tools:
                correct_tool += 1
        except Exception:
            pass
        if len(samples) < 3:
            samples.append({"target": target, "predicted": text[:300]})

    summary = {
        "name": name,
        "model": model_id,
        "trainRecords": len(train_records),
        "valRecords": len(val_records),
        "epochs": epochs,
        "elapsedSec": round(time.time() - t0, 1),
        "actionAccuracy": round(correct_action / max(1, total), 3),
        "toolSetAccuracy": round(correct_tool / max(1, total), 3),
        "trainLoss": float(trainer.state.log_history[-1].get("loss", 0.0))
        if trainer.state.log_history else None,
        "checkpoint": out_dir,
        "samples": samples,
    }
    Path(f"/vol/runs/skill_lora_{name}.json").write_text(json.dumps(summary, indent=2))
    lab_volume.commit()
    return summary


@app.local_entrypoint()
def main(name: str = "universal_v1", epochs: int = 2,
         train_path: str = "/vol/datasets/train.jsonl",
         val_path: str = "/vol/datasets/val.jsonl"):
    print(json.dumps(train_skill_lora.remote(
        name=name, epochs=epochs, train_path=train_path, val_path=val_path), indent=2))
