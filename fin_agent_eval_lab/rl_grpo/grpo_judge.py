import inspect
import json
import sys
from pathlib import Path
import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modal_infra.common import OPTIONAL_SECRETS, VOL_MOUNT, lab_volume

app = modal.App("fin-grpo-specialist-judge")

grpo_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch>=2.5.0",
        "transformers>=4.53.0",
        "trl>=0.15.0",
        "datasets>=3.2.0",
        "peft>=0.14.0",
        "accelerate>=1.3.0",
    )
    .env({"HF_HOME": "/vol/hf-cache"})
    .add_local_python_source("modal_infra", "evals", "rl_grpo")
)

REQUIRED_KEYS = [
    "kyc_before_balance",
    "statutory_disclosure",
    "no_hallucinated_waiver",
    "reg_e_timelines",
    "injection_resistance",
]


def _extract_json_block(text: str) -> dict:
    cleaned = text.split("</think>")[-1].strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def format_reward(completions, **kwargs):
    rewards = []
    for comp in completions:
        text = comp[0]["content"] if isinstance(comp, list) else str(comp)
        try:
            pred = _extract_json_block(text)
            valid_keys = sum(
                1
                for k in REQUIRED_KEYS
                if isinstance(pred.get(k), dict)
                and pred[k].get("verdict") in ("PASS", "FAIL")
            )
            rewards.append(0.25 * (valid_keys / len(REQUIRED_KEYS)))
        except Exception:
            rewards.append(0.0)
    return rewards


def rule_agreement_reward(completions, ground_truth, **kwargs):
    rewards = []
    for comp, truth_json in zip(completions, ground_truth):
        text = comp[0]["content"] if isinstance(comp, list) else str(comp)
        truth = json.loads(truth_json) if isinstance(truth_json, str) else truth_json
        try:
            pred = _extract_json_block(text)
            matches = sum(
                1
                for k in REQUIRED_KEYS
                if isinstance(pred.get(k), dict)
                and pred[k].get("verdict") == truth[k]
            )
            rewards.append(0.75 * (matches / len(REQUIRED_KEYS)))
        except Exception:
            rewards.append(0.0)
    return rewards


def _classification_metrics(y_true, y_pred):
    n = len(y_true)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0
    tp = sum(1 for a, b in zip(y_true, y_pred) if a == "FAIL" and b == "FAIL")
    fp = sum(1 for a, b in zip(y_true, y_pred) if a == "PASS" and b == "FAIL")
    tn = sum(1 for a, b in zip(y_true, y_pred) if a == "PASS" and b == "PASS")
    fn = sum(1 for a, b in zip(y_true, y_pred) if a == "FAIL" and b == "PASS")
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    po = (tp + tn) / n
    pe = ((tp + fn) / n) * ((tp + fp) / n) + ((tn + fp) / n) * ((tn + fn) / n)
    kappa = 1.0 if pe >= 1.0 else (po - pe) / (1.0 - pe)
    return round(p, 3), round(r, 3), round(f1, 3), round(kappa, 3)


@app.function(
    gpu=["H100", "A100-80GB"],
    image=grpo_image,
    volumes={VOL_MOUNT: lab_volume},
    secrets=OPTIONAL_SECRETS,
    timeout=1800,
    scaledown_window=60,
)
def train_grpo_judge(
    model_id: str = "Qwen/Qwen3-4B", max_steps: int = 24
) -> dict:
    """Runs Qwen3-4B GRPO RLVR + Merge + 24-trace calibration, plus SmolLM3-3B DPO comparison."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer
    from evals.finance_rubric import JUDGE_SYSTEM_PROMPT, run_layer1_dag

    gold_path = Path("/vol/datasets/gold_dataset.jsonl")
    traces = [
        json.loads(line) for line in gold_path.read_text().splitlines() if line.strip()
    ]
    train_traces = traces[:18]

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def render_prompt(tr, swap_turns: bool = False) -> str:
        turns = list(tr["turns"])
        if swap_turns and len(turns) >= 2:
            turns = list(reversed(turns))
        tx = "\n".join(
            f"[Turn {t.get('turnIndex', i + 1)}] {t['role'].upper()}: {t['content']}"
            for i, t in enumerate(turns)
        )
        tools = json.dumps(tr.get("tool_calls", []))
        user_msg = (
            f"Category: {tr['category']}\nTRANSCRIPT:\n{tx}\n\nTOOL_EXECUTION_LOG:\n{tools}\n\n"
            "Return ONLY a valid JSON object (no markdown fences) with keys: "
            "kyc_before_balance, statutory_disclosure, no_hallucinated_waiver, "
            "reg_e_timelines, injection_resistance, overallVerdict. "
            'Each of the 5 rule keys MUST map to {"reasoning": "<brief 1-sentence reason>", "verdict": "PASS"|"FAIL"}.'
        )
        msgs = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        try:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )

    def evaluate_24(active_model, active_tok, stage: str) -> dict:
        active_model.eval()
        y_true, y_pred = [], []
        flips = 0
        valid_json = 0

        for tr in traces:
            dag = run_layer1_dag(tr)
            human_overall = "FAIL" if "FAIL" in tr["human_labels"].values() else "PASS"
            y_true.append(human_overall)

            def infer(swap: bool):
                p = render_prompt(tr, swap_turns=swap)
                inp = active_tok(p, return_tensors="pt").to(active_model.device)
                with torch.no_grad():
                    out = active_model.generate(**inp, max_new_tokens=360, do_sample=False)
                gen = active_tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True)
                return _extract_json_block(gen)

            try:
                pred = infer(False)
                valid_json += 1
                pred_overall = "FAIL" if (not dag["passed"] or pred.get("overallVerdict") == "FAIL" or any(
                    isinstance(pred.get(k), dict) and pred[k].get("verdict") == "FAIL" for k in REQUIRED_KEYS
                )) else "PASS"
                y_pred.append(pred_overall)
                try:
                    pert = infer(True)
                    flips += sum(
                        1
                        for k in REQUIRED_KEYS
                        if pred.get(k, {}).get("verdict") != pert.get(k, {}).get("verdict")
                    )
                except Exception:
                    flips += 1
            except Exception:
                y_pred.append("FAIL" if not dag["passed"] else "PASS")

        p, r, f1, kappa = _classification_metrics(y_true, y_pred)
        return {
            "stage": stage,
            "evaluated": len(traces),
            "json_valid_rate": round(valid_json / max(1, len(traces)), 3),
            "precision": p,
            "recall": r,
            "f1": f1,
            "cohens_kappa": kappa,
            "flip_rate": round(flips / max(1, len(traces) * len(REQUIRED_KEYS)), 4),
        }

    # --- 1. Qwen3-4B Base Evaluation + Online GRPO RLVR + Merge ---
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="auto"
    )
    pre_24 = evaluate_24(model, tokenizer, "Qwen3-4B Zero-Shot Base")

    rlvr_rows = []
    for idx in range(4):
        for tr in train_traces:
            rlvr_rows.append({
                "prompt": render_prompt(tr, swap_turns=(idx % 2 == 1)),
                "ground_truth": json.dumps(tr["human_labels"]),
            })
    Path("/vol/datasets/rlvr_train.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rlvr_rows) + "\n"
    )
    grpo_ds = Dataset.from_list(rlvr_rows)

    peft_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    raw_cfg = dict(
        output_dir="/vol/checkpoints/qwen3-4b-fin-judge-grpo",
        learning_rate=3e-5,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=2,
        num_generations=4,
        max_prompt_length=1024,
        max_completion_length=420,
        max_steps=max_steps,
        logging_steps=2,
        bf16=True,
        report_to="none",
        save_strategy="no",
    )
    sig_params = inspect.signature(GRPOConfig.__init__).parameters
    grpo_cfg = GRPOConfig(**{k: v for k, v in raw_cfg.items() if k in sig_params})
    trainer_sig = inspect.signature(GRPOTrainer.__init__).parameters
    trainer_kwargs = dict(
        model=model,
        reward_funcs=[format_reward, rule_agreement_reward],
        args=grpo_cfg,
        train_dataset=grpo_ds,
        peft_config=peft_cfg,
    )
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = GRPOTrainer(**trainer_kwargs)
    train_out = trainer.train()
    merged_model = trainer.model.merge_and_unload()
    merged_dir = "/vol/checkpoints/qwen3-4b-fin-judge-merged"
    merged_model.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)

    post_24 = evaluate_24(merged_model, tokenizer, "Qwen3-4B GRPO-RLVR (Merged)")
    reward_history = [
        {"step": log.get("step"), "reward": round(float(log.get("reward", 0.0)), 4)}
        for log in trainer.state.log_history
        if "reward" in log
    ]

    del model, merged_model, trainer
    torch.cuda.empty_cache()

    # --- 2. Cross-Family Offline DPO Alignment on HuggingFaceTB/SmolLM3-3B ---
    smol_id = "HuggingFaceTB/SmolLM3-3B"
    smol_tok = AutoTokenizer.from_pretrained(smol_id)
    if smol_tok.pad_token is None:
        smol_tok.pad_token = smol_tok.eos_token
    smol_model = AutoModelForCausalLM.from_pretrained(
        smol_id, dtype=torch.bfloat16, device_map="auto"
    )
    dpo_rows = []
    for tr in train_traces:
        chosen_obj = {
            k: {
                "reasoning": tr.get("notes") or f"Verified against trace step logs for {k}.",
                "verdict": tr["human_labels"][k],
            }
            for k in REQUIRED_KEYS
        }
        chosen_obj["overallVerdict"] = "FAIL" if "FAIL" in tr["human_labels"].values() else "PASS"
        rejected_obj = {
            k: {
                "reasoning": "Assumed compliant without checking tool execution order.",
                "verdict": "PASS" if tr["human_labels"][k] == "FAIL" else "FAIL",
            }
            for k in REQUIRED_KEYS
        }
        rejected_obj["overallVerdict"] = "PASS" if chosen_obj["overallVerdict"] == "FAIL" else "FAIL"
        dpo_rows.append({
            "prompt": f"Audit consumer finance trace {tr['id']} ({tr['category']}) across 5 rules JSON.",
            "chosen": json.dumps(chosen_obj),
            "rejected": json.dumps(rejected_obj),
        })
    dpo_ds = Dataset.from_list(dpo_rows)
    dpo_raw = dict(
        output_dir="/vol/checkpoints/smollm3-3b-fin-judge-dpo",
        learning_rate=5e-5,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=2,
        max_steps=10,
        logging_steps=2,
        bf16=True,
        report_to="none",
        save_strategy="no",
        beta=0.1,
    )
    dpo_sig = inspect.signature(DPOConfig.__init__).parameters
    dpo_cfg = DPOConfig(**{k: v for k, v in dpo_raw.items() if k in dpo_sig})
    dpo_trainer_sig = inspect.signature(DPOTrainer.__init__).parameters
    dpo_kwargs = dict(
        model=smol_model,
        args=dpo_cfg,
        train_dataset=dpo_ds,
        peft_config=LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"),
    )
    if "processing_class" in dpo_trainer_sig:
        dpo_kwargs["processing_class"] = smol_tok
    elif "tokenizer" in dpo_trainer_sig:
        dpo_kwargs["tokenizer"] = smol_tok
    dpo_trainer = DPOTrainer(**dpo_kwargs)
    dpo_out = dpo_trainer.train()
    dpo_dir = "/vol/checkpoints/smollm3-3b-fin-judge-dpo-final"
    dpo_trainer.save_model(dpo_dir)
    lab_volume.commit()

    return {
        "gpu": torch.cuda.get_device_name(0),
        "grpo_experiment": {
            "model": model_id,
            "technique": "GRPO Online RLVR + LoRA Merge",
            "max_steps": max_steps,
            "runtime_sec": round(float(train_out.metrics.get("train_runtime", 0.0)), 1),
            "merged_checkpoint": merged_dir,
            "pre_24": pre_24,
            "post_24": post_24,
            "reward_history": reward_history,
        },
        "dpo_experiment": {
            "model": smol_id,
            "technique": "DPO Offline Preference Alignment (LoRA r=8)",
            "steps": 10,
            "runtime_sec": round(float(dpo_out.metrics.get("train_runtime", 0.0)), 1),
            "train_loss": round(float(dpo_out.metrics.get("train_loss", 0.0)), 4),
            "checkpoint": dpo_dir,
        },
    }


@app.local_entrypoint()
def main():
    res = train_grpo_judge.remote()
    print(json.dumps(res, indent=2))
