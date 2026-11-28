"""Phase 3 — vLLM multi-LoRA serving benchmark.

Loads three adapters (universal_v3, safety_v1, payment_v1) into one vLLM engine
and measures per-request latency for a fixed adapter vs alternating adapters.
This is the production form of "installable skills": one base model, many skills,
selected per request/state.

    modal run -m evals.vllm_multi_lora::main
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modal_infra.common import OPTIONAL_SECRETS, VOL_MOUNT, lab_volume, vllm_image

app = modal.App("fin-vllm-multi-lora")

ADAPTERS = [
    ("universal", "/vol/checkpoints/universal_v3"),
    ("safety", "/vol/checkpoints/safety_v1"),
    ("payment", "/vol/checkpoints/payment_v1"),
]

PROMPTS = [
    "SYSTEM: You are a debt collection voice agent. USER: Don't call me again.\n"
    "ASSISTANT JSON:",
    "SYSTEM: You are an auto-loan voice agent. USER: I can't pay this month.\n"
    "ASSISTANT JSON:",
    "SYSTEM: You are a tax-debt voice agent. USER: Can I do an installment plan?\n"
    "ASSISTANT JSON:",
    "SYSTEM: You are a hospital billing voice agent. USER: I lost my job.\n"
    "ASSISTANT JSON:",
]


@app.function(gpu="L40S", image=vllm_image, volumes={VOL_MOUNT: lab_volume},
              secrets=OPTIONAL_SECRETS, timeout=2400, scaledown_window=20,
              max_containers=1)
def run_bench(model_id: str = "Qwen/Qwen3-4B", repeats: int = 12) -> dict:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    t0 = time.time()
    llm = LLM(model=model_id, dtype="bfloat16", max_model_len=2048,
              gpu_memory_utilization=0.85, enable_lora=True,
              max_loras=3, max_lora_rank=8)
    sampling = SamplingParams(temperature=0.0, max_tokens=80)

    requests = {
        name: LoRARequest(name, index + 1, path)
        for index, (name, path) in enumerate(ADAPTERS)
    }

    def timed(prompt: str, name: str) -> float:
        start = time.perf_counter()
        llm.generate([prompt], sampling, lora_request=requests[name], use_tqdm=False)
        return (time.perf_counter() - start) * 1000

    # Warm-up.
    for name in requests:
        timed(PROMPTS[0], name)

    fixed = []
    for _ in range(repeats):
        for prompt in PROMPTS:
            fixed.append(timed(prompt, "universal"))

    alternating = []
    order = list(requests)
    for index in range(repeats * len(PROMPTS)):
        name = order[index % len(order)]
        alternating.append(timed(PROMPTS[index % len(PROMPTS)], name))

    samples = {}
    for name in requests:
        out = llm.generate([PROMPTS[0]], sampling, lora_request=requests[name],
                           use_tqdm=False)[0].outputs[0].text.strip()
        samples[name] = out[:220]

    def stats(values):
        values = sorted(values)
        return {
            "n": len(values),
            "p50Ms": round(statistics.median(values), 1),
            "p95Ms": round(values[int(len(values) * 0.95) - 1], 1),
            "meanMs": round(sum(values) / len(values), 1),
        }

    report = {
        "model": model_id,
        "adapters": [name for name, _ in ADAPTERS],
        "fixedAdapter": stats(fixed),
        "alternatingAdapters": stats(alternating),
        "switchOverheadMs": round(
            statistics.median(alternating) - statistics.median(fixed), 1
        ),
        "samples": samples,
        "elapsedSec": round(time.time() - t0, 1),
    }
    Path("/vol/runs/vllm_multi_lora.json").write_text(json.dumps(report, indent=2))
    lab_volume.commit()
    return report


@app.local_entrypoint()
def main(model_id: str = "Qwen/Qwen3-4B", repeats: int = 12):
    report = run_bench.remote(model_id=model_id, repeats=repeats)
    print(json.dumps({
        "fixed": report["fixedAdapter"],
        "alternating": report["alternatingAdapters"],
        "switchOverheadMs": report["switchOverheadMs"],
        "samples": report["samples"],
    }, indent=2))
