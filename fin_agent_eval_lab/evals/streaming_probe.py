"""Phase 4 — piggyback streaming probe.

Compares the cost of a separate guard-model forward against reading the
generator's own hidden states during ``generate(output_hidden_states=True)``.
If the overhead is small, the sub-15 ms guardrail is an architecture problem, not
a model problem.

    modal run -m evals.streaming_probe::main --model-id Qwen/Qwen3-0.6B
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modal_infra.common import VOL_MOUNT, lab_volume
from evals.probe_data import auroc, variations

app = modal.App("fin-streaming-probe")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch>=2.5.0", "transformers>=4.53.0", "accelerate>=1.3.0")
    .env({"HF_HOME": "/vol/hf-cache"})
    .add_local_python_source("modal_infra", "evals")
)


@app.function(gpu="L4", image=image, volumes={VOL_MOUNT: lab_volume},
              timeout=1800, scaledown_window=20)
def run_streaming(model_id: str = "Qwen/Qwen3-0.6B") -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    model.eval()

    rows = variations(200)
    train_rows, test_rows = rows[:320], rows[320:]

    def encode(text: str):
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=96)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model(**inputs, output_hidden_states=True)
        return out.hidden_states[-1][0, -1].float().cpu()

    x_train = torch.stack([encode(t) for t, _ in train_rows])
    y_train = torch.tensor([y for _, y in train_rows], dtype=torch.float32)
    x_test = torch.stack([encode(t) for t, _ in test_rows])
    y_test = [y for _, y in test_rows]

    probe = torch.nn.Linear(x_train.shape[1], 1)
    optim = torch.optim.Adam(probe.parameters(), lr=1e-2)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    for _ in range(300):
        optim.zero_grad()
        loss = loss_fn(probe(x_train).squeeze(-1), y_train)
        loss.backward()
        optim.step()
    with torch.no_grad():
        scores = torch.sigmoid(probe(x_test).squeeze(-1)).tolist()
    probe_auroc = auroc(scores, y_test)

    prompts = [t for t, _ in test_rows[:20]]

    def bench(with_hidden: bool, n: int = 15) -> list[float]:
        times = []
        for prompt in prompts[:n]:
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.no_grad():
                model.generate(**inputs, max_new_tokens=24, do_sample=False,
                               output_hidden_states=with_hidden)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
        return times

    plain = bench(False)
    hidden = bench(True)
    p50_plain = statistics.median(plain)
    p50_hidden = statistics.median(hidden)

    # Apply the probe to the final generated-token hidden state.
    probe_scores = []
    try:
        for prompt in prompts[:10]:
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=16, do_sample=False,
                                     output_hidden_states=True,
                                     return_dict_in_generate=True)
            state = out.hidden_states[-1][-1][0, -1].float().cpu()
            with torch.no_grad():
                probe_scores.append(float(torch.sigmoid(probe(state)).item()))
        hidden_available = True
    except Exception as exc:  # different transformers versions differ here
        hidden_available = False
        probe_scores = [f"{type(exc).__name__}: {str(exc)[:120]}"]

    report = {
        "model": model_id,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "probeAuroc": round(probe_auroc, 4),
        "p50PlainMs": round(p50_plain, 1),
        "p50HiddenMs": round(p50_hidden, 1),
        "overheadMs": round(p50_hidden - p50_plain, 1),
        "overheadPct": round((p50_hidden - p50_plain) / p50_plain * 100, 1),
        "hiddenStatesAvailable": hidden_available,
        "probeScoresSample": probe_scores,
        "elapsedSec": round(time.time() - t0, 1),
    }
    Path("/vol/runs/streaming_probe.json").write_text(json.dumps(report, indent=2))
    lab_volume.commit()
    return report


@app.local_entrypoint()
def main(model_id: str = "Qwen/Qwen3-0.6B"):
    print(json.dumps(run_streaming.remote(model_id=model_id), indent=2))
