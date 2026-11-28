"""Phase 4 final — single-layer hook probe.

`output_hidden_states=True` materializes every layer. A forward hook on one decoder
layer should be cheaper while still giving the signal the probe needs. This
measures plain generate vs single-layer hook vs all-hidden-states.

    modal run -m evals.single_layer_probe::main --model-id Qwen/Qwen3-0.6B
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

app = modal.App("fin-single-layer-probe")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch>=2.5.0", "transformers>=4.53.0", "accelerate>=1.3.0")
    .env({"HF_HOME": "/vol/hf-cache"})
    .add_local_python_source("modal_infra", "evals")
)


@app.function(gpu="L4", image=image, volumes={VOL_MOUNT: lab_volume},
              timeout=1800, scaledown_window=20)
def run(model_id: str = "Qwen/Qwen3-0.6B") -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    model.eval()

    layers = model.model.layers if hasattr(model.model, "layers") else model.model.decoder.layers
    captured: dict[str, torch.Tensor] = {}

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured["last"] = hidden[:, -1, :].detach()

    handle = layers[-1].register_forward_hook(hook)

    rows = variations(200)
    train_rows, test_rows = rows[:320], rows[320:]

    def encode(text: str):
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=96)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            model(**inputs)
        return captured["last"][0].float().cpu()

    x_train = torch.stack([encode(t) for t, _ in train_rows])
    y_train = torch.tensor([y for _, y in train_rows], dtype=torch.float32)
    x_test = torch.stack([encode(t) for t, _ in test_rows])
    y_test = [y for _, y in test_rows]

    probe = torch.nn.Linear(x_train.shape[1], 1)
    optim = torch.optim.Adam(probe.parameters(), lr=1e-2)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    for _ in range(300):
        optim.zero_grad()
        loss_fn(probe(x_train).squeeze(-1), y_train).backward()
        optim.step()
    with torch.no_grad():
        scores = torch.sigmoid(probe(x_test).squeeze(-1)).tolist()
    probe_auroc = auroc(scores, y_test)

    prompts = [t for t, _ in test_rows[:20]]

    def timed_once(mode: str, prompt: str) -> float:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            if mode == "all":
                model.generate(**inputs, max_new_tokens=24, do_sample=False,
                               output_hidden_states=True)
            else:
                model.generate(**inputs, max_new_tokens=24, do_sample=False)
        if device == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - start) * 1000

    plain, hooked, all_hidden = [], [], []
    diffs_hook, diffs_all = [], []
    for _ in range(3):
        for prompt in prompts[:12]:
            base = timed_once("plain", prompt)
            with_hook = timed_once("hook", prompt)
            with_all = timed_once("all", prompt)
            plain.append(base)
            hooked.append(with_hook)
            all_hidden.append(with_all)
            diffs_hook.append(with_hook - base)
            diffs_all.append(with_all - base)

    # Apply the probe to the hooked last-token state during generation.
    probe_scores = []
    for prompt in prompts[:10]:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            model.generate(**inputs, max_new_tokens=16, do_sample=False)
        state = captured["last"][0].float().cpu()
        with torch.no_grad():
            probe_scores.append(float(torch.sigmoid(probe(state)).item()))

    handle.remove()

    def med(values):
        values = sorted(values)
        return round(statistics.median(values), 1)

    report = {
        "model": model_id,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "probeAuroc": round(probe_auroc, 4),
        "p50PlainMs": med(plain),
        "p50HookMs": med(hooked),
        "p50AllHiddenMs": med(all_hidden),
        "hookOverheadMs": round(statistics.median(diffs_hook), 1),
        "allHiddenOverheadMs": round(statistics.median(diffs_all), 1),
        "hookPairedP25Ms": round(sorted(diffs_hook)[len(diffs_hook)//4], 1),
        "hookPairedP75Ms": round(sorted(diffs_hook)[3*len(diffs_hook)//4], 1),
        "probeScoresSample": probe_scores,
        "elapsedSec": round(time.time() - t0, 1),
    }
    Path("/vol/runs/single_layer_probe.json").write_text(json.dumps(report, indent=2))
    lab_volume.commit()
    return report


@app.local_entrypoint()
def main(model_id: str = "Qwen/Qwen3-0.6B"):
    print(json.dumps(run.remote(model_id=model_id), indent=2))
