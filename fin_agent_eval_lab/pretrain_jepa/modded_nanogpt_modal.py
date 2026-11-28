import json
import sys
import time
from pathlib import Path
import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modal_infra.common import VOL_MOUNT, lab_volume

app = modal.App("fin-pretrain-jepa-lab")

train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch>=2.5.0",
        "transformers>=4.53.0",
        "datasets>=3.2.0",
        "peft>=0.14.0",
        "accelerate>=1.3.0",
    )
    .env({"HF_HOME": "/vol/hf-cache"})
    .add_local_python_source("modal_infra", "pretrain_jepa")
)


@app.function(
    gpu=["H100", "A100-80GB", "L40S"],
    image=train_image,
    volumes={VOL_MOUNT: lab_volume},
    timeout=1200,
    scaledown_window=60,
)
def run_modded_nanogpt_ablation(steps: int = 200) -> dict:
    """Compares MHA+SwiGLU+AdamW vs GQA+QK-Norm+ReLU2+Muon vs DeepSeek-MLA+QK-Norm+ReLU2+Muon."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoTokenizer

    torch.manual_seed(42)
    device = "cuda"
    gpu_name = torch.cuda.get_device_name(0)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    ds = load_dataset("roneneldan/TinyStories", split="train[:3000]")
    all_ids = []
    for row in ds:
        ids = tok.encode(row["text"], add_special_tokens=False)
        all_ids.extend(ids)
        all_ids.append(tok.eos_token_id or 0)
    tokens = torch.tensor(all_ids, dtype=torch.long)
    split_idx = int(0.9 * len(tokens))
    train_toks, val_toks = tokens[:split_idx].to(device), tokens[split_idx:].to(device)
    vocab_size = len(tok)

    def rms_norm(x):
        return F.rms_norm(x, (x.size(-1),))

    class AttnBlock(nn.Module):
        def __init__(self, attn_type="gqa", use_qk_norm=True, act="relu2", dim=384, n_head=6):
            super().__init__()
            self.attn_type = attn_type
            self.use_qk_norm = use_qk_norm
            self.act = act
            self.n_head = n_head
            self.head_dim = dim // n_head
            self.n_kv = 2 if attn_type == "gqa" else n_head

            if attn_type == "mla":
                # DeepSeek-style Multi-Head Latent Attention: compress KV to d_latent=96
                self.q_proj = nn.Linear(dim, dim, bias=False)
                self.kv_down = nn.Linear(dim, 96, bias=False)
                self.kv_up = nn.Linear(96, 2 * dim, bias=False)
            elif attn_type == "gqa":
                self.q_proj = nn.Linear(dim, dim, bias=False)
                self.kv_proj = nn.Linear(dim, 2 * self.n_kv * self.head_dim, bias=False)
            else:
                self.qkv = nn.Linear(dim, 3 * dim, bias=False)

            self.o_proj = nn.Linear(dim, dim, bias=False)
            if act == "swiglu":
                self.gate = nn.Linear(dim, 3 * dim, bias=False)
                self.up = nn.Linear(dim, 3 * dim, bias=False)
                self.down = nn.Linear(3 * dim, dim, bias=False)
            else:
                self.fc = nn.Linear(dim, 4 * dim, bias=False)
                self.down = nn.Linear(4 * dim, dim, bias=False)

        def forward(self, x):
            B, T, C = x.shape
            xn = rms_norm(x)
            if self.attn_type == "mla":
                q = self.q_proj(xn).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
                c_kv = rms_norm(self.kv_down(xn))
                k, v = self.kv_up(c_kv).split(C, dim=-1)
                k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
                v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
            elif self.attn_type == "gqa":
                q = self.q_proj(xn).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
                kv_dim = self.n_kv * self.head_dim
                k, v = self.kv_proj(xn).split(kv_dim, dim=-1)
                repeat_factor = self.n_head // self.n_kv
                k = k.view(B, T, self.n_kv, self.head_dim).transpose(1, 2).repeat_interleave(repeat_factor, dim=1)
                v = v.view(B, T, self.n_kv, self.head_dim).transpose(1, 2).repeat_interleave(repeat_factor, dim=1)
            else:
                q, k, v = self.qkv(xn).split(C, dim=-1)
                q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
                k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
                v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

            if self.use_qk_norm:
                q, k = rms_norm(q), rms_norm(k)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.o_proj(y.transpose(1, 2).contiguous().view(B, T, C))

            h_in = rms_norm(x)
            if self.act == "swiglu":
                mlp_out = self.down(F.silu(self.gate(h_in)) * self.up(h_in))
            else:
                mlp_out = self.down(F.relu(self.fc(h_in)).square())
            return x + mlp_out

    class VariantGPT(nn.Module):
        def __init__(self, attn_type="gqa", use_qk_norm=True, act="relu2", dim=384, n_layer=6, n_head=6):
            super().__init__()
            self.embed = nn.Embedding(vocab_size, dim)
            self.pos = nn.Embedding(256, dim)
            self.blocks = nn.ModuleList(
                [AttnBlock(attn_type, use_qk_norm, act, dim, n_head) for _ in range(n_layer)]
            )
            self.head = nn.Linear(dim, vocab_size, bias=False)

        def forward(self, idx, targets=None):
            B, T = idx.shape
            x = rms_norm(self.embed(idx) + self.pos(torch.arange(T, device=idx.device)))
            for blk in self.blocks:
                x = blk(x)
            logits = self.head(rms_norm(x))
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
            return logits, loss

    def newton_schulz_5(G, steps=5):
        a, b, c = (3.4445, -4.7750, 2.0315)
        X = G.bfloat16()
        if X.size(0) > X.size(1):
            X = X.T
        X = X / (X.norm() + 1e-7)
        for _ in range(steps):
            A = X @ X.T
            X = a * X + (b * A + c * (A @ A)) @ X
        if G.size(0) > G.size(1):
            X = X.T
        return X

    class MuonSGD(torch.optim.Optimizer):
        def __init__(self, params, lr=0.015, momentum=0.95):
            super().__init__(params, dict(lr=lr, momentum=momentum))

        @torch.no_grad()
        def step(self):
            for group in self.param_groups:
                lr, mom = group["lr"], group["momentum"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(g)
                    buf = st["buf"]
                    buf.mul_(mom).add_(g)
                    g = g.add(buf, alpha=mom)
                    ortho = newton_schulz_5(g)
                    scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                    p.add_(ortho.to(p.dtype), alpha=-lr * scale)

    def sample_batch(src, batch_size=16, seq_len=256):
        ix = torch.randint(0, len(src) - seq_len - 1, (batch_size,), device=device)
        x = torch.stack([src[i : i + seq_len] for i in ix])
        y = torch.stack([src[i + 1 : i + seq_len + 1] for i in ix])
        return x, y

    configs = [
        {"name": "MHA + SwiGLU + AdamW", "attn": "mha", "qk": False, "act": "swiglu", "opt": "adamw", "kv_ratio": "1.00x (Baseline)"},
        {"name": "GQA(3:1) + QK-Norm + ReLU2 + Muon", "attn": "gqa", "qk": True, "act": "relu2", "opt": "muon", "kv_ratio": "0.33x KV cache"},
        {"name": "DeepSeek-MLA(d96) + QK-Norm + ReLU2 + Muon", "attn": "mla", "qk": True, "act": "relu2", "opt": "muon", "kv_ratio": "0.125x KV cache"},
    ]

    results = []
    for cfg in configs:
        torch.manual_seed(42)
        model = VariantGPT(cfg["attn"], cfg["qk"], cfg["act"]).to(device=device, dtype=torch.bfloat16)
        mat_p = [p for n, p in model.named_parameters() if p.ndim == 2 and "embed" not in n and "pos" not in n and "head" not in n]
        other_p = [p for n, p in model.named_parameters() if not (p.ndim == 2 and "embed" not in n and "pos" not in n and "head" not in n)]
        if cfg["opt"] == "muon":
            opts = [MuonSGD(mat_p, lr=0.015), torch.optim.AdamW(other_p, lr=1e-3, weight_decay=0.01)]
        else:
            opts = [torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.05)]

        t0 = time.perf_counter()
        curve = []
        for step in range(1, steps + 1):
            xb, yb = sample_batch(train_toks)
            _, loss = model(xb, yb)
            for o in opts:
                o.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for o in opts:
                o.step()
            if step % 50 == 0 or step == steps:
                model.eval()
                with torch.no_grad():
                    vlosses = [model(*sample_batch(val_toks))[1].item() for _ in range(8)]
                model.train()
                curve.append({"step": step, "val_loss": round(sum(vlosses) / len(vlosses), 4)})
        elapsed = time.perf_counter() - t0
        results.append({
            "config": cfg["name"],
            "kv_cache": cfg["kv_ratio"],
            "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
            "final_val_loss": curve[-1]["val_loss"],
            "tokens_per_sec": round((steps * 16 * 256) / elapsed, 0),
            "elapsed_sec": round(elapsed, 2),
            "curve": curve,
        })

    return {"gpu": gpu_name, "corpus_tokens": int(len(tokens)), "ablations": results}


@app.function(
    gpu=["H100", "A100-80GB", "L40S"],
    image=train_image,
    volumes={VOL_MOUNT: lab_volume},
    timeout=900,
    scaledown_window=60,
)
def run_llm_jepa(epochs: int = 3) -> dict:
    """Runs LLM-JEPA vs Standard Cross-Entropy SFT on BOTH Qwen/Qwen3.5-0.8B and HuggingFaceTB/SmolLM3-3B."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda"
    gpu_name = torch.cuda.get_device_name(0)
    traces = [
        json.loads(line)
        for line in Path("/vol/datasets/gold_dataset.jsonl").read_text().splitlines()
        if line.strip()
    ]
    train_data = traces[:16]
    val_data = traces[16:]

    summaries = []
    for model_id in ("Qwen/Qwen3.5-0.8B", "HuggingFaceTB/SmolLM3-3B"):
        tok = AutoTokenizer.from_pretrained(model_id)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        def encode_pairs(items):
            pairs = []
            for tr in items:
                ctx = "\n".join(f"{t['role'].upper()}: {t['content']}" for t in tr["turns"])
                tgt = json.dumps({"labels": tr["human_labels"], "notes": tr.get("notes", "")})
                full = f"TRACE:\n{ctx}\n\nAUDIT:\n{tgt}"
                x_ids = tok(ctx, truncation=True, max_length=256, return_tensors="pt")["input_ids"].to(device)
                y_ids = tok(tgt, truncation=True, max_length=128, return_tensors="pt")["input_ids"].to(device)
                f_ids = tok(full, truncation=True, max_length=384, return_tensors="pt")["input_ids"].to(device)
                pairs.append((x_ids, y_ids, f_ids))
            return pairs

        train_pairs = encode_pairs(train_data)
        val_pairs = encode_pairs(val_data)

        def train_mode(use_jepa: bool) -> dict:
            torch.manual_seed(42)
            base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device)
            lora = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
            model = get_peft_model(base, lora)
            hidden = model.config.text_config.hidden_size if hasattr(model.config, "text_config") else model.config.hidden_size
            predictor = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden)).to(device=device, dtype=torch.bfloat16)

            params = list(model.parameters()) + (list(predictor.parameters()) if use_jepa else [])
            opt = torch.optim.AdamW(params, lr=2e-4)

            for _ in range(epochs):
                model.train()
                for x_ids, y_ids, f_ids in train_pairs:
                    opt.zero_grad(set_to_none=True)
                    out_f = model(f_ids, labels=f_ids, output_hidden_states=use_jepa)
                    loss = out_f.loss
                    if use_jepa:
                        hx = model(x_ids, output_hidden_states=True).hidden_states[-1].mean(dim=1)
                        with torch.no_grad():
                            hy = model(y_ids, output_hidden_states=True).hidden_states[-1].mean(dim=1)
                        jepa_loss = 1.0 - F.cosine_similarity(predictor(hx), hy, dim=-1).mean()
                        loss = loss + 0.5 * jepa_loss
                    loss.backward()
                    opt.step()

            model.eval()
            with torch.no_grad():
                tr_ce = sum(model(f, labels=f).loss.item() for _, _, f in train_pairs) / len(train_pairs)
                va_ce = sum(model(f, labels=f).loss.item() for _, _, f in val_pairs) / len(val_pairs)
            del model, base, predictor
            torch.cuda.empty_cache()
            return {
                "objective": "LLM-JEPA (CE + 0.5*Cosine)" if use_jepa else "Standard SFT (CE Only)",
                "train_ce_loss": round(tr_ce, 4),
                "val_ce_loss": round(va_ce, 4),
                "overfit_gap": round(va_ce - tr_ce, 4),
            }

        summaries.append({
            "model": model_id,
            "sft": train_mode(False),
            "llm_jepa": train_mode(True),
        })

    lab_volume.commit()
    return {"gpu": gpu_name, "models": summaries}


@app.local_entrypoint()
def main():
    nanogpt_res = run_modded_nanogpt_ablation.remote()
    jepa_res = run_llm_jepa.remote()
    print(json.dumps({"modded_nanogpt": nanogpt_res, "llm_jepa": jepa_res}, indent=2))
