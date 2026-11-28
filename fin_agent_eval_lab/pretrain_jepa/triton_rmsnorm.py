import json
import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

app = modal.App("fin-triton-rmsnorm-bench")

triton_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch>=2.5.0", "triton>=3.1.0")
    .add_local_python_source("pretrain_jepa")
)

with triton_image.imports():
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def _fused_rmsnorm_residual_fwd(
        X_ptr,
        R_ptr,
        W_ptr,
        Y_ptr,
        stride_x,
        N,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N

        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(R_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        h = x + r
        var = tl.sum(h * h, axis=0) / N
        rstd = tl.rsqrt(var + eps)
        y = h * rstd * w
        tl.store(Y_ptr + row * stride_x + cols, y, mask=mask)

    @triton.jit
    def _fused_swiglu_fwd(
        G_ptr,
        U_ptr,
        O_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(U_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        silu_g = g * tl.sigmoid(g)
        tl.store(O_ptr + offs, silu_g * u, mask=mask)


def fused_rmsnorm_residual(x, residual, weight, eps: float = 1e-6):
    y = torch.empty_like(x)
    M, N = x.shape
    BLOCK_SIZE = triton.next_power_of_2(N)
    _fused_rmsnorm_residual_fwd[(M,)](
        x, residual, weight, y, x.stride(0), N, eps, BLOCK_SIZE=BLOCK_SIZE
    )
    return y


def fused_swiglu(gate, up):
    out = torch.empty_like(gate)
    n_elements = gate.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    _fused_swiglu_fwd[grid](gate, up, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out


def pytorch_eager_rmsnorm_residual(x, residual, weight, eps: float = 1e-6):
    h = (x + residual).to(torch.float32)
    var = h.pow(2).mean(dim=-1, keepdim=True)
    y = h * torch.rsqrt(var + eps) * weight.to(torch.float32)
    return y.to(x.dtype)


def pytorch_eager_swiglu(gate, up):
    return torch.nn.functional.silu(gate) * up


@app.function(
    gpu=["H100", "A100-80GB", "L40S"],
    image=triton_image,
    timeout=600,
    scaledown_window=60,
)
def benchmark_kernels() -> dict:
    gpu_name = torch.cuda.get_device_name(0)
    compiled_rms = torch.compile(pytorch_eager_rmsnorm_residual, mode="reduce-overhead")
    compiled_swiglu = torch.compile(pytorch_eager_swiglu, mode="reduce-overhead")
    shapes = [(4096, 4096), (8192, 4096), (16384, 5120)]
    rmsnorm_results = []
    swiglu_results = []

    for M, N in shapes:
        x = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
        r = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(N, device="cuda", dtype=torch.bfloat16)

        ref = pytorch_eager_rmsnorm_residual(x, r, w)
        tri = fused_rmsnorm_residual(x, r, w)
        max_diff = float((ref - tri).abs().max().item())

        for _ in range(10):
            _ = compiled_rms(x, r, w)
        torch.cuda.synchronize()

        eager_ms = triton.testing.do_bench(
            lambda: pytorch_eager_rmsnorm_residual(x, r, w), warmup=25, rep=100
        )
        compile_ms = triton.testing.do_bench(
            lambda: compiled_rms(x, r, w), warmup=25, rep=100
        )
        triton_ms = triton.testing.do_bench(
            lambda: fused_rmsnorm_residual(x, r, w), warmup=25, rep=100
        )

        bytes_moved = (3 * M * N + N) * 2
        rmsnorm_results.append({
            "kernel": "Fused Residual+RMSNorm",
            "shape": f"{M}x{N}",
            "eager_ms": round(eager_ms, 4),
            "compile_ms": round(compile_ms, 4),
            "triton_ms": round(triton_ms, 4),
            "speedup_vs_eager": round(eager_ms / triton_ms, 2),
            "speedup_vs_compile": round(compile_ms / triton_ms, 2),
            "triton_gbps": round(bytes_moved / (triton_ms * 1e-3) / 1e9, 1),
            "max_abs_diff": round(max_diff, 5),
        })

        # Fused SwiGLU benchmark at MLP intermediate width (2x N)
        g = torch.randn(M, N * 2, device="cuda", dtype=torch.bfloat16)
        u = torch.randn(M, N * 2, device="cuda", dtype=torch.bfloat16)
        ref_s = pytorch_eager_swiglu(g, u)
        tri_s = fused_swiglu(g, u)
        diff_s = float((ref_s - tri_s).abs().max().item())
        for _ in range(10):
            _ = compiled_swiglu(g, u)
        torch.cuda.synchronize()
        eager_s_ms = triton.testing.do_bench(lambda: pytorch_eager_swiglu(g, u), warmup=25, rep=100)
        comp_s_ms = triton.testing.do_bench(lambda: compiled_swiglu(g, u), warmup=25, rep=100)
        tri_s_ms = triton.testing.do_bench(lambda: fused_swiglu(g, u), warmup=25, rep=100)
        bytes_s = (3 * M * N * 2) * 2
        swiglu_results.append({
            "kernel": "Fused SwiGLU",
            "shape": f"{M}x{N * 2}",
            "eager_ms": round(eager_s_ms, 4),
            "compile_ms": round(comp_s_ms, 4),
            "triton_ms": round(tri_s_ms, 4),
            "speedup_vs_eager": round(eager_s_ms / tri_s_ms, 2),
            "speedup_vs_compile": round(comp_s_ms / tri_s_ms, 2),
            "triton_gbps": round(bytes_s / (tri_s_ms * 1e-3) / 1e9, 1),
            "max_abs_diff": round(diff_s, 5),
        })

    return {
        "gpu": gpu_name,
        "dtype": "bfloat16",
        "rmsnorm_benchmarks": rmsnorm_results,
        "swiglu_benchmarks": swiglu_results,
    }


@app.local_entrypoint()
def main():
    res = benchmark_kernels.remote()
    print(json.dumps(res, indent=2))
