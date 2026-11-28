# FinAgent Eval Lab — 4-Weekend Modal AI Repo

## Structure
- `modal_infra/common.py`: Shared persistent Modal Volume (`fin-lab-vol`), `vllm_image`, and cost-safe scaledown defaults.
- `modal_infra/judge_vllm.py`: Weekend 1 Layer 2 vLLM Compliance Judge (`FinanceComplianceJudge`) supporting `Qwen3.5`, `Qwen3`, `Ministral-8B`, and `OLMo-2-7B` with FastAPI endpoint and JSON repair.
- `evals/finance_rubric.py`: Zero-GPU-cost Layer 1 deterministic DAG checker + 5-rule rubric prompt.
- `evals/calibrate.py`: Concurrent Layer 3 calibration script measuring Precision, Recall, F1, Cohen's kappa, and turn-swap flip rate.
- `evals/gold_dataset.jsonl`: 24 labeled multi-turn consumer finance traces.
- `rl_grpo/grpo_judge.py`: Weekend 2 Online GRPO RLVR + LoRA merge (`Qwen/Qwen3-4B`) + Offline DPO preference alignment (`HuggingFaceTB/SmolLM3-3B`) on `H100`/`A100-80GB`.
- `voice_protocols/voice_pipecat.py`: Weekend 3 5-stage Voice + Guardrail pipeline (`openai/whisper-large-v3-turbo` STT + `protectai/deberta-v3-base-prompt-injection-v2` + `Qwen/Qwen2.5-3B-Instruct` vs `HuggingFaceTB/SmolLM3-3B` + `facebook/mms-tts-eng` VITS TTS + live A2A Judge).
- `pretrain_jepa/modded_nanogpt_modal.py`: Weekend 4 3-way `ModdedNanoGPT` ablation (`MHA+SwiGLU+AdamW` vs `GQA+QK-Norm+ReLU2+Muon` vs `DeepSeek-MLA(d96)+QK-Norm+ReLU2+Muon`) & multi-model `LLM-JEPA` (`Qwen/Qwen3.5-0.8B` & `HuggingFaceTB/SmolLM3-3B`).
- `pretrain_jepa/triton_rmsnorm.py`: Weekend 4 dual custom Triton kernels (`Fused Residual+RMSNorm` + `Fused SwiGLU`) benchmarked on `NVIDIA H100 80GB HBM3`.

## Quick Commands
```bash
modal volume create fin-lab-vol
modal volume put --force fin-lab-vol evals/gold_dataset.jsonl /datasets/gold_dataset.jsonl
modal run -m modal_infra.judge_vllm::dry_run
modal deploy -m modal_infra.judge_vllm
python evals/calibrate.py
modal run -m rl_grpo.grpo_judge::main
modal run -m voice_protocols.voice_pipecat::simulate_batch
modal run -m pretrain_jepa.modded_nanogpt_modal::main
modal run -m pretrain_jepa.triton_rmsnorm::main
```
