import os

import modal

from modal_infra.secrets import load_modal_env

# Load Modal credentials from ~/.config/finval/modal.env if the environment does
# not already provide them. Never logs secret values.
load_modal_env()

lab_volume = modal.Volume.from_name("fin-lab-vol", create_if_missing=True)

VOL_MOUNT = "/vol"
HF_CACHE_DIR = "/vol/hf-cache"

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "vllm>=0.10.0",
        "torch>=2.5.0",
        "transformers>=4.51.0",
        "huggingface_hub[hf_transfer]>=0.29.0",
        "pydantic>=2.10.0",
        "fastapi[standard]>=0.115.0",
        "aiohttp>=3.11.0",
        "requests>=2.32.0",
    )
    .env({
        "HF_HOME": HF_CACHE_DIR,
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
    })
    .add_local_python_source("modal_infra", "evals", "voice_harness")
)

DEFAULT_TIMEOUT_SEC = 600
DEFAULT_SCALEDOWN_SEC = 60

# Optional HF secret (only attached if ATTACH_HF_SECRET=1; Qwen3.5 is Apache 2.0 public)
OPTIONAL_SECRETS = (
    [modal.Secret.from_name("huggingface-secret")]
    if os.environ.get("ATTACH_HF_SECRET") == "1"
    else []
)
