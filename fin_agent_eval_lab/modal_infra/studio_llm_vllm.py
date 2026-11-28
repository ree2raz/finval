import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modal_infra.common import (
    HF_CACHE_DIR,
    OPTIONAL_SECRETS,
    VOL_MOUNT,
    lab_volume,
    vllm_image,
)

app = modal.App("studio-llm-vllm")

MODEL_ID = os.environ.get("STUDIO_LLM_MODEL_ID", "zai-org/GLM-4-9B-0414")
GPU_SPEC = os.environ.get("STUDIO_LLM_GPU", "L40S,A100-80GB,H100")
_GPU_LIST = [g.strip() for g in GPU_SPEC.split(",") if g.strip()]
GPU_ARG = _GPU_LIST[0] if len(_GPU_LIST) == 1 else _GPU_LIST


def _extract_json_object(raw: str) -> dict:
    text = (raw or "").strip()
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    # Strip markdown fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    start_idx = text.find("{")
    end_idx = text.rfind("}")
    if start_idx != -1 and end_idx > start_idx:
        text = text[start_idx : end_idx + 1]
    return json.loads(text)


@app.cls(
    gpu=GPU_ARG,
    image=vllm_image,
    volumes={VOL_MOUNT: lab_volume},
    secrets=OPTIONAL_SECRETS,
    env={"STUDIO_LLM_MODEL_ID": MODEL_ID, "STUDIO_LLM_GPU": GPU_SPEC},
    timeout=600,
    scaledown_window=180,
    max_containers=2,
)
@modal.concurrent(max_inputs=8)
class StudioGhostwriterLLM:
    @modal.enter()
    def boot_vllm(self):
        import requests

        self.model_id = os.environ.get("STUDIO_LLM_MODEL_ID", MODEL_ID)
        try:
            self.active_gpu = (
                subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                    text=True,
                )
                .strip()
                .splitlines()[0]
            )
        except Exception:
            self.active_gpu = GPU_SPEC

        dtype = "float16" if "T4" in self.active_gpu.upper() else "bfloat16"
        cmd = [
            "vllm",
            "serve",
            self.model_id,
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
            "--download-dir",
            HF_CACHE_DIR,
            "--dtype",
            dtype,
            "--max-model-len",
            "8192",
            "--gpu-memory-utilization",
            "0.88",
            "--enforce-eager",
            "--trust-remote-code",
        ]
        if "qwen3.5" in self.model_id.lower():
            cmd.append("--language-model-only")

        self.log_file = open("/tmp/studio_vllm.log", "w")
        self.proc = subprocess.Popen(
            cmd, stdout=self.log_file, stderr=subprocess.STDOUT
        )
        deadline = time.time() + 300
        while time.time() < deadline:
            try:
                r = requests.get("http://localhost:8000/health", timeout=2)
                if r.status_code == 200:
                    lab_volume.commit()
                    print(
                        f"[studio-vllm-ready] {self.model_id} serving on {self.active_gpu}"
                    )
                    return
            except Exception:
                pass
            if self.proc.poll() is not None:
                log_tail = Path("/tmp/studio_vllm.log").read_text()[-2500:]
                raise RuntimeError(
                    f"Studio vLLM exited early with code {self.proc.returncode}:\n{log_tail}"
                )
            time.sleep(2.0)

        log_tail = Path("/tmp/studio_vllm.log").read_text()[-2500:]
        raise TimeoutError(f"Studio vLLM failed to reach /health in 300s:\n{log_tail}")

    @modal.fastapi_endpoint(method="POST")
    async def generate_json(self, body: dict) -> dict:
        import aiohttp

        if body.get("mode") == "ping":
            return {
                "ok": True,
                "model": self.model_id,
                "gpu": getattr(self, "active_gpu", GPU_SPEC),
            }

        system_prompt = str(
            body.get("system_prompt")
            or "You are an expert voice-agent architect. Respond strictly with valid JSON."
        )
        user_prompt = str(body.get("user_prompt") or "")
        json_schema = body.get("json_schema")
        schema_name = str(body.get("schema_name") or "studio_response")
        temperature = float(body.get("temperature", 0.25))
        max_tokens = int(body.get("max_tokens", 2400))

        t0 = time.perf_counter()
        last_err = None
        last_raw = ""

        async with aiohttp.ClientSession() as session:
            for attempt in range(2):
                payload: dict = {
                    "model": self.model_id,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": temperature if attempt == 0 else min(0.4, temperature + 0.15),
                    "max_tokens": max_tokens,
                }
                if json_schema and attempt == 0:
                    payload["response_format"] = {
                        "type": "json_schema",
                        "json_schema": {
                            "name": schema_name,
                            "schema": json_schema,
                        },
                    }
                elif attempt == 1:
                    payload["response_format"] = {"type": "json_object"}

                if any(tag in self.model_id.lower() for tag in ("qwen3", "smollm3")):
                    payload["chat_template_kwargs"] = {"enable_thinking": False}

                async with session.post(
                    "http://localhost:8000/v1/chat/completions", json=payload
                ) as resp:
                    if resp.status >= 400:
                        err_txt = await resp.text()
                        last_err = f"vLLM HTTP {resp.status}: {err_txt[:500]}"
                        continue
                    data = await resp.json()

                last_raw = (
                    data.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                    .strip()
                )
                try:
                    parsed = _extract_json_object(last_raw)
                    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                    return {
                        "parsed": parsed,
                        "model": f"{self.model_id} (Modal {getattr(self, 'active_gpu', GPU_SPEC)})",
                        "modelId": self.model_id,
                        "gpu": getattr(self, "active_gpu", GPU_SPEC),
                        "latencyMs": latency_ms,
                        "source": "modal_deployed_vllm",
                    }
                except Exception as exc:
                    last_err = f"JSON parse error: {exc}; raw={last_raw[:400]}"

        raise RuntimeError(
            f"StudioGhostwriterLLM failed after 2 attempts: {last_err or last_raw[:400]}"
        )
