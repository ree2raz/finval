"""CPU-only remote smoke test.

Validates that Modal can package ``voice_harness`` + ``evals`` and run the full
Layer-1 suite remotely, without touching a GPU. Run before any GPU spend:

    modal run -m evals.remote_smoke::main
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

app = modal.App("fin-voice-smoke")

smoke_image = (
    modal.Image.debian_slim(python_version="3.12")
    .add_local_python_source("voice_harness", "evals")
)


@app.function(image=smoke_image, timeout=600, scaledown_window=10)
def smoke() -> dict:
    from evals.corpus import run_layer1_suite

    report = run_layer1_suite()
    return {
        "episodes": report["episodes"],
        "compliantPassRate": report["compliantSummary"]["passRate"],
        "falsificationDetectionRate": report["falsification"]["detectionRate"],
    }


@app.local_entrypoint()
def main():
    print(json.dumps(smoke.remote(), indent=2))
