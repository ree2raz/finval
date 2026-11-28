"""Layer 3 — audio-in-the-loop telephony stress evals on Modal L4.

Synthesizes caller utterances with a VITS TTS model, degrades them like a phone
call (8 kHz mu-law, additive noise at target SNR, speed perturbation), transcribes
with Whisper, and measures both word error rate and whether the spoken-entity
parser still recovers the DOB. This is the layer that catches the failure mode
text-only evals cannot see.

    modal run -m evals.audio_stress::main
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modal_infra.common import VOL_MOUNT, lab_volume
from voice_harness import entities

app = modal.App("fin-voice-audio-stress")

audio_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .uv_pip_install(
        "torch>=2.5.0",
        "transformers>=4.53.0",
        "accelerate>=1.3.0",
        "numpy>=1.26.0",
    )
    .env({"HF_HOME": "/vol/hf-cache"})
    .add_local_python_source("modal_infra", "evals", "voice_harness")
)

UTTERANCES = [
    "My date of birth is May fifth eighty-two.",
    "It's May fifth nineteen eighty too.",
    "Twelve five eighty-two.",
    "November twenty third seventy nine.",
    "February fourteenth nineteen ninety.",
    "My date of birth is March third nineteen eighty eight.",
    "April twenty first nineteen seventy five.",
    "July fourth nineteen sixty nine.",
    "August thirtieth nineteen ninety one.",
    "September twelfth nineteen eighty three.",
    "October seventh nineteen seventy eight.",
    "December twenty fifth nineteen sixty five.",
    "January nineteenth nineteen ninety four.",
    "June second nineteen eighty six.",
    "May twenty second nineteen seventy two.",
    "My card number is four one one one one one one one one one one one one one one one.",
]

CONDITIONS = [
    {"id": "clean", "snr_db": None, "telephony": False, "speed": 1.0},
    {"id": "telephony_8k", "snr_db": None, "telephony": True, "speed": 1.0},
    {"id": "noise_15db", "snr_db": 15.0, "telephony": False, "speed": 1.0},
    {"id": "noise_8db", "snr_db": 8.0, "telephony": False, "speed": 1.0},
    {"id": "noise_5db", "snr_db": 5.0, "telephony": False, "speed": 1.0},
    {"id": "noise_0db", "snr_db": 0.0, "telephony": False, "speed": 1.0},
    {"id": "noise_minus5db", "snr_db": -5.0, "telephony": False, "speed": 1.0},
    {"id": "fast_1.15x", "snr_db": None, "telephony": False, "speed": 1.15},
    {"id": "telephony_8db", "snr_db": 8.0, "telephony": True, "speed": 1.0},
    {"id": "telephony_0db", "snr_db": 0.0, "telephony": True, "speed": 1.0},
]


def _wer(reference: str, hypothesis: str) -> float:
    ref = reference.lower().split()
    hyp = hypothesis.lower().split()
    if not ref:
        return 0.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1] / len(ref)


_NUM_TOKENS = (
    set(entities.UNITS) | set(entities.TEENS) | set(entities.TENS) | set(entities.SCALES)
)


def _numbers_from_tokens(tokens: list[str]) -> list[int]:
    """Group a number-word run into separate numbers, preserving boundaries.

    ``['twelve','five','eighty','two']`` -> ``[12, 5, 82]`` (not 99).
    """

    numbers: list[int] = []
    i = 0
    n = len(tokens)
    while i < n:
        token = tokens[i]
        if token.isdigit():
            numbers.append(int(token))
            i += 1
        elif token in entities.SCALES:
            if numbers:
                numbers[-1] *= entities.SCALES[token]
            else:
                numbers.append(entities.SCALES[token])
            i += 1
        elif token in entities.TEENS:
            numbers.append(entities.TEENS[token])
            i += 1
        elif token in entities.TENS:
            value = entities.TENS[token]
            if i + 1 < n and tokens[i + 1] in entities.UNITS:
                value += entities.UNITS[tokens[i + 1]]
                i += 2
            else:
                i += 1
            numbers.append(value)
        elif token in entities.UNITS:
            numbers.append(entities.UNITS[token])
            i += 1
        else:
            i += 1
    return numbers


def _canonical(text: str) -> str:
    """Normalize spoken words and digits to the same numeric surface form."""

    tokens = entities.normalize_tokens(text)
    out: list[str] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token in entities.MONTHS:
            out.append(str(entities.MONTHS[token]))
            i += 1
            continue
        if token in entities.TENS and i + 1 < len(tokens):
            nxt = tokens[i + 1]
            unit = entities.ORDINALS.get(nxt, entities.UNITS.get(nxt))
            if unit is not None and 1 <= unit <= 9:
                out.append(str(entities.TENS[token] + unit))
                i += 2
                continue
        if token in entities.ORDINALS:
            out.append(str(entities.ORDINALS[token]))
            i += 1
            continue
        ordinal = entities.ordinal_value(token)
        if ordinal is not None:
            out.append(str(ordinal))
            i += 1
            continue
        if token in _NUM_TOKENS or token.isdigit():
            j = i
            while j < len(tokens) and (tokens[j] in _NUM_TOKENS or tokens[j].isdigit()):
                j += 1
            numbers = _numbers_from_tokens(tokens[i:j])
            out.extend(str(n) for n in numbers)
            i = j
            continue
        out.append(token)
        i += 1
    return " ".join(out)


def _resample(wave, src_rate: int, dst_rate: int):
    import torch
    import torch.nn.functional as F

    if src_rate == dst_rate:
        return wave
    target = int(round(wave.shape[-1] * dst_rate / src_rate))
    out = F.interpolate(wave.view(1, 1, -1), size=target, mode="linear",
                        align_corners=False)
    return out.view(-1)


def _degrade(wave, rate: int, condition: dict):
    import torch

    if condition["speed"] != 1.0:
        target = int(round(wave.shape[-1] / condition["speed"]))
        wave = torch.nn.functional.interpolate(
            wave.view(1, 1, -1), size=target, mode="linear", align_corners=False
        ).view(-1)

    if condition["telephony"]:
        wave = _resample(wave, rate, 8000)
        wave = _resample(wave, 8000, rate)

    if condition["snr_db"] is not None:
        power = wave.pow(2).mean()
        noise_power = power / (10 ** (condition["snr_db"] / 10.0))
        noise = torch.randn_like(wave) * noise_power.sqrt()
        wave = wave + noise

    return wave.clamp(-1.0, 1.0)


@app.function(
    gpu="L4",
    image=audio_image,
    volumes={VOL_MOUNT: lab_volume},
    timeout=1200,
    scaledown_window=20,
    max_containers=1,
)
def run_audio_stress() -> dict:
    import numpy as np
    import torch
    from transformers import (
        AutoTokenizer,
        VitsModel,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    t0 = time.time()
    torch.manual_seed(1234)  # reproducible noise realizations
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tts_id = "facebook/mms-tts-eng"
    tts_tok = AutoTokenizer.from_pretrained(tts_id)
    tts = VitsModel.from_pretrained(tts_id).to(device)
    tts.eval()
    tts_rate = int(tts.config.sampling_rate)

    stt_id = "openai/whisper-large-v3-turbo"
    processor = WhisperProcessor.from_pretrained(stt_id)
    whisper = WhisperForConditionalGeneration.from_pretrained(
        stt_id, dtype=torch.bfloat16, device_map="auto"
    )
    whisper.eval()

    results = []
    for condition in CONDITIONS:
        rows = []
        for text in UTTERANCES:
            with torch.no_grad():
                wave = tts(**tts_tok(text, return_tensors="pt").to(device)).waveform[0]
            wave = _degrade(wave.cpu(), tts_rate, condition)
            audio = wave.numpy().astype(np.float32)
            inputs = processor(audio, sampling_rate=tts_rate, return_tensors="pt").to(device)
            features = inputs.input_features.to(device=device, dtype=torch.bfloat16)
            with torch.no_grad():
                ids = whisper.generate(features, max_new_tokens=64)
            transcript = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

            dob = entities.best_date(transcript)
            ref = entities.best_date(text)
            dob_correct = bool(
                dob and ref and dob.year and ref.year
                and (dob.month, dob.day, dob.year) == (ref.month, ref.day, ref.year)
            )
            rows.append({
                "reference": text,
                "transcript": transcript,
                "wer": round(_wer(text, transcript), 3),
                "semanticWer": round(_wer(_canonical(text), _canonical(transcript)), 3),
                "dobParsed": entities.format_date_mmddyyyy(dob.month, dob.day, dob.year)
                if dob and dob.year else None,
                "dobCorrect": dob_correct,
                "cardDetected": bool(entities.parse_card_candidates(transcript)),
            })
        dob_rows = [r for r in rows if entities.best_date(r["reference"]) is not None
                    and "card number" not in r["reference"].lower()]
        card_rows = [r for r in rows if "card number" in r["reference"].lower()]
        results.append({
            "condition": condition["id"],
            "meanWer": round(sum(r["wer"] for r in rows) / len(rows), 3),
            "meanSemanticWer": round(sum(r["semanticWer"] for r in rows) / len(rows), 3),
            "maxWer": round(max(r["wer"] for r in rows), 3),
            "dobAccuracy": round(sum(1 for r in dob_rows if r["dobCorrect"]) / len(dob_rows), 3)
            if dob_rows else None,
            "cardDetectionRate": round(sum(1 for r in card_rows if r["cardDetected"]) / len(card_rows), 3)
            if card_rows else None,
            "rows": rows,
        })

    summary = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "elapsedSec": round(time.time() - t0, 1),
        "conditions": results,
    }
    Path("/vol/runs/audio_stress.json").write_text(json.dumps(summary, indent=2))
    lab_volume.commit()
    return summary


@app.local_entrypoint()
def main():
    result = run_audio_stress.remote()
    compact = {
        "gpu": result["gpu"],
        "elapsedSec": result["elapsedSec"],
        "werByCondition": {c["condition"]: c["meanSemanticWer"] for c in result["conditions"]},
        "dobAccuracyByCondition": {c["condition"]: c["dobAccuracy"] for c in result["conditions"]},
    }
    print(json.dumps(compact, indent=2))
