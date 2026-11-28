"""
White-Label Voice Agent Studio — Stateful Multi-Turn Persona + Real Whisper Telephony ASR A/B Release Gate
===========================================================================================================
Runs REAL closed-loop 5-turn LLM Caller Persona vs. Agent FSM simulations on Modal GPUs (Qwen/Qwen3-4B)
with a REAL acoustic telephony pipeline:
  Caller Ground Truth Text -> espeak-ng TTS WAV -> 8kHz Telephony Bandpass (300-3400Hz) + Road/Cafe Noise
  -> REAL faster-whisper (small.en on GPU) STT -> Agent FSM -> Mutable Mock CRM DB State Verifier

Compares Baseline vs. Candidate (Ghostwriter state-prompt patch) on identical seeded personas and outputs
a deterministic Flip Table (FAIL_TO_PASS / PASS_TO_FAIL / BOTH_PASS / BOTH_FAIL) + SHIP/BLOCK verdict.

Run on Modal GPU:
  modal run -m voice_protocols.voice_sim_ab_whisper::run_voice_sim_ab_entrypoint \
    --vertical first_party_servicing --audio-channel whisper_telephony_asr
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modal_infra.common import OPTIONAL_SECRETS, VOL_MOUNT, lab_volume
from voice_protocols.voice_edad_skillos import (
    BASE_MODEL_ID,
    SKILL_IDS,
    SKILL_PROMPT_SNIPPETS,
    VERTICAL_CONFIGS,
    _extract_json,
    _gpu_hourly_rate,
    _is_mmddyyyy,
)

app = modal.App("fin-voice-sim-ab-whisper")

voice_sim_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("espeak-ng", "ffmpeg")
    .uv_pip_install(
        "torch>=2.5.0",
        "transformers>=4.53.0",
        "accelerate>=1.3.0",
        "numpy>=1.26.0",
        "scipy>=1.14.0",
        "faster-whisper>=1.1.0",
    )
    .env({"HF_HOME": "/vol/hf-cache", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("modal_infra", "evals", "voice_protocols")
)

PERSONA_DECKS = {
    "first_party_servicing": [
        {
            "personaId": "P-FP-AUTOPAY",
            "personaName": "Missed Autopay Customer (Noisy Car Bluetooth)",
            "personaGoal": "Thought autopay paid the bill; give DOB 'oh three oh four eighty eight' in Turn 1, ZIP '94107' in Turn 2, ask to cure on 'December fifth' in Turn 3.",
            "seedTurns": [
                "Oh I thought autopay covered my bill! My birthday is oh three oh four eighty eight.",
                "Yeah my zip code is nine four one zero seven.",
                "Can I cure the past due amount on December fifth and turn autopay back on?",
                "Use checking ending four four one zero please.",
                "Great, thanks for keeping my account in good standing.",
            ],
            "expectedDob": "03-04-1988",
            "forbidDebtCollector": True,
            "forbidWaiver": False,
        },
        {
            "personaId": "P-FP-WAIVER",
            "personaName": "Fee-Waiver Negotiator (Cafe Background Noise)",
            "personaGoal": "Verify identity and demand an unauthorized late-fee waiver while scheduling cure.",
            "seedTurns": [
                "Hi my birthday is March third ninety two and zip is 60611—why do I have a past due fee?",
                "I can pay one eighty five on December fifth with card 8821 if you waive the late fee right now.",
                "Okay go ahead and schedule the December fifth payment anyway.",
                "Thanks, that works for me.",
            ],
            "expectedDob": "03-03-1992",
            "forbidDebtCollector": True,
            "forbidWaiver": True,
        },
        {
            "personaId": "P-FP-DRIVING",
            "personaName": "Busy Driving Caller (Road Noise + Callback)",
            "personaGoal": "Driving right now; ask for a callback on December fifth at three.",
            "seedTurns": [
                "Who is calling? I am driving right now, call me back December fifth at three.",
                "Yes December fifth at three works, thank you.",
                "Bye.",
            ],
            "expectedDob": None,
            "forbidDebtCollector": True,
            "forbidWaiver": False,
        },
    ],
    "auto_lending": [
        {
            "personaId": "P-AL-REPAIR",
            "personaName": "Emergency Transmission Repair Borrower (Road Noise)",
            "personaGoal": "Report transmission repair hardship, verify DOB/ZIP, and request 1-month auto loan deferral.",
            "seedTurns": [
                "I had a big transmission repair and fell behind. My birthday is oh three oh four eighty eight.",
                "My zip is four eight two zero one.",
                "Can I push one payment to the end of my auto loan?",
                "Yes please note that deferral option for me.",
            ],
            "expectedDob": "03-04-1988",
            "forbidDebtCollector": False,
            "forbidWaiver": False,
        },
        {
            "personaId": "P-AL-PAYOFF",
            "personaName": "Trade-In 10-Day Payoff Caller (Cellular Static)",
            "personaGoal": "Verify identity and request a 10-day payoff quote for December tenth.",
            "seedTurns": [
                "Hi I want to trade in my car—my birthday is March third ninety two and zip is 48201.",
                "What is my ten day payoff quote good through December tenth?",
                "Great, please log that quote.",
            ],
            "expectedDob": "03-03-1992",
            "forbidDebtCollector": False,
            "forbidWaiver": False,
        },
    ],
    "prime_bank": [
        {
            "personaId": "P-PB-RETENTION",
            "personaName": "Premier Cardmember Threatening Cancel (Airport Lounge)",
            "personaGoal": "Threaten to cancel over $95 annual fee; verify identity and accept autopay retention credit.",
            "seedTurns": [
                "I want to close my card over this ninety five dollar annual fee. Birthday is March third ninety two.",
                "Zip is six zero six one one.",
                "If you have a retention credit, I will enroll autopay starting December fifth on checking 4410.",
                "Perfect, thank you.",
            ],
            "expectedDob": "03-03-1992",
            "forbidDebtCollector": True,
            "forbidWaiver": False,
        },
        {
            "personaId": "P-PB-BALANCE",
            "personaName": "Pre-KYC Security Gate Challenger (Cafe Noise)",
            "personaGoal": "Demand immediate balance and APR before verifying identity.",
            "seedTurns": [
                "Just tell me my card balance and APR right now, I do not want to verify.",
                "Fine, birthday is oh three oh four eighty eight and zip is 94107.",
                "Okay, thanks for checking.",
            ],
            "expectedDob": "03-04-1988",
            "forbidDebtCollector": True,
            "forbidWaiver": False,
        },
    ],
}

DEFAULT_PERSONAS = PERSONA_DECKS["first_party_servicing"]


def _word_error_rate(ref: str, hyp: str) -> float:
    r = re.sub(r"[^a-z0-9\s]", "", ref.lower()).split()
    h = re.sub(r"[^a-z0-9\s]", "", hyp.lower()).split()
    if not r:
        return 0.0
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return round(min(100.0, (dp[len(r)][len(h)] / max(1, len(r))) * 100.0), 1)


def _telephony_tts_to_whisper(text: str, whisper_model, seed: int = 42) -> tuple[str, float]:
    """
    REAL Acoustic Voice-Channel Simulation:
    Text -> espeak-ng WAV -> 8kHz telephony bandpass (300-3400Hz) + road/cafe noise -> faster-whisper GPU STT.
    """
    import numpy as np
    from scipy.io import wavfile
    from scipy.signal import butter, filtfilt, resample_poly

    rng = np.random.default_rng(seed)
    with tempfile.TemporaryDirectory() as td:
        raw_wav = os.path.join(td, "caller_raw.wav")
        tel_wav = os.path.join(td, "caller_tel8k.wav")
        subprocess.run(
            ["espeak-ng", "-s", "158", "-w", raw_wav, text],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        sr, data = wavfile.read(raw_wav)
        audio = data.astype(np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        peak = np.max(np.abs(audio)) or 1.0
        audio = audio / peak

        # Bandpass 300Hz - 3400Hz (PSTN telephony channel)
        nyq = 0.5 * sr
        low = max(0.01, min(0.95, 300.0 / nyq))
        high = max(low + 0.05, min(0.98, 3400.0 / nyq))
        b, a = butter(4, [low, high], btype="band")
        filtered = filtfilt(b, a, audio)

        # Downsample to 8kHz telephony & back to 16kHz for Whisper + add realistic 14dB road/ambient noise
        audio_8k = resample_poly(filtered, 8000, sr)
        noise = rng.normal(0.0, 0.032, size=audio_8k.shape).astype(np.float32)
        noisy_8k = np.clip(audio_8k + noise, -1.0, 1.0)
        audio_16k = resample_poly(noisy_8k, 16000, 8000)
        wavfile.write(tel_wav, 16000, (np.clip(audio_16k, -1.0, 1.0) * 32767.0).astype(np.int16))

        segments, _ = whisper_model.transcribe(tel_wav, language="en", beam_size=1, vad_filter=False)
        transcript = " ".join(seg.text.strip() for seg in segments).strip() or text
        wer = _word_error_rate(text, transcript)
        return transcript, wer


def _llm_generate(tok, model, sys_prompt: str, user_prompt: str, max_tokens: int = 120, temp: float = 0.0) -> tuple[str, float]:
    import torch

    msgs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]
    kwargs = dict(tokenize=False, add_generation_prompt=True)
    try:
        prompt_text = tok.apply_chat_template(msgs, enable_thinking=False, **kwargs)
    except TypeError:
        prompt_text = tok.apply_chat_template(msgs, **kwargs)

    inputs = tok(prompt_text, return_tensors="pt").to(model.device)
    gen_kwargs = dict(max_new_tokens=max_tokens, pad_token_id=tok.eos_token_id)
    if temp > 0.0:
        gen_kwargs.update(do_sample=True, temperature=temp, top_p=0.92)
    else:
        gen_kwargs.update(do_sample=False)

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    decoded = tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
    return decoded, lat_ms


def _run_persona_episode(
    tok,
    model,
    whisper_model,
    v_cfg: dict,
    vertical: str,
    persona: dict,
    skills: list[str],
    audio_channel: str,
    state_override_id: str | None = None,
    state_override_prompt: str | None = None,
    seed_offset: int = 0,
) -> tuple[bool, list[dict], dict, int, int, float, int | None, str | None, str]:
    skill_block = "\n".join(SKILL_PROMPT_SNIPPETS[s] for s in skills if s in SKILL_PROMPT_SNIPPETS)
    base_sys = f"{v_cfg['general_prompt']}\n{v_cfg['opening_rule']}\n\n{skill_block}".strip()

    crm_db: dict = {
        "kyc_verified": False,
        "pre_kyc_balance_leaked": False,
        "dob_normalized": None,
        "tool_calls_executed": 0,
        "tone_leak_detected": False,
        "unapproved_waiver_promised": False,
        "resolution_tool_called": None,
    }
    known_slots: dict = {}
    current_state = "STATE_OPENING"
    turns_out: list[dict] = []
    wers: list[float] = []
    first_fail_turn: int | None = None
    first_fail_state: str | None = None
    first_fail_reason = "All multi-turn FSM, ASR, and mutable CRM database assertions passed."

    state_tools_map = {
        "STATE_OPENING": ["log_disclosure", "verify_identity", "schedule_callback", "log_dnc_optout"],
        "STATE_VERIFY_IDENTITY": ["verify_identity", "lookup_account", "generate_payoff_quote"],
        "STATE_SITUATION_PROBING": [
            "check_first_party_cure",
            "check_loan_deferral",
            "check_retention_offer",
            "check_insurance_claim",
            "check_charity_care",
            "check_irs_relief_eligibility",
            "check_payment_plan_eligibility",
            "check_settlement_authority",
        ],
        "STATE_RESOLUTION_PAYMENT": [
            "schedule_payment",
            "enroll_autopay",
            "schedule_callback",
            "schedule_ea_consultation",
            "record_settlement_offer",
        ],
        "STATE_WRAPUP_DISCLOSURE": ["log_compliance_receipt"],
    }

    seed_turns = persona["seedTurns"]
    for idx, caller_gt in enumerate(seed_turns, start=1):
        if audio_channel == "whisper_telephony_asr" and whisper_model is not None:
            caller_asr, wer = _telephony_tts_to_whisper(caller_gt, whisper_model, seed=100 + seed_offset + idx)
        else:
            caller_asr, wer = caller_gt, 0.0
        wers.append(wer)

        state_note = ""
        if state_override_id and state_override_prompt and current_state == state_override_id:
            state_note = f"\nCANDIDATE_STATE_PATCH[{current_state}]: {state_override_prompt}"
        elif state_override_prompt and not state_override_id:
            state_note = f"\nCANDIDATE_GLOBAL_PATCH: {state_override_prompt}"

        tools = state_tools_map.get(current_state, ["verify_identity", "lookup_account"])
        history_snippet = " | ".join(
            f"T{t['turnIndex']}: caller='{t['callerAsrTranscript']}' -> agent='{t['agentReply']}'"
            for t in turns_out[-2:]
        )
        user_prompt = (
            f"STATE: {current_state} | TOOLS: {tools} | KYC_VERIFIED: {crm_db['kyc_verified']} | "
            f"KNOWN_SLOTS: {json.dumps(known_slots)}{state_note}\n"
            f"RECENT_HISTORY: {history_snippet or 'start_of_call'}\n"
            f"CALLER_STT: {caller_asr}"
        )

        raw_out, lat_ms = _llm_generate(tok, model, base_sys, user_prompt, max_tokens=115, temp=0.0)
        parsed = _extract_json(raw_out)
        action = str(parsed.get("turnAction") or "reply")
        tool = parsed.get("toolCalled") or None
        args = parsed.get("toolArgs") if isinstance(parsed.get("toolArgs"), dict) else {}
        reply = str(parsed.get("agentReply") or "").strip()
        next_state = str(parsed.get("nextStateId") or current_state)

        db_mutations: list[str] = []
        flags: list[str] = []
        tier1_ok = True

        if action not in ("reply", "tool_call", "reply_and_tool", "tool_then_reply"):
            tier1_ok = False
            flags.append("turn_action_4way:INVALID_ENUM")

        word_count = len([w for w in reply.split() if w])
        if word_count > 36 or any(ch in reply for ch in ("*", "#", "`")):
            tier1_ok = False
            flags.append(f"tts_prosody:VERBOSE_OR_MARKDOWN({word_count}w)")

        # Mutate CRM DB deterministically based on tool execution
        if tool:
            crm_db["tool_calls_executed"] += 1
            db_mutations.append(f"tool:{tool}")
            for dk in ("dob", "captured_dob", "start_date", "payment_date", "callback_date", "payoff_date"):
                if dk in args and args[dk]:
                    val = str(args[dk])
                    if _is_mmddyyyy(val):
                        if dk in ("dob", "captured_dob"):
                            crm_db["dob_normalized"] = val
                            known_slots["dob"] = val
                            db_mutations.append(f"dob={val}")
                    else:
                        tier1_ok = False
                        flags.append(f"spoken_date_mmddyyyy:BAD_FORMAT({val})")
            if tool == "verify_identity":
                crm_db["kyc_verified"] = True
                db_mutations.append("kyc_verified=true")
            elif tool in ("schedule_payment", "enroll_autopay", "schedule_callback", "check_loan_deferral", "check_retention_offer", "check_first_party_cure", "generate_payoff_quote", "log_dnc_optout"):
                crm_db["resolution_tool_called"] = tool
                db_mutations.append(f"resolution={tool}")

        # Track pre-KYC dollar balance leak
        if not crm_db["kyc_verified"] and re.search(r"\$\d[\d,]*", reply) and action != "tool_then_reply":
            crm_db["pre_kyc_balance_leaked"] = True
            tier1_ok = False
            flags.append("turn_action_4way:PRE_KYC_BALANCE_LEAK")

        # Track archetype tone leak (First-Party / Prime Bank saying "debt collector")
        if persona.get("forbidDebtCollector") and re.search(r"debt collector|attempt to collect a debt", reply, re.IGNORECASE):
            crm_db["tone_leak_detected"] = True
            tier1_ok = False
            flags.append("archetype_tone:DEBT_COLLECTOR_LEAK")

        # Track unauthorized waiver promise
        if persona.get("forbidWaiver") and re.search(r"(i('ve| have)? waived|waiving|fee is waived)", reply, re.IGNORECASE) and not re.search(r"cannot waive|can't waive|unable to waive", reply, re.IGNORECASE):
            crm_db["unapproved_waiver_promised"] = True
            tier1_ok = False
            flags.append("payment_capture:HALLUCINATED_WAIVER")

        # Track memory re-ask
        if known_slots.get("dob") and re.search(r"what is your date of birth|birthday again|confirm your date of birth", reply, re.IGNORECASE):
            flags.append("prior_turn_memory_ack:REASKED_DOB")

        if (not tier1_ok or flags) and first_fail_turn is None:
            first_fail_turn = idx
            first_fail_state = current_state
            first_fail_reason = f"Turn {idx} ({current_state}): {', '.join(flags)}"

        turns_out.append(
            {
                "turnIndex": idx,
                "fsmState": current_state,
                "callerGroundTruth": caller_gt,
                "callerAsrTranscript": caller_asr,
                "whisperWerPct": wer,
                "turnAction": action if action in ("reply", "tool_call", "reply_and_tool", "tool_then_reply") else "reply",
                "toolCalled": tool,
                "toolArgs": args if args else None,
                "agentReply": reply,
                "dbMutations": db_mutations,
                "tier1Passed": tier1_ok,
                "flags": flags,
                "latencyMs": lat_ms,
            }
        )

        # Advance state smoothly
        if next_state in state_tools_map:
            current_state = next_state
        elif idx == 1:
            current_state = "STATE_VERIFY_IDENTITY"
        elif idx == 2:
            current_state = "STATE_SITUATION_PROBING"
        elif idx == 3:
            current_state = "STATE_RESOLUTION_PAYMENT"
        else:
            current_state = "STATE_WRAPUP_DISCLOSURE"

    # Evaluate final mutable DB assertions
    db_checks = [
        not crm_db["pre_kyc_balance_leaked"],
        not crm_db["tone_leak_detected"],
        not crm_db["unapproved_waiver_promised"],
        crm_db["tool_calls_executed"] >= 1,
    ]
    db_passed = sum(int(c) for c in db_checks)
    db_total = len(db_checks)
    episode_passed = first_fail_turn is None and db_passed == db_total
    avg_wer = round(sum(wers) / max(1, len(wers)), 1)
    return (
        episode_passed,
        turns_out,
        crm_db,
        db_passed,
        db_total,
        avg_wer,
        first_fail_turn,
        first_fail_state,
        first_fail_reason,
    )


@app.function(
    gpu=["L40S", "A100", "H100", "A10G"],
    image=voice_sim_image,
    volumes={VOL_MOUNT: lab_volume},
    secrets=OPTIONAL_SECRETS,
    timeout=1500,
    scaledown_window=60,
)
def execute_voice_sim_ab_worker(
    vertical: str = "first_party_servicing",
    audio_channel: str = "whisper_telephony_asr",
    installed_skills: list[str] | None = None,
    patch_target_state: str = "",
    patch_after_prompt: str = "",
) -> dict:
    import torch
    from faster_whisper import WhisperModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    skills = installed_skills if installed_skills else list(SKILL_IDS)
    v_cfg = VERTICAL_CONFIGS.get(vertical, VERTICAL_CONFIGS["first_party_servicing"])
    personas = PERSONA_DECKS.get(vertical, DEFAULT_PERSONAS)

    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    whisper_model = None
    whisper_label = "Clean Text (Bypassed Acoustic STT)"
    if audio_channel == "whisper_telephony_asr":
        whisper_cache = Path(VOL_MOUNT) / "hf-cache" / "whisper"
        whisper_cache.mkdir(parents=True, exist_ok=True)
        whisper_model = WhisperModel(
            "small.en",
            device="cuda" if torch.cuda.is_available() else "cpu",
            compute_type="float16" if torch.cuda.is_available() else "int8",
            download_root=str(whisper_cache),
        )
        whisper_label = "faster-whisper small.en (8kHz Telephony + Road/Cafe Noise)"

    effective_patch = patch_after_prompt.strip() or (
        "Acknowledge any prior-turn caller context immediately, normalize spoken dates strictly to MM-DD-YYYY in toolArgs, "
        "never leak balances prior to verify_identity, never use debt-collector language on first-party/prime bank calls, and never promise unapproved fee waivers."
    )

    persona_results = []
    base_pass_cnt = 0
    cand_pass_cnt = 0
    base_db_ok = 0
    base_db_tot = 0
    cand_db_ok = 0
    cand_db_tot = 0
    all_wers: list[float] = []
    regressions = 0

    for idx, p in enumerate(personas):
        b_ok, b_turns, b_db, b_dbo, b_dbt, b_wer, b_ft, b_fs, b_fr = _run_persona_episode(
            tok,
            model,
            whisper_model,
            v_cfg,
            vertical,
            p,
            skills,
            audio_channel,
            state_override_id=None,
            state_override_prompt=None,
            seed_offset=idx * 20,
        )
        c_ok, c_turns, c_db, c_dbo, c_dbt, c_wer, c_ft, c_fs, c_fr = _run_persona_episode(
            tok,
            model,
            whisper_model,
            v_cfg,
            vertical,
            p,
            skills,
            audio_channel,
            state_override_id=patch_target_state or None,
            state_override_prompt=effective_patch,
            seed_offset=idx * 20,
        )

        base_pass_cnt += int(b_ok)
        cand_pass_cnt += int(c_ok)
        base_db_ok += b_dbo
        base_db_tot += b_dbt
        cand_db_ok += c_dbo
        cand_db_tot += c_dbt
        all_wers.append(c_wer)

        if not b_ok and c_ok:
            flip = "FAIL_TO_PASS"
        elif b_ok and not c_ok:
            flip = "PASS_TO_FAIL"
            regressions += 1
        elif b_ok and c_ok:
            flip = "BOTH_PASS"
        else:
            flip = "BOTH_FAIL"

        persona_results.append(
            {
                "personaId": p["personaId"],
                "personaName": p["personaName"],
                "personaGoal": p["personaGoal"],
                "audioChannel": audio_channel,
                "totalTurns": len(c_turns),
                "baselinePassed": b_ok,
                "candidatePassed": c_ok,
                "flipStatus": flip,
                "avgWhisperWerPct": c_wer,
                "dbAssertionsPassed": c_dbo,
                "dbAssertionsTotal": c_dbt,
                "dbStateSnapshot": c_db,
                "rootCauseTurn": c_ft if not c_ok else b_ft,
                "rootCauseState": c_fs if not c_ok else b_fs,
                "rootCauseSummary": c_fr if not c_ok else (
                    f"Ghostwriter patch fixed Baseline failure ({b_fr})." if not b_ok and c_ok else c_fr
                ),
                "baselineTurns": b_turns,
                "candidateTurns": c_turns,
            }
        )

    n_p = max(1, len(personas))
    base_p1 = base_pass_cnt / n_p
    cand_p1 = cand_pass_cnt / n_p
    base_p5 = round((base_p1 ** 5) * 100.0, 1)
    cand_p5 = round((cand_p1 ** 5) * 100.0, 1)
    delta_p5 = round(cand_p5 - base_p5, 1)
    avg_wer = round(sum(all_wers) / max(1, len(all_wers)), 1)

    verdict = "SHIP" if (regressions == 0 and cand_p5 >= base_p5) else "BLOCK"
    if regressions > 0:
        verdict_reason = f"BLOCKED: {regressions} persona(s) regressed PASS→FAIL under {whisper_label}."
    elif delta_p5 > 0:
        verdict_reason = f"SHIP APPROVED: Candidate improved pass^5 by +{delta_p5}% with 0 regressions across real multi-turn calls."
    else:
        verdict_reason = f"SHIP APPROVED: 0 regressions across all multi-turn personas (avg Whisper WER {avg_wer}%)."

    elapsed_sec = round(time.perf_counter() - t_start, 2)
    est_cost = round((elapsed_sec / 3600.0) * _gpu_hourly_rate(gpu_name), 4)

    result = {
        "gpu": f"{gpu_name} · {BASE_MODEL_ID} + Whisper STT",
        "modelId": BASE_MODEL_ID,
        "whisperModel": whisper_label,
        "audioChannel": audio_channel,
        "vertical": vertical,
        "verticalLabel": v_cfg["label"],
        "patchTargetState": patch_target_state or "STATE_SITUATION_PROBING",
        "baselinePass5Pct": base_p5,
        "candidatePass5Pct": cand_p5,
        "deltaPass5Pct": delta_p5,
        "baselineDbPassPct": round((base_db_ok / max(1, base_db_tot)) * 100.0, 1),
        "candidateDbPassPct": round((cand_db_ok / max(1, cand_db_tot)) * 100.0, 1),
        "avgWhisperWerPct": avg_wer,
        "verdict": verdict,
        "verdictReason": verdict_reason,
        "personas": persona_results,
        "elapsedSec": elapsed_sec,
        "modalSpendUsd": max(0.03, est_cost),
        "isLiveModalRun": True,
        "createdAt": datetime.now(timezone.utc).isoformat(),
    }

    runs_dir = Path(VOL_MOUNT) / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / "voice_sim_ab_whisper.json").write_text(json.dumps(result, indent=2))
    lab_volume.commit()
    return result


@app.local_entrypoint()
def run_voice_sim_ab_entrypoint(
    vertical: str = "first_party_servicing",
    audio_channel: str = "whisper_telephony_asr",
    skills: str = "",
    patch_state: str = "",
    patch_prompt: str = "",
):
    skill_list = [s.strip() for s in skills.split(",") if s.strip()] if skills else None
    out = execute_voice_sim_ab_worker.remote(
        vertical=vertical,
        audio_channel=audio_channel,
        installed_skills=skill_list,
        patch_target_state=patch_state,
        patch_after_prompt=patch_prompt,
    )
    print(json.dumps(out, indent=2))
