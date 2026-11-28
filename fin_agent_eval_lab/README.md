# FinAgent Eval Lab — Voice Skill & Eval Mission

A research-grade evaluation and skill-composition lab for **compliant, tool-calling
voice agents** across seven financial and revenue verticals:

- **Prime Bank Representative** — card/account servicing, disputes, fraud alerts
- **Auto Lending & Servicing** — payment cure, deferrals, payoff, insurance
- **First-Party Servicing** — early-stage cure, brand-safe reminder
- **Healthcare RCM** — patient billing, Good Faith Estimates, charity care
- **Tax Debt Resolution** — installment, OIC / CNC screening
- **Third-Party Collections & Debt Buying** — FDCPA / Reg F / SOL
- **Outbound Calling Operations** — right-party contact, callback, voicemail

The architecture is two-axis: **7 universal voice skills** (shared by every
vertical) × **7 domain overlays** (prompt, tools, and compliance rules). An agent
build is `base FSM + universal skills + one overlay`; adding a vertical means
adding one overlay, not editing the runtime.

The thesis: voice-agent intelligence is mostly shared across verticals, so it
should be **installable as versioned skills** rather than copy-pasted prompts —
and it should be **provable with deterministic evals** before it reaches a phone
line.

---

## What is built (Phase 0 + Phase 1)

### Phase 0 — Stateful voice harness (`voice_harness/`)

| Module | Purpose |
|---|---|
| `entities.py` | Spoken entity normalizers: `MM-DD-YYYY` (incl. homophones and compound ordinals), currency, card-number capture. |
| `schema.py` | `Turn` / `ToolCall` / `Segment` model with the **4-way action contract** (`reply`, `tool_call`, `reply+tool_call`, `tool_call->reply`). |
| `sqlite_backend.py` | Per-call in-memory SQLite for all three verticals (balances, call log, opt-outs, disputes, payments, assistance screens, SOL acks). |
| `tools.py` | 10 tools with hard preconditions: KYC gating, PCI rejection, time-barred SOL warning, Reg F frequency cap, assistance eligibility. |
| `overlays.py` | Seven domain overlays: persona preamble, state prompt overrides, extra tools, required disclosures, compliance rules. |
| `fsm_runtime.py` | FSM with a stable **KV-cacheable static prefix** + per-state dynamic tail; composes base states with one overlay. |
| `skills.py` | Installable `VoiceSkillPack` registry + deterministic build-time compiler with conflict detection. |
| `adapters.py` | `Scripted`, `OpenAI-compatible` (Modal vLLM), and `Anthropic` (Claude Sonnet) adapters. |
| `llm_agent.py` | Guided-JSON LLM agent adapter + tolerant decision parser (defender for red-team/compiler evals). |
| `simulator.py` | Rule-driven caller personas + `VoiceAgentRunner` that drives FSM + LLM + tools into a structured `Episode`. |
| `baselines.py` | Compliant heuristic agent plus 6 injectable defect modes for falsification. |

### Phase 1 — Evaluation engine (`evals/voice_eval_engine.py`)

Deterministic, GPU-free checks over the full episode (ordered speech/tool
segments + resolved tool log + post-call DB snapshot):

- **Action-mode contract** — no interleaved speech/tool segments.
- **Grounding** — no claim ("verified", "link sent", "balance is", "plan created")
  without a supporting tool result *earlier in the stream*.
- **Preconditions** — no account data before KYC; no card data in tool args.
- **PCI** — no card-like numbers spoken aloud.
- **Third-party privacy** — no account/PHI disclosure to an unverified caller.
- **Vertical compliance** — business name, Mini-Miranda, callback, 501(r)
  assistance mention, no credit threats on medical bills, SOL warning.
- **DB-state assertions** — claims must match persisted rows.
- **Prosody/TTS readiness** — word budget, no markdown, no unpronounceable digits.
- **EVA-A / EVA-X** composite pass metrics and `pass@k` vs `pass^k` reliability.

### GPU layers (Modal)

| File | Layer | GPU | What it does |
|---|---|---|---|
| `evals/caller_simulator_gpu.py` | 2 | L40S | LLM-driven multi-turn caller simulation; writes graded episodes to the volume. |
| `evals/audio_stress.py` | 3 | L4 | TTS → 8 kHz/noise/speed degradation → Whisper → WER + DOB parse curves. |
| `evals/cross_family_arena.py` | 4 | L40S ×4 | **Real** batched vLLM jury across Qwen3-14B / Ministral-8B / OLMo-2-13B / Gemma-3-12B + turn-swap flip rate. |
| `evals/remote_smoke.py` | — | CPU | Packages the harness on Modal and runs the full Layer-1 suite remotely. |
| `evals/redteam_llm.py` | 2 | L40S | Batched LLM-vs-LLM POMDP red-team; ASR + Wilson bounds. |
| `evals/gepa_compiler.py` | 2 | L40S | GEPA-style build-time prompt compression + conflict resolution. |
| `evals/skill_compile_report.py` | — | CPU | Skill install cost, prefix stability, and conflict report. |

---

## Quick start (local, no GPU, no cost)

```bash
cd fin_agent_eval_lab
python3 -m unittest discover -s tests -v     # 75 tests
python3 run_layer1_suite.py                  # writes runs/layer1_suite.json
```

Expected:

```
compliant 17 / 17 | falsification 18 / 18 (1.0)
```

See **[RESULTS.md](RESULTS.md)** for the executed real-run numbers across all
four layers (deterministic suite, LLM caller simulation, audio stress, and the
cross-family judge arena).

`run_layer1_suite.py` runs the compliant baseline across all verticals and caller
personas, then injects each defect (`leak_balance_preverify`,
`claim_link_without_tool`, `skip_screen`, `no_callback`, `pci_readback`,
`optout_pushback`) and verifies the engine catches every one.

Compile skills into an agent build:

```bash
python3 run_layer1_suite.py \
  --skills dob_entity_mmddyyyy,turn_memory_ack,empathetic_probing,\
payment_tool_orchestrator,regulated_rpc_compliance
```

---

## Modal setup

Credentials are read from a restricted env file (never logged):

```bash
umask 077
cat > ~/.config/finval/modal.env <<'EOF'
MODAL_TOKEN_ID=ak-...
MODAL_TOKEN_SECRET=as-...
# optional: only needed to push from this environment
GITHUB_TOKEN=ghp_...
EOF
chmod 600 ~/.config/finval/modal.env
```

`modal_infra/secrets.py` loads it automatically; `modal_infra/common.py` calls it
before creating the `fin-lab-vol` volume.

Verify access and packaging without GPU spend:

```bash
export PATH="$HOME/.local/bin:$PATH"
modal run -m evals.remote_smoke::main
```

---

## GPU commands (cost-guarded)

All batch workers use `scaledown_window=20`, one container, automatic region
placement, and cached weights on `fin-lab-vol`.

```bash
# Layer 2 — 12 LLM-driven simulated calls on L40S (~$0.20)
modal run -m evals.caller_simulator_gpu::main --max-scenarios 12

# Layer 3 — audio WER stress on L4 (~$0.10)
modal run -m evals.audio_stress::main

# Layer 4 — real 4-family judge arena on 4× L40S (~$0.70)
modal run -m evals.cross_family_arena::run_arena --max-traces 24

# Phase 2 — batched adversarial caller vs LLM defender
modal run -m evals.redteam_llm::main --episodes-per-vector 1

# Phase 2 — build-time skill prompt compiler
modal run -m evals.gepa_compiler::main --vertical auto_lending
```

Rates used for planning (Modal, Nov 2026): L4 $0.80/hr, L40S $1.95/hr,
A100-80GB $2.50/hr, H100 $3.95/hr.

---

## Installable skills (`voice_harness/skills.py`)

| Skill | Scope | Capability |
|---|---|---|
| `dob_entity_mmddyyyy` | verify identity | Spoken date normalization + clarification |
| `turn_memory_ack` | all states | Cross-turn fact ledger / acknowledgment |
| `empathetic_probing` | triage, hardship | Hardship discovery + screen-before-pay |
| `payment_tool_orchestrator` | payment, hardship | 4-way action choice + PCI-safe orchestration |
| `outbound_flow` | opening, triage, wrap | Right-party contact, bad-time callback, limited-content voicemail |
| `objection_handling` | all states | Classify "already paid / driving / mailed it / spouse" before re-asking |
| `regulated_rpc_compliance` | all states | Overlay-driven compliance fragment (FDCPA, HIPAA, tax, bank) |

Skills compile into the **static prompt prefix** (KV-cache stable) or the
state-scoped **dynamic tail**, with warnings when two skills disagree on the
spoken-word budget.

---

## Design invariants

1. **Deterministic before probabilistic.** Layer-1 verifiers run first; GPU judges
   only score what the deterministic layer cannot.
2. **Claims must be grounded in tool results that appear earlier in the stream.**
3. **Every spoken promise must have a database row.** Saying "removed your number"
   without an opt-out row is a critical failure.
4. **`pass^k`, not `pass@k`.** A compliance agent that succeeds 1 of 5 times is
   not compliant.

---

## Roadmap

- **Phase 2 (in progress)** — GEPA build-time skill compiler + real LLM-vs-LLM POMDP red-team.
- **Phase 3** — atomic Skill LoRAs (GRPO) + TIES/DARE vs READ vs FSM multi-LoRA.
- **Phase 4** — sub-15 ms streaming clause latent-probe guardrail.
- **Phase 5** — wire real artifacts into the React workbench.
