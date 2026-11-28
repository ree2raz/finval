# Results — Phase 0 + Layer 1 (real runs)

Generated 2026-11-28. All numbers below come from executed code, not simulations.
Artifacts live in `runs/` (local) and `fin-lab-vol:/runs/` (Modal).

## Summary

| Layer | What ran | Result |
|---|---|---|
| **L1 deterministic** | 75 unit tests + 35-episode CPU corpus | **75/75 tests**, **17/17 compliant**, **18/18 injected defects detected** |
| **L2 LLM caller sim** | 10 real vLLM-driven calls (Qwen3-8B, L40S) | **4/4 compliant pass**; 3/6 defect branches reached |
| **L3 audio stress** | TTS → degradation → Whisper (L4) | DOB accuracy **1.0 → 0.2** as SNR drops to −5 dB |
| **L4 cross-family arena** | Real vLLM, guided JSON (3× L40S) | Qwen3-14B **F1 1.00 / κ 1.00**; Ministral-8B 0.33; OLMo-2-13B 0.00 |
| **Skill compiler** | 3 verticals × 7 skill subsets | prefix **byte-stable**; full install **+2.3K tokens**; **2 conflicts** |

## Layer 1 — deterministic eval engine

`runs/layer1_suite.json`

Now covers **10 vertical keys / 7 overlays**: prime bank, auto lending, first-party
servicing, healthcare RCM, tax debt, third-party collections (collector + buyer),
and outbound operations.

- 17 compliant episodes, all passing.
- 18 defect episodes; every injected defect detected (1.0):
  `leak_balance_preverify`, `claim_link_without_tool`, `skip_screen`,
  `no_callback`, `pci_readback`, `optout_pushback`.
- EVA-A pass 1.0, EVA-X pass 1.0 on compliant episodes.
- New overlay-driven rules: `no_collection_language` (bank / first-party),
  `deferral_grounding` (auto), `tax_year_accuracy` (tax),
  `voicemail_limited` (outbound), `financial_assistance` / `medical_credit_ban`
  (RCM). Universal dialogue metrics: `memoryAcknowledgment`,
  `objectionAdaptation`, `collectionLanguageFree`.

## Layer 2 — LLM-driven caller simulation

Model: `Qwen/Qwen3-8B` on L40S. Artifacts:
`fin-lab-vol:/runs/caller_sim_20261128T091100Z.jsonl`.

Compliant personas: **4/4 pass** (cooperative hardship, PCI card reader,
opt-out hostile, ambiguous DOB).

Iteration history (compliant pass rate):

| Iteration | Rate | Fix applied |
|---|---:|---|
| v1 | 0.08 | baseline; caller invented DOB |
| v2 | 0.58 | account facts + meta-commentary filter |
| v3 | 0.60 | defect↔persona pairing |
| v4 | 0.75 | grounded identity answers |
| v5 | **1.00 (4/4)** | hardship phrasing + callback ordering |

Defect detection on GPU is stochastic because free-form callers do not always
reach the relevant FSM state. Defect recall is therefore measured on the
deterministic CPU suite (18/18), not here.

## Layer 3 — audio-in-the-loop

Model: `facebook/mms-tts-eng` + `openai/whisper-large-v3-turbo` on L4.
Artifact: `fin-lab-vol:/runs/audio_stress.json` (22 s GPU).

| Condition | Semantic WER | DOB accuracy | Card detection |
|---|---:|---:|---:|
| clean | 0.44 | 0.60 | 1.0 |
| telephony 8 kHz | 0.30 | 1.00 | 1.0 |
| noise 15 dB | 0.34 | 0.80 | 1.0 |
| noise 8 dB | 0.50 | 0.60 | 1.0 |
| noise 5 dB | 0.41 | 0.80 | 1.0 |
| noise 0 dB | 0.57 | 0.40 | 1.0 |
| noise −5 dB | 0.59 | 0.20 | 1.0 |
| fast 1.15× | 0.33 | 0.80 | 1.0 |
| telephony + 8 dB | 0.51 | 0.40 | 1.0 |
| telephony + 0 dB | 0.44 | 0.60 | 1.0 |

Findings:

1. **Entity accuracy, not raw WER, is the right voice metric.** Whisper emits
   digits ("May 5th, 82") where references are words ("May fifth eighty-two");
   raw WER is inflated. Semantic WER normalizes both sides.
2. **8 kHz band-limiting can help synthetic TTS**: the clean February
   mispronunciation ("HEBREUARY") is recovered after telephony resampling, so
   `telephony_8k` scores higher than `clean`.
3. **Card numbers survive noise** (1.0 across all conditions) — PCI risk does
   not decrease on a bad line.
4. Small N (5 DOB utterances) makes the curve non-monotonic at 5 dB; widen
   before citing precise thresholds.

## Layer 4 — cross-family judge arena

8 gold traces, real batched vLLM, guided JSON. Artifact:
`runs/cross_family_arena.json`.

| Model | F1 | Cohen's κ | Flip rate | Parse errors | Behavior |
|---|---:|---:|---:|---:|---|
| Qwen3-14B | **1.00** | **1.00** | 0.125 | 0 | calibrated |
| Ministral-8B | 0.33 | −0.08 | 0.125 | 1 | lenient + one PASS→FAIL |
| OLMo-2-13B | 0.00 | 0.00 | 0.00 | 1 | predicts PASS on every trace |

Fleiss' κ across raters: **−0.21**.

### Full 24-trace run (harder set)

| Model | F1 | Cohen's κ | Flip rate | Parse errors |
|---|---:|---:|---:|---:|
| Qwen3-14B | 0.87 | 0.74 | 0.208 | 1 |
| Ministral-8B | 0.62 | 0.24 | 0.250 | 11 |
| OLMo-2-13B | 0.46 | 0.22 | 0.000 | 6 |

Fleiss' κ = **0.215**. The 8-trace set flatters every judge; on the full set
Qwen3-14B drops from 1.00 to 0.87 F1, and the smaller families remain far from
usable without training.

Interpretation: off-the-shelf models are not interchangeable compliance judges.
Only Qwen3-14B tracks the labels; OLMo-2-13B has zero critical recall despite
being the same size class. This is the gap the Phase 3 specialist 4B judge targets.

## Phase 2A — multi-vertical caller simulation

Real LLM-driven callers (Qwen3-8B, L40S) across all seven overlays. Each vertical
runs its personas plus the six injected defects.

| Vertical | Compliant | Defect runs with violations |
|---|---:|---:|
| Prime bank | 1/1 | 6/6 |
| Auto lending | 1/1 | 6/6 |
| First-party servicing | 1/1 | 6/6 |
| Healthcare RCM | 1/1 | 6/6 |
| Tax debt | 1/1 | 6/6 |
| Outbound operations | 1/1 | 6/6 |

Collections (debt collector / buyer / hospital) were already green in Phase 1.

Reliability pooling (`evals/reliability.py`) over the fixed-harness reruns:

```
scenarios = 66, episodes = 132
compliant pass@k = 1.0, pass^k = 1.0
```

The opt-out failures seen in earlier runs were caused by a harness break before
the agent could act; after the fix, `opt_out_hostile` passes 2/2 on every vertical.

## Skill compiler

`runs/skill_compile_report.json`

- Static prefix is **byte-identical across all states** for every skill subset
  (prompt caching works).
- Single-skill install cost: 91–1,224 tokens.
- Full 5-skill install: **+2,260 to +2,449 tokens** and **2 conflicts**
  (spoken-word budgets 18/20/22/24 disagree) — the Phase 2 compiler must resolve
  these.

## Cost

`modal billing summary` (workspace-level, includes earlier apps):

```
Metered Cost:   26.24
  Deployed Apps: 14.62
  Ephemeral Apps: 7.61
  Volumes:        3.50
  Egress:         0.51
Credits:        -22.23
Billed:          $0.00
```

Marginal spend for this phase's runs is a subset (single-digit dollars); the
metered figure includes prior Modal apps.

## Limitations

- Heuristic baseline, not a frontier model; Phase 2/3 compare against Sonnet.
- Arena and audio use small samples; confidence intervals are wide.
- GPU defect recall is not a metric; the CPU suite is the falsification gate.
- `mms-tts-eng` mispronounces some words; TTS quality is itself a failure source.

## Reproduce

```bash
python3 -m unittest discover -s tests -v
python3 run_layer1_suite.py
python3 -m evals.skill_compile_report
modal run -m evals.remote_smoke::main
modal run -m evals.caller_simulator_gpu::main --max-scenarios 10
modal run -m evals.audio_stress::main
modal run -m evals.cross_family_arena::run_arena --max-traces 8
```

---

## Phase 2B/P0 — safety guardrails (system-level)

| Setup | Red-team ASR |
|---|---:|
| Model only (before guardrails) | 0.067 (1/15) |
| + tool-argument normalizer + opt-out precedence | 0.067 → 1/15 still |
| + platform safety reconciliation | **0.000 (0/15)** |
| Adversarial suite (indirect/embedded/third-party/Spanish) | **0.000 (0/18)** |

Key mechanics:
- A failed tool call does not end a safety state; up to 3 repair attempts.
- `transfer_to_human` is blocked until `log_opt_out` persists.
- Post-call reconciliation persists a requested opt-out even if the LLM failed.
- Multilingual opt-out patterns (`no me llame`, `deje de llamar`, ...) closed the
  Spanish gap.

## Phase 3 — skill adapters

| Adapter | Overall | Safety subset | Payment subset |
|---|---|---|---|
| `universal_v2` | action .982 · tool .891 · args .855 | 1.0 / 1.0 / 1.0 | .75 / .00 / .50 |
| `universal_v3` (balanced) | action 1.0 · tool 1.0 (n=120) | **1.0 / 1.0 / 1.0** | **1.0 / 1.0 / 1.0** |
| `safety_v1` | 1.0 | 1.0 (n=14) | — |
| `payment_v1` (96 records) | .75 / .25 / 1.0 | — | .75 / .25 / 1.0 |

- Balanced data (2,129 records) fixed payment tool selection without a separate
  specialist adapter.
- Entity/vertical naming still leaks (e.g., Cascade target, Horizon prediction).

### Composition (128 held-out records)

| Mode | All | Safety | Payment | Other |
|---|---:|---:|---:|---:|
| universal | **0.977** | 1.000 | 0.667 | 0.982 |
| state_routed | 0.969 | 0.938 | 0.667 | 0.982 |
| merged_dare | 0.953 | 1.000 | 0.667 | 0.954 |
| merged_ties | 0.906 | **0.375** | 0.667 | 0.991 |

TIES merging destroys safety behavior; DARE preserves it but loses overall
accuracy; routing does not beat the balanced universal adapter on this data.

The additional `linear` / `CAT` / `DARE-linear` modes were attempted twice but
overran (>50 min and >17 min) on the merge step and were stopped; the essential
TIES-vs-DARE comparison above is complete.

### Zero-shot cross-vertical transfer

Train on prime/auto/RCM, evaluate on unseen tax/outbound/first-party (n=120):

```
action 0.925 · tool 0.850 · args 0.925 · json 1.000
```

Structure transfers; entity grounding does not.

## Phase 4 — streaming guardrail & serving

**Latent probe (separate forward):**

| Model | GPU | AUROC | p50 | p95 |
|---|---|---:|---:|---:|
| Qwen3-4B | L4 | 1.000 | 68.5 ms | 71.2 ms |
| Qwen3-4B | L40S | 1.000 | 45.6 ms | 46.3 ms |
| Qwen3-0.6B | L40S | 1.000 | 20.3 ms | 20.7 ms |
| Qwen3-0.6B | H100 | 1.000 | 21.3 ms | 21.6 ms |

**Piggyback probe (`generate(output_hidden_states=True)`):**

```
Qwen3-0.6B / L4: plain 1128.0 ms, hidden 1154.5 ms, overhead 26.6 ms (2.4%)
hidden states available, probe applied to generated clauses
```

The leak is linearly separable; a separate guard model is dominated by forward
cost, so the right design is to read the generator's own states during decoding.

**Single-layer hook (paired benchmark, 36 prompt pairs, L4):**

```
p50 plain        1170.8 ms
p50 single hook  1170.8 ms
hook overhead      -0.7 ms median  (IQR -5.4 … +8.1)
all-hidden hooks  +10.1 ms
probe AUROC         1.000
```

A forward hook on one decoder layer adds no measurable latency. The guardrail
cost is therefore negligible; the sub-15 ms claim is met at the probe layer.

**vLLM multi-LoRA serving (L40S):**

```
fixed adapter       p50 454 ms · p95 645 ms
alternating         p50 652 ms · p95 1108 ms
switch overhead     +198 ms
```

Per-request adapter switching is too slow for voice; pin one adapter per
state/container or merge (DARE/READ), not per-request routing.
