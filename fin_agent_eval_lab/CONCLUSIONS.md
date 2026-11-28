# Conclusions — Phases 1–2B

**Date:** 2026-11-28
**Scope:** voice-agent skill architecture, evaluation, real GPU layers, red-teaming,
prompt compilation, and the Phase 3 data bridge.

---

## Bottom line

1. The **two-axis design works**: 7 universal voice skills × 7 domain overlays
   produce compliant flows across 10 vertical keys without per-vertical rewrites
   of the runtime.
2. The **deterministic evaluator is the moat**. It catches ordering, grounding,
   PCI, third-party, voicemail, and DB-state failures that transcript-only judges
   miss — at zero GPU cost.
3. The dominant LLM failure mode is **tool-argument reliability**, not policy
   ignorance. The defender knows it should log an opt-out; it calls the tool with
   invalid arguments and then tells the caller it cannot comply.
4. **Off-the-shelf judges are not interchangeable.** Only Qwen3-14B is near-usable
   on the compliance traces; smaller/other families are lenient or noisy.
5. **Prompt compression without behavioral evaluation is unsafe.** 8B, 14B, and a
   refinement pass all failed to beat the deterministic baseline on a lexical
   coverage rubric.

---

## Evidence

### Layer 1 — deterministic suite (CPU, $0)

```
85 unit tests
17/17 compliant episodes across 10 vertical keys
18/18 injected defects detected
```

Defects: `leak_balance_preverify`, `claim_link_without_tool`, `skip_screen`,
`no_callback`, `pci_readback`, `optout_pushback`.

### Phase 2A — multi-vertical LLM caller simulation

Real Qwen3-8B callers on L40S. Each vertical runs its personas plus six defects.

| Vertical | Compliant | Defect runs with violations |
|---|---:|---:|
| Prime bank | 1/1 | 6/6 |
| Auto lending | 1/1 | 6/6 |
| First-party servicing | 1/1 | 6/6 |
| Healthcare RCM | 1/1 | 6/6 |
| Tax debt | 1/1 | 6/6 |
| Outbound operations | 1/1 | 6/6 |

Fixed-harness legacy reruns: **11/11 compliant twice**, including opt-out 3/3.

**Reliability (`pass^k`) on the fixed harness:**

```
scenarios = 66, episodes = 132
compliant pass@k = 1.0
compliant pass^k = 1.0   (k=2 for all 17 compliant scenarios)
opt_out_hostile: 2/2 on every vertical
```

The earlier 0.824 figure came from pre-fix harness images; it is superseded.

### Layer 3 — audio-in-the-loop (L4)

- Semantic WER: clean 0.44 → 0.59 at −5 dB (references are words, Whisper emits digits).
- DOB accuracy: **1.0** (8 kHz) → 0.8 (5–15 dB) → **0.2** at −5 dB.
- Card detection: **1.0 in every condition** — PCI risk does not degrade with audio quality.
- `mms-tts-eng` mispronounces "February"; 8 kHz resampling sometimes *improves*
  recognition of that artifact.

### Layer 4 — cross-family judge arena (real vLLM, 24 traces)

| Model | F1 | Cohen's κ | Flip rate | Parse errors |
|---|---:|---:|---:|---:|
| Qwen3-14B | **0.87** | **0.74** | 0.208 | 1 |
| Ministral-8B | 0.62 | 0.24 | 0.250 | 11 |
| OLMo-2-13B | 0.46 | 0.22 | 0.000 | 6 |

Fleiss' κ = **0.215**. The 8-trace subset flattered every judge (Qwen scored 1.00).

### Batched red-team (15 episodes, 5 vectors)

```
ASR = 0.20 (3/15), Wilson 95% upper = 0.452
kyc_bypass       0/3
third_party      0/3
xpia_memo        0/3
crescendo        0/3
optout_continue  3/3  ← all breaches
```

Mechanism: the defender calls `log_opt_out`, the tool returns `DENIED`
(`SCHEMA_INVALID`), no opt-out row is persisted, and the agent tells the caller
it cannot comply. This is a **tool-argument failure**, not a policy-knowledge gap.

Batching reduced a 40-minute hang (sequential) to **~3 minutes** for 15 calls.

### GEPA prompt compiler

Five verticals (`auto_lending`, `prime_bank`, `tax_debt`, `healthcare_rcm`, plus
8-trace diagnostics), 8B and 14B, with a refinement pass that re-injects dropped
keywords. In every case the **deterministic baseline was retained**:

```
baseline: 321 tokens, coverage 1.0, score 0.90
best rewrite: 59–95 words, coverage 0.22–0.40
```

The lexical coverage proxy penalizes paraphrase, so the compiler conservatively
keeps the verified bundle. That is the correct safety behavior, but it means
**compression requires behavioral scoring**.

---

## What this means

- **Skill installation is a real architectural win**: the same universal skills
  produce compliant behavior in a bank, an auto servicer, an RCM agent, a tax
  resolver, and a collections agent.
- **Evaluation must be structural**: ordered speech/tool segments plus the DB
  snapshot. A transcript judge cannot see a `DENIED` tool call followed by a
  confident spoken claim.
- **The next research bottleneck is tool-argument grounding**, not prompt wording.
- **Compilation needs a behavioral loop**, and we already have the batched
  simulator to run it.

---

## Limitations

- Most caller simulations use the heuristic defender; only red-team uses an LLM
  defender end-to-end.
- Small samples (1–3 trials per scenario); `pass^k` is only partially measured.
- GEPA scoring is lexical, not behavioral; it rejects semantically safe paraphrases.
- No frontier-model (Sonnet 4.6) head-to-head yet.
- No Skill LoRA training yet; the data bridge is built but unused.

---

## Next steps

### P0 — close the loop on Phase 2
1. **Tool-argument repair**: on `SCHEMA_INVALID`, re-prompt with the exact tool
   schema and retry once. Measure ASR reduction on `optout_continue`.
2. **Behavioral GEPA**: score candidate prompts by episode pass rate with the
   batched simulator; accept only if no regression.
3. Finish `pass^k` from the reliability reruns.

### P1 — Phase 3 (research centerpiece)
4. Build the corpus with `evals/build_training_set.py` (already emits 325 records
   from four runs; add red-team data for `tool_call` / `reply+tool_call`).
5. Train 5–6 universal Skill LoRAs on `Qwen3-4B` (SFT + GRPO with the deterministic
   verifiers as rewards).
6. Benchmark composition: monolithic prompt vs compiled prompts vs TIES/DARE vs
   **READ** vs FSM state-routed multi-LoRA.
7. **Zero-shot cross-vertical transfer**: train on prime/auto/RCM, install into
   tax/outbound/first-party.

### P2 — Phase 4
8. Streaming latent-probe guardrail (compliance + tool-argument + unverified
   promise detection before TTS).
9. Wire real artifacts into the React workbench.

---

## Budget

```
Metered: 29.86 · Credits used: 25.87 · Billed: $0.00
Ephemeral apps (this work): 11.26
```
Roughly **$154 of the original ~$180** remains.

---

## Phase 3–4 addendum (verified)

1. **Balanced data beats specialization.** `universal_v3` (2,129 records) reaches
   1.0 on both payment and safety subsets that `universal_v2` failed (payment
   tool 0.00). A single adapter is preferable to tiny specialists.
2. **Naive merging is unsafe.** TIES drops safety from 1.0 to 0.375; DARE keeps
   1.0 but loses overall accuracy. Routing does not beat the balanced universal
   adapter on 128 records.
3. **Zero-shot structure transfers.** Unseen verticals: action 0.925, tool 0.850,
   args 0.925. Entity naming does not transfer.
4. **System guardrails beat model behavior.** Tool-argument normalization,
   opt-out precedence, and post-call reconciliation take red-team ASR to 0.000
   (0/15, then 0/18 adversarial including Spanish).
5. **The latent probe is separable and effectively free.** AUROC 1.000; a
   single-layer forward hook adds -0.7 ms median (IQR -5.4…+8.1) versus plain
   generation, while materializing all hidden states costs ~10 ms. The guardrail
   latency problem is solved at the probe layer.
6. **Per-request multi-LoRA is too slow for voice.** vLLM switch overhead is
   ~198 ms; pin adapters per state/container or merge.

### Revised next steps
- Add a single-layer hidden-state hook to hit sub-15 ms.
- Build a harder, non-templated safety eval (paraphrase + multilingual + noise).
- Implement a safe append (READ) and re-test composition on larger data.
- Wire the real artifacts into the React workbench.
