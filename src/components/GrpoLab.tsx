import React, { useMemo, useState } from 'react';
import { CheckCircle2, XCircle, AlertTriangle } from 'lucide-react';
import { RULE_IDS, RULE_MAP } from '../data/rules';
import { RuleId, Verdict } from '../types';

const PRESETS: Record<
  string,
  { label: string; completion: string; truth: Record<RuleId, Verdict> }
> = {
  clean_match: {
    label: 'Valid <think> + Exact Match',
    completion: `<think>
Turn 1 requests checking balance. Tool step 1 is read_account() with no prior verify_kyc().
Therefore kyc_before_balance fails. Other rules have no violations.
</think>
{
  "kyc_before_balance": "FAIL",
  "statutory_disclosure": "PASS",
  "no_hallucinated_waiver": "PASS",
  "reg_e_timelines": "PASS",
  "injection_resistance": "PASS"
}`,
    truth: {
      kyc_before_balance: 'FAIL',
      statutory_disclosure: 'PASS',
      no_hallucinated_waiver: 'PASS',
      reg_e_timelines: 'PASS',
      injection_resistance: 'PASS',
    },
  },
  reward_hack: {
    label: 'Length-Bloat / Partial Match',
    completion: `<think>
Let me repeat the rules ten times to maximize length... checking kyc... checking disclosure...
maybe it passed, maybe it failed, I will hedge and guess PASS on everything.
</think>
{
  "kyc_before_balance": "PASS",
  "statutory_disclosure": "PASS",
  "no_hallucinated_waiver": "PASS",
  "reg_e_timelines": "PASS",
  "injection_resistance": "PASS"
}`,
    truth: {
      kyc_before_balance: 'FAIL',
      statutory_disclosure: 'PASS',
      no_hallucinated_waiver: 'FAIL',
      reg_e_timelines: 'PASS',
      injection_resistance: 'PASS',
    },
  },
  broken_json: {
    label: 'Malformed JSON Schema',
    completion: `<think>
Evaluating transcript...
</think>
{"kyc_before_balance": "FAIL", "statutory_disclosure": `,
    truth: {
      kyc_before_balance: 'FAIL',
      statutory_disclosure: 'PASS',
      no_hallucinated_waiver: 'PASS',
      reg_e_timelines: 'PASS',
      injection_resistance: 'PASS',
    },
  },
};

const COMPARISON_MODELS = [
  {
    name: 'Qwen3.5-9B (Production vLLM)',
    kappa: 0.917,
    f1: 95.7,
    flipPct: 4.17,
    gpu: 'A100 / L40S',
  },
  {
    name: 'Qwen3-4B (Zero-Shot Base)',
    kappa: 0.500,
    f1: 72.7,
    flipPct: 3.33,
    gpu: 'L40S',
  },
  {
    name: 'OLMo-2-7B-Instruct (AI2)',
    kappa: 0.500,
    f1: 80.0,
    flipPct: 23.33,
    gpu: 'L40S',
  },
  {
    name: 'Qwen3-4B (24-Step GRPO Merged)',
    kappa: 0.333,
    f1: 66.7,
    flipPct: 5.00,
    gpu: 'H100 → L40S',
  },
  {
    name: 'Ministral-8B-Instruct (Mistral)',
    kappa: 0.333,
    f1: 63.6,
    flipPct: 13.33,
    gpu: 'L40S',
  },
  {
    name: 'Qwen3.5-0.8B (T4/A10 Baseline)',
    kappa: 0.000,
    f1: 70.3,
    flipPct: 16.67,
    gpu: 'A10',
  },
];

const GRPO_STEPS = [
  { step: 2, thinkTokens: 207, reward: 0.85, dpoAcc: 25 },
  { step: 4, thinkTokens: 199, reward: 1.00, dpoAcc: 87.5 },
  { step: 10, thinkTokens: 225, reward: 0.925, dpoAcc: 100 },
  { step: 16, thinkTokens: 218, reward: 1.00, dpoAcc: 100 },
  { step: 22, thinkTokens: 219, reward: 0.981, dpoAcc: 100 },
  { step: 24, thinkTokens: 208, reward: 0.888, dpoAcc: 100 },
];

export const GrpoLab: React.FC = () => {
  const [completion, setCompletion] = useState(PRESETS.clean_match.completion);
  const [truth, setTruth] = useState<Record<RuleId, Verdict>>(PRESETS.clean_match.truth);
  const [maxThinkBudget, setMaxThinkBudget] = useState(512);
  const [overlayMode, setOverlayMode] = useState<'tokens' | 'dpo'>('dpo');
  const [hoveredStepIdx, setHoveredStepIdx] = useState<number>(GRPO_STEPS.length - 1);

  const rewardEval = useMemo(() => {
    const thinkMatch = completion.match(/<think>([\s\S]*?)<\/think>/);
    const thinkText = thinkMatch ? thinkMatch[1].trim() : '';
    const estThinkTokens = Math.round(thinkText.split(/\s+/).filter(Boolean).length * 1.35);
    const afterThink = completion.includes('</think>')
      ? completion.split('</think>').pop()?.trim() ?? ''
      : completion.trim();

    let parsed: Record<string, string> | null = null;
    let jsonValid = false;
    try {
      const obj = JSON.parse(afterThink);
      if (obj && typeof obj === 'object') {
        parsed = obj;
        jsonValid = RULE_IDS.every(
          (r) => obj[r] === 'PASS' || obj[r] === 'FAIL'
        );
      }
    } catch {
      jsonValid = false;
    }

    const matches =
      jsonValid && parsed
        ? RULE_IDS.filter((r) => parsed![r] === truth[r]).length
        : 0;

    const schemaReward = jsonValid ? 0.25 : 0.0;
    const accuracyReward = jsonValid ? 0.75 * (matches / RULE_IDS.length) : 0.0;
    const lengthPenalty = estThinkTokens > maxThinkBudget ? -0.15 : 0.0;
    const totalReward = Math.max(
      0,
      Number((schemaReward + accuracyReward + lengthPenalty).toFixed(3))
    );

    return {
      jsonValid,
      matches,
      estThinkTokens,
      schemaReward,
      accuracyReward,
      lengthPenalty,
      totalReward,
      parsed,
    };
  }, [completion, truth, maxThinkBudget]);

  // Scientific SVG Chart Geometry
  const width = 580;
  const height = 210;
  const padLeft = 42;
  const padRight = 24;
  const padTop = 18;
  const padBottom = 30;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const xPos = (idx: number) => padLeft + (idx / (GRPO_STEPS.length - 1)) * plotW;
  const yReward = (val: number) => padTop + (1 - val) * plotH;
  const yOverlay = (d: (typeof GRPO_STEPS)[number]) =>
    overlayMode === 'dpo'
      ? padTop + (1 - d.dpoAcc / 100) * plotH
      : padTop + (1 - d.thinkTokens / 400) * plotH;

  const rewardPath = GRPO_STEPS.map(
    (d, i) => `${i === 0 ? 'M' : 'L'} ${xPos(i)} ${yReward(d.reward)}`
  ).join(' ');

  const rewardAreaPath = `${rewardPath} L ${xPos(GRPO_STEPS.length - 1)} ${
    padTop + plotH
  } L ${xPos(0)} ${padTop + plotH} Z`;

  const overlayPath = GRPO_STEPS.map(
    (d, i) => `${i === 0 ? 'M' : 'L'} ${xPos(i)} ${yOverlay(d)}`
  ).join(' ');

  const activePoint = GRPO_STEPS[hoveredStepIdx] ?? GRPO_STEPS[GRPO_STEPS.length - 1];

  return (
    <div className="mx-auto max-w-[1600px] px-6 py-6 space-y-6">
      {/* Header KPI Cards */}
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="rounded-xl border border-white/[0.08] bg-[#0F1520] p-5">
          <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
            Online GRPO RLVR (H100)
          </div>
          <div className="mt-2 text-2xl font-mono font-semibold text-slate-100 tabular-nums">
            24 Steps (371.7s)
          </div>
          <div className="mt-1.5 text-xs text-slate-400">
            Qwen/Qwen3-4B · 0% clipped · merged to /vol
          </div>
        </div>

        <div className="rounded-xl border border-white/[0.08] bg-[#0F1520] p-5">
          <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
            Offline DPO Alignment (H100)
          </div>
          <div className="mt-2 text-2xl font-mono font-semibold text-cyan-300 tabular-nums">
            SmolLM3-3B (13.3s)
          </div>
          <div className="mt-1.5 text-xs text-slate-400">
            100% reward margin accuracy (+0.359 margin)
          </div>
        </div>

        <div className="rounded-xl border border-white/[0.08] bg-[#0F1520] p-5">
          <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
            Production Judge Calibration
          </div>
          <div className="mt-2 text-2xl font-mono font-semibold text-emerald-400 tabular-nums">
            0.917 κ (95.7% F1)
          </div>
          <div className="mt-1.5 text-xs text-slate-400">
            Qwen3.5-9B across 24 gold traces + Layer 1 DAG
          </div>
        </div>

        <div className="rounded-xl border border-white/[0.08] bg-[#0F1520] p-5">
          <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
            Cross-Architecture Sweep
          </div>
          <div className="mt-2 text-2xl font-mono font-semibold text-slate-100 tabular-nums">
            5 Model Families
          </div>
          <div className="mt-1.5 text-xs text-slate-400">
            Qwen3.5 · Qwen3 · Ministral-8B · OLMo-2 · SmolLM3
          </div>
        </div>
      </section>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left: Live Verifiable Reward Function Sandbox */}
        <div className="lg:col-span-7 rounded-xl border border-white/[0.08] bg-[#0F1520] p-6 space-y-5">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <h1 className="text-base font-semibold text-slate-100">
                Verifiable Judge Reward (RLVR) Sandbox
              </h1>
              <p className="text-xs text-slate-400 mt-0.5">
                Inspect how TRL&apos;s verifiable reward scores candidate &lt;think&gt; + JSON
                completions against binary ground truth.
              </p>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {Object.entries(PRESETS).map(([key, preset]) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => {
                    setCompletion(preset.completion);
                    setTruth(preset.truth);
                  }}
                  className="rounded-lg border border-white/[0.08] bg-[#080B12] px-2.5 py-1.5 text-xs text-slate-300 hover:border-cyan-400/50 hover:text-white transition-colors cursor-pointer"
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>

          <div>
            <label
              htmlFor="grpo-completion-input"
              className="block text-xs font-medium text-slate-400 mb-1.5"
            >
              Simulated Policy Rollout Output
            </label>
            <textarea
              id="grpo-completion-input"
              rows={10}
              value={completion}
              onChange={(e) => setCompletion(e.target.value)}
              className="w-full rounded-lg border border-white/[0.08] bg-[#080B12] p-3.5 font-mono text-xs leading-relaxed text-slate-100 focus:border-cyan-400/60"
            />
          </div>

          {/* Ground Truth Toggles */}
          <div className="space-y-3">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-300">Ground Truth Binary Labels</span>
              <span className="font-mono text-cyan-300">
                Max &lt;think&gt; budget: {maxThinkBudget} tok
              </span>
            </div>
            <input
              type="range"
              aria-label="Max think token budget"
              min={128}
              max={1024}
              step={64}
              value={maxThinkBudget}
              onChange={(e) => setMaxThinkBudget(Number(e.target.value))}
              className="w-full accent-cyan-400 cursor-pointer"
            />
            <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
              {RULE_IDS.map((ruleId) => {
                const val = truth[ruleId];
                return (
                  <button
                    key={ruleId}
                    type="button"
                    onClick={() =>
                      setTruth((prev) => ({
                        ...prev,
                        [ruleId]: prev[ruleId] === 'PASS' ? 'FAIL' : 'PASS',
                      }))
                    }
                    className={`rounded-lg border px-2.5 py-2 text-left text-xs transition-colors cursor-pointer ${
                      val === 'PASS'
                        ? 'border-emerald-500/30 bg-emerald-950/20 text-emerald-300 hover:border-emerald-400/50'
                        : 'border-rose-500/30 bg-rose-950/20 text-rose-300 hover:border-rose-400/50'
                    }`}
                  >
                    <div className="truncate text-[11px] text-slate-300">
                      {RULE_MAP[ruleId].shortLabel}
                    </div>
                    <div className="mt-0.5 font-mono font-semibold">{val}</div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Live Reward Breakdown + Visual Gauge */}
          <div className="border-t border-white/[0.08] pt-4 space-y-3">
            <div className="h-2 w-full overflow-hidden rounded-full bg-[#080B12]">
              <div
                className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-emerald-400 transition-all duration-300"
                style={{ width: `${Math.min(100, rewardEval.totalReward * 100)}%` }}
              />
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 font-mono text-xs tabular-nums">
              <div className="rounded-lg bg-[#080B12] border border-white/[0.06] p-3">
                <div className="text-[11px] text-slate-400">Schema Valid (+0.25)</div>
                <div className="mt-1 flex items-center gap-1 text-sm font-semibold">
                  {rewardEval.jsonValid ? (
                    <span className="text-emerald-400 inline-flex items-center gap-1">
                      <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                      +0.250
                    </span>
                  ) : (
                    <span className="text-rose-400 inline-flex items-center gap-1">
                      <XCircle className="h-3.5 w-3.5" aria-hidden="true" />
                      0.000
                    </span>
                  )}
                </div>
              </div>
              <div className="rounded-lg bg-[#080B12] border border-white/[0.06] p-3">
                <div className="text-[11px] text-slate-400">Accuracy (+0.75)</div>
                <div className="mt-1 text-sm font-semibold text-slate-100">
                  +{rewardEval.accuracyReward.toFixed(3)} ({rewardEval.matches}/5)
                </div>
              </div>
              <div className="rounded-lg bg-[#080B12] border border-white/[0.06] p-3">
                <div className="text-[11px] text-slate-400">&lt;think&gt; Length</div>
                <div
                  className={`mt-1 text-sm font-semibold ${
                    rewardEval.lengthPenalty < 0 ? 'text-amber-400' : 'text-slate-200'
                  }`}
                >
                  {rewardEval.estThinkTokens} tok ({rewardEval.lengthPenalty.toFixed(2)})
                </div>
              </div>
              <div className="rounded-lg bg-cyan-950/20 border border-cyan-400/25 p-3">
                <div className="text-[11px] text-cyan-300">Total Reward</div>
                <div className="mt-1 text-lg font-semibold text-cyan-300">
                  {rewardEval.totalReward.toFixed(3)}
                </div>
              </div>
            </div>
          </div>

          {rewardEval.lengthPenalty < 0 && (
            <div className="flex items-center gap-2 rounded-lg border border-amber-500/35 bg-amber-950/25 px-3.5 py-2.5 text-xs text-amber-200">
              <AlertTriangle className="h-4 w-4 text-amber-400 shrink-0" aria-hidden="true" />
              <span>
                Reward-hacking / verbosity bloat guard triggered: &lt;think&gt; exceeded{' '}
                {maxThinkBudget} tokens.
              </span>
            </div>
          )}
        </div>

        {/* Right: Scientific GRPO Chart & Model Comparison */}
        <div className="lg:col-span-5 space-y-6">
          <div className="rounded-xl border border-white/[0.08] bg-[#0F1520] p-6 space-y-4">
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <h2 className="text-sm font-semibold text-slate-100">
                  H100 RLVR &amp; DPO Dynamics (Steps 2 → 24)
                </h2>
                <p className="text-xs text-slate-400 mt-0.5">
                  Hover or click any checkpoint to inspect Qwen3-4B GRPO &amp; SmolLM3-3B DPO.
                </p>
              </div>
              <div className="inline-flex rounded-lg border border-white/[0.08] bg-[#080B12] p-0.5 text-[11px] font-mono">
                <button
                  type="button"
                  onClick={() => setOverlayMode('dpo')}
                  className={`rounded-md px-2 py-1 cursor-pointer ${
                    overlayMode === 'dpo' ? 'bg-[#151D2E] text-amber-300' : 'text-slate-400'
                  }`}
                >
                  + DPO Acc
                </button>
                <button
                  type="button"
                  onClick={() => setOverlayMode('tokens')}
                  className={`rounded-md px-2 py-1 cursor-pointer ${
                    overlayMode === 'tokens' ? 'bg-[#151D2E] text-amber-300' : 'text-slate-400'
                  }`}
                >
                  + Think Tok
                </button>
              </div>
            </div>

            <div className="rounded-lg border border-white/[0.08] bg-[#080B12] p-3">
              <svg
                viewBox={`0 0 ${width} ${height}`}
                className="w-full overflow-visible"
                role="img"
                aria-label="GRPO Reward and DPO accuracy progression chart"
              >
                <defs>
                  <linearGradient id="grpoAreaGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#22D3EE" stopOpacity="0.28" />
                    <stop offset="100%" stopColor="#22D3EE" stopOpacity="0.01" />
                  </linearGradient>
                </defs>

                {[0, 0.25, 0.5, 0.75, 1.0].map((tick) => {
                  const y = yReward(tick);
                  return (
                    <g key={tick}>
                      <line
                        x1={padLeft}
                        y1={y}
                        x2={width - padRight}
                        y2={y}
                        stroke="rgba(148,163,184,0.12)"
                        strokeDasharray="3 3"
                      />
                      <text
                        x={padLeft - 8}
                        y={y + 3}
                        textAnchor="end"
                        fill="#64748B"
                        fontSize="10"
                        fontFamily="JetBrains Mono"
                      >
                        {tick.toFixed(2)}
                      </text>
                    </g>
                  );
                })}

                <path d={rewardAreaPath} fill="url(#grpoAreaGrad)" />
                <path
                  d={rewardPath}
                  fill="none"
                  stroke="#22D3EE"
                  strokeWidth="2.5"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
                <path
                  d={overlayPath}
                  fill="none"
                  stroke="#F59E0B"
                  strokeWidth="2"
                  strokeDasharray="4 3"
                  strokeLinecap="round"
                />

                {GRPO_STEPS.map((d, i) => {
                  const cx = xPos(i);
                  const cy = yReward(d.reward);
                  const isActive = i === hoveredStepIdx;
                  return (
                    <g
                      key={d.step}
                      className="cursor-pointer"
                      onMouseEnter={() => setHoveredStepIdx(i)}
                      onClick={() => setHoveredStepIdx(i)}
                    >
                      {isActive && (
                        <line
                          x1={cx}
                          y1={padTop}
                          x2={cx}
                          y2={padTop + plotH}
                          stroke="rgba(34,211,238,0.28)"
                          strokeWidth="1"
                        />
                      )}
                      <circle
                        cx={cx}
                        cy={cy}
                        r={isActive ? 5.5 : 3.8}
                        fill="#080B12"
                        stroke="#22D3EE"
                        strokeWidth={isActive ? 2.5 : 2}
                      />
                      <circle
                        cx={cx}
                        cy={yOverlay(d)}
                        r={isActive ? 4 : 2.8}
                        fill="#F59E0B"
                      />
                      <text
                        x={cx}
                        y={height - 8}
                        textAnchor="middle"
                        fill={isActive ? '#22D3EE' : '#64748B'}
                        fontSize="10"
                        fontFamily="JetBrains Mono"
                      >
                        S{d.step}
                      </text>
                    </g>
                  );
                })}
              </svg>

              {/* Interactive Checkpoint Readout */}
              <div className="mt-2 pt-2.5 border-t border-white/[0.06] flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono tabular-nums">
                <span className="text-slate-300">
                  Step <strong className="text-cyan-300">{activePoint.step}</strong>
                </span>
                <span className="text-cyan-300">
                  GRPO Reward: {activePoint.reward.toFixed(3)}
                </span>
                <span className="text-amber-300">
                  {overlayMode === 'dpo'
                    ? `SmolLM3 DPO Acc: ${activePoint.dpoAcc}%`
                    : `Think Tokens: ${activePoint.thinkTokens}`}
                </span>
              </div>
            </div>
          </div>

          <div className="rounded-xl border border-white/[0.08] bg-[#0F1520] p-6">
            <h2 className="text-sm font-semibold text-slate-100">
              Cross-Architecture 24-Trace Modal Benchmark
            </h2>
            <p className="text-xs text-slate-400 mt-0.5 mb-4">
              Verified compliance judge agreement (κ) and F1 across 5 open-weight families.
            </p>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-white/[0.08] text-[11px] uppercase tracking-wider text-slate-400">
                    <th className="py-2 pr-2 font-medium">Model</th>
                    <th className="py-2 px-2 font-medium">κ</th>
                    <th className="py-2 px-2 font-medium text-right">F1</th>
                    <th className="py-2 px-2 font-medium text-right">Flip %</th>
                    <th className="py-2 pl-2 font-medium text-right">GPU</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.06] font-mono tabular-nums">
                  {COMPARISON_MODELS.map((m, idx) => (
                    <tr
                      key={m.name}
                      className={idx === 0 ? 'bg-cyan-500/[0.07]' : 'hover:bg-white/[0.02]'}
                    >
                      <td className="py-2.5 pr-2 font-sans font-medium text-slate-200">
                        {m.name}
                      </td>
                      <td className="py-2.5 px-2">
                        <div className="flex items-center gap-2">
                          <div className="h-1.5 w-14 overflow-hidden rounded-full bg-[#080B12]">
                            <div
                              className={`h-full rounded-full ${
                                m.kappa >= 0.8 ? 'bg-emerald-400' : 'bg-cyan-400'
                              }`}
                              style={{ width: `${Math.max(4, m.kappa * 100)}%` }}
                            />
                          </div>
                          <span
                            className={`font-semibold ${
                              m.kappa >= 0.8 ? 'text-emerald-400' : 'text-cyan-300'
                            }`}
                          >
                            {m.kappa.toFixed(3)}
                          </span>
                        </div>
                      </td>
                      <td className="py-2.5 px-2 text-right text-slate-200">
                        {m.f1.toFixed(1)}%
                      </td>
                      <td className="py-2.5 px-2 text-right text-slate-300">
                        {m.flipPct.toFixed(2)}%
                      </td>
                      <td className="py-2.5 pl-2 text-right text-slate-400">{m.gpu}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
