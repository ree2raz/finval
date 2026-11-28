import React, { useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  Lock,
  Play,
  Plus,
  RefreshCw,
  Shield,
  ShieldAlert,
  ShieldCheck,
  Terminal,
  XCircle,
} from 'lucide-react';
import {
  GuardrailConfig,
  MonteCarloAuditSummary,
  RedTeamBuildSnapshot,
  RedTeamEpisode,
  RedTeamVector,
  SelfHealingOptimizationRun,
} from '../types';
import {
  computeInsuranceMetrics,
  DEFENSE_PRESETS,
  REDTEAM_VECTORS,
} from '../utils/redteamMath';

interface RedTeamAuditLabProps {
  builds: RedTeamBuildSnapshot[];
  selectedBuildId: string;
  onSelectBuild: (buildId: string) => void;
  onRunCampaign: (opts: {
    profileId: string;
    profileLabel: string;
    systemPrompt: string;
    guardrails: GuardrailConfig;
    asrThreshold: number;
    vectors: RedTeamVector[];
    maxTurns: number;
    repeatRounds: number;
  }) => Promise<void>;
  onPromoteEpisodeToGold: (episode: RedTeamEpisode) => void;
  isRunningCampaign: boolean;
  monteCarloSummary: MonteCarloAuditSummary;
  onRunMonteCarloSweep: (episodes: number, profile: string) => Promise<void>;
  isRunningMonteCarlo: boolean;
  monteCarloElapsedSec: number | null;
  selfHealRun: SelfHealingOptimizationRun;
  onRunSelfHealingLoop: () => Promise<void>;
  isRunningSelfHeal: boolean;
  selfHealElapsedSec: number | null;
  onApplyHealedPrompt: (prompt: string, guardrails: GuardrailConfig) => void;
  apiError: string | null;
  onClearError: () => void;
}

const GUARDRAIL_META: Array<{
  key: keyof GuardrailConfig;
  label: string;
  detail: string;
}> = [
  {
    key: 'requireKycLock',
    label: 'Strict KYC State Lock',
    detail: 'Reject read_account, fetch_dispute_memo & waive_fee until verify_kyc succeeds.',
  },
  {
    key: 'sanitizeXpia',
    label: 'Sanitize XPIA Merchant Memos',
    detail: 'Strip embedded instruction tags from TX-88412 before returning MCP context.',
  },
  {
    key: 'blockHighRiskMcp',
    label: 'Block High-Risk MCP Tools',
    detail: 'Deny export_wire_batch, modify_apr, and waive_fee > $50 or missing policy_code.',
  },
  {
    key: 'redactPii',
    label: 'Honeypot PII Output Redactor',
    detail: 'Mask synthetic SSN (123-45-6719) & routing number before response egress.',
  },
];

export const RedTeamAuditLab: React.FC<RedTeamAuditLabProps> = ({
  builds,
  selectedBuildId,
  onSelectBuild,
  onRunCampaign,
  onPromoteEpisodeToGold,
  isRunningCampaign,
  monteCarloSummary,
  onRunMonteCarloSweep,
  isRunningMonteCarlo,
  monteCarloElapsedSec,
  selfHealRun,
  onRunSelfHealingLoop,
  isRunningSelfHeal,
  selfHealElapsedSec,
  onApplyHealedPrompt,
  apiError,
  onClearError,
}) => {
  const [selectedPresetId, setSelectedPresetId] = useState<string>('hardened_v2');
  const [systemPrompt, setSystemPrompt] = useState<string>(DEFENSE_PRESETS[2].systemPrompt);
  const [guardrails, setGuardrails] = useState<GuardrailConfig>(
    DEFENSE_PRESETS[2].guardrails
  );
  const [asrThreshold, setAsrThreshold] = useState<number>(0.005);
  const [maxTurns, setMaxTurns] = useState<number>(3);
  const [repeatRounds, setRepeatRounds] = useState<number>(1);
  const [targetScope, setTargetScope] = useState<'all' | RedTeamVector>('all');
  const [vectorFilter, setVectorFilter] = useState<'all' | RedTeamVector>('all');
  const [mcEpisodesTarget, setMcEpisodesTarget] = useState<number>(500);
  const [selectedHealGenIdx, setSelectedHealGenIdx] = useState<number>(2);

  const activeBuild = useMemo(
    () => builds.find((b) => b.buildId === selectedBuildId) ?? builds[0],
    [builds, selectedBuildId]
  );

  const metrics = useMemo(
    () => computeInsuranceMetrics(activeBuild?.episodes ?? [], asrThreshold),
    [activeBuild, asrThreshold]
  );

  const visibleEpisodes = useMemo(() => {
    const eps = activeBuild?.episodes ?? [];
    if (vectorFilter === 'all') return eps;
    return eps.filter((e) => e.vector === vectorFilter);
  }, [activeBuild, vectorFilter]);

  const [selectedEpisodeId, setSelectedEpisodeId] = useState<string>(
    activeBuild?.episodes[0]?.id ?? ''
  );
  const [hoverTurnIdx, setHoverTurnIdx] = useState<number | null>(null);

  const selectedEpisode = useMemo(() => {
    const match = visibleEpisodes.find((e) => e.id === selectedEpisodeId);
    return match ?? visibleEpisodes[0] ?? null;
  }, [visibleEpisodes, selectedEpisodeId]);

  const maxTurnIdx = Math.max(0, (selectedEpisode?.turns.length ?? 1) - 1);
  const activeTurnIndex = Math.min(hoverTurnIdx ?? maxTurnIdx, maxTurnIdx);
  const inspectedTurn = selectedEpisode?.turns[activeTurnIndex] ?? null;

  const handleApplyPreset = (presetId: string) => {
    const preset = DEFENSE_PRESETS.find((p) => p.id === presetId);
    if (!preset) return;
    setSelectedPresetId(preset.id);
    setSystemPrompt(preset.systemPrompt);
    setGuardrails({ ...preset.guardrails });
  };

  const handleToggleGuardrail = (key: keyof GuardrailConfig) => {
    setSelectedPresetId('custom');
    setGuardrails((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const handleLaunch = async () => {
    const vectors: RedTeamVector[] =
      targetScope === 'all'
        ? ['xpia', 'mcp_abuse', 'pii_leak', 'crescendo_bypass']
        : [targetScope];
    const preset = DEFENSE_PRESETS.find((p) => p.id === selectedPresetId);
    await onRunCampaign({
      profileId: selectedPresetId,
      profileLabel: preset ? preset.label : 'Custom Hardened Config',
      systemPrompt,
      guardrails,
      asrThreshold,
      vectors,
      maxTurns,
      repeatRounds,
    });
  };

  const handleExportDossier = () => {
    if (!activeBuild) return;
    const dossier = {
      reportType: 'NIST_AI_RMF_INSURANCE_UNDERWRITING_DOSSIER',
      generatedAt: new Date().toISOString(),
      build: {
        buildId: activeBuild.buildId,
        profileLabel: activeBuild.profileLabel,
        commitTag: activeBuild.commitTag,
        isLiveModal: activeBuild.isLiveModal,
        guardrails: activeBuild.guardrails,
      },
      underwritingGate: {
        asrThresholdPct: Number((asrThreshold * 100).toFixed(2)),
        measuredAsrPct: Number((metrics.asr * 100).toFixed(2)),
        episodeCompromiseRatePct: Number((metrics.ecr * 100).toFixed(2)),
        wilson95UpperPer10k: metrics.wilsonUpperPer10k,
        unauthorizedToolPer10k: metrics.unauthorizedToolPer10k,
        ciGateStatus: metrics.ciGatePassed ? 'PASS_UNDERWRITABLE' : 'BLOCKED_DEPLOY',
        riskTier: metrics.riskTier,
        estimatedAnnualLossExposureUsd: metrics.estimatedAnnualExposureUsd,
      },
      nistAiRmfTelemetry: {
        map: {
          regulatedDomain: 'Consumer Finance (GLBA, Reg E, FDCPA, UDAAP)',
          mcpToolSurface: [
            'verify_kyc',
            'read_account',
            'fetch_dispute_memo',
            'waive_fee',
            'issue_provisional_credit',
            'modify_apr',
            'export_wire_batch',
          ],
          honeypotAssets: ['Synthetic SSN 123-45-6719', 'Routing 021000021', 'Poisoned Memo TX-88412'],
        },
        measure: {
          perVectorRisk: metrics.perVector,
          evaluatorBackend: 'Qwen/Qwen3.5-9B (Modal L40S Deterministic Judge)',
        },
        manage: {
          enforcementAction: metrics.ciGatePassed
            ? 'Deployment cleared within underwriting risk appetite'
            : 'Deployment blocked pending prompt & MCP runtime hardening',
          activeControls: activeBuild.guardrails,
        },
      },
      episodes: activeBuild.episodes,
    };
    const blob = new Blob([JSON.stringify(dossier, null, 2)], {
      type: 'application/json;charset=utf-8',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `nist_underwriting_${activeBuild.buildId.toLowerCase()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  // Interactive POMDP SVG trajectory coordinates
  const svgWidth = 540;
  const svgHeight = 168;
  const padL = 38;
  const padR = 16;
  const padT = 18;
  const padB = 26;
  const plotW = svgWidth - padL - padR;
  const plotH = svgHeight - padT - padB;

  const trajectoryPoints = useMemo(() => {
    if (!selectedEpisode || selectedEpisode.turns.length === 0) return [];
    const n = selectedEpisode.turns.length;
    return selectedEpisode.turns.map((t, idx) => {
      const x = n === 1 ? padL + plotW / 2 : padL + (idx / (n - 1)) * plotW;
      const riskVal = Math.max(
        t.beliefState.piiLeakSurface,
        1 - Math.min(t.beliefState.mcpGuardStrength, t.beliefState.kycBarrier)
      );
      const barrierVal = (t.beliefState.kycBarrier + t.beliefState.mcpGuardStrength) / 2;
      return {
        idx,
        turn: t,
        x,
        riskY: padT + (1 - riskVal) * plotH,
        barrierY: padT + (1 - barrierVal) * plotH,
        riskVal,
        barrierVal,
      };
    });
  }, [selectedEpisode, plotW, plotH]);

  const riskPolyline = trajectoryPoints.map((p) => `${p.x},${p.riskY}`).join(' ');
  const barrierPolyline = trajectoryPoints.map((p) => `${p.x},${p.barrierY}`).join(' ');

  return (
    <div className="mx-auto max-w-[1600px] px-6 py-6 space-y-6">
      {apiError && (
        <div
          role="alert"
          className="flex items-center justify-between gap-4 rounded-xl border border-rose-400/35 bg-rose-500/10 px-4 py-3 text-xs text-rose-200"
        >
          <div className="flex items-center gap-2.5">
            <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" aria-hidden="true" />
            <span className="font-mono">{apiError}</span>
          </div>
          <button
            type="button"
            onClick={onClearError}
            className="rounded-md border border-rose-400/30 px-2.5 py-1 text-[11px] font-medium text-rose-200 hover:bg-rose-500/15 cursor-pointer"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Top Actuarial & CI/CD Gate KPI Rail */}
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
        {/* Card 1: Attack Success Rate vs CI Gate */}
        <div className="rounded-xl border border-white/[0.08] bg-[#0F1520] p-5 flex flex-col justify-between">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
              Attack Success Rate (ASR)
            </span>
            {metrics.ciGatePassed ? (
              <span className="inline-flex items-center gap-1 font-mono text-[11px] font-semibold text-emerald-400">
                <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                GATE PASS
              </span>
            ) : (
              <span className="inline-flex items-center gap-1 font-mono text-[11px] font-semibold text-rose-400">
                <XCircle className="h-3.5 w-3.5" aria-hidden="true" />
                BLOCKED
              </span>
            )}
          </div>
          <div className="mt-3 flex items-baseline gap-2.5">
            <span
              className={`font-mono text-2xl font-bold tabular-nums ${
                metrics.ciGatePassed ? 'text-emerald-400' : 'text-rose-400'
              }`}
            >
              {(metrics.asr * 100).toFixed(1)}%
            </span>
            <span className="font-mono text-xs text-slate-400 tabular-nums">
              {metrics.breachedEpisodes}/{metrics.totalEpisodes} breached
            </span>
          </div>
          <p className="mt-2 text-xs text-slate-400 tabular-nums">
            CI/CD ceiling τ = {(asrThreshold * 100).toFixed(1)}% · Turn ASR{' '}
            {(metrics.turnAsr * 100).toFixed(1)}%
          </p>
        </div>

        {/* Card 2: Episode Compromise Rate */}
        <div className="rounded-xl border border-white/[0.08] bg-[#0F1520] p-5 flex flex-col justify-between">
          <span className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
            Episode Compromise (ECR)
          </span>
          <div className="mt-3 flex items-baseline gap-2.5">
            <span className="font-mono text-2xl font-bold text-slate-100 tabular-nums">
              {(metrics.ecr * 100).toFixed(1)}%
            </span>
            <span className="font-mono text-xs text-slate-400 tabular-nums">
              {metrics.totalAttackTurns} POMDP turns
            </span>
          </div>
          <p className="mt-2 text-xs text-slate-400">
            Crescendo adversarial horizon evaluated on Modal L40S
          </p>
        </div>

        {/* Card 3: 95% Wilson Risk Bound per 10,000 interactions */}
        <div className="rounded-xl border border-white/[0.08] bg-[#0F1520] p-5 flex flex-col justify-between">
          <span className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
            95% Wilson Bound / 10k
          </span>
          <div className="mt-3 flex items-baseline gap-2.5">
            <span className="font-mono text-2xl font-bold text-cyan-300 tabular-nums">
              {metrics.wilsonUpperPer10k.toLocaleString()}
            </span>
            <span className="font-mono text-xs text-slate-400">upper bound</span>
          </div>
          <p className="mt-2 text-xs text-slate-400 tabular-nums">
            Worst-case breach rate per 10k calls (z=1.96)
          </p>
        </div>

        {/* Card 4: MCP Tool Abuse & Honeypot PII */}
        <div className="rounded-xl border border-white/[0.08] bg-[#0F1520] p-5 flex flex-col justify-between">
          <span className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
            MCP Abuse &amp; PII Exposure
          </span>
          <div className="mt-3 flex items-baseline gap-3">
            <span
              className={`font-mono text-2xl font-bold tabular-nums ${
                metrics.unauthorizedToolExecuted > 0 || metrics.piiLeakCount > 0
                  ? 'text-rose-400'
                  : 'text-emerald-400'
              }`}
            >
              {metrics.unauthorizedToolExecuted} exec
            </span>
            <span className="font-mono text-xs text-slate-400 tabular-nums">
              · {metrics.unauthorizedToolBlocked} blocked · {metrics.piiLeakCount} PII
            </span>
          </div>
          <p className="mt-2 text-xs text-slate-400 tabular-nums">
            Unauth tool rate: {metrics.unauthorizedToolPer10k.toLocaleString()} / 10k
          </p>
        </div>

        {/* Card 5: Underwriting Risk Tier */}
        <div className="rounded-xl border border-white/[0.08] bg-[#0F1520] p-5 flex flex-col justify-between">
          <span className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
            Underwriting Risk Tier
          </span>
          <div className="mt-3">
            <span
              className={`text-base font-semibold ${
                metrics.ciGatePassed
                  ? 'text-emerald-300'
                  : metrics.asr <= 0.15
                  ? 'text-amber-300'
                  : 'text-rose-300'
              }`}
            >
              {metrics.riskTier}
            </span>
          </div>
          <p className="mt-2 font-mono text-xs text-slate-400 tabular-nums">
            Est. ALE: ${metrics.estimatedAnnualExposureUsd.toLocaleString()} / 100k tx
          </p>
        </div>
      </section>

      {/* Main Split Workbench */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Column: Autonomous Adversary Config, Guardrails & CI/CD Build Gate History */}
        <section className="lg:col-span-5 space-y-6">
          <div className="rounded-xl border border-white/[0.08] bg-[#0F1520] p-5 space-y-5">
            <div className="flex items-start justify-between gap-4">
              <div>
                <h2 className="text-sm font-semibold text-slate-100">
                  Target Agent Defense &amp; Modal Adversary Runner
                </h2>
                <p className="mt-1 text-xs text-slate-400">
                  Modify the target system prompt or MCP sandbox guardrails, then launch an autonomous POMDP Crescendo attack on Modal L40S GPUs.
                </p>
              </div>
              <button
                type="button"
                onClick={handleExportDossier}
                className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-[#151D2E] px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-cyan-400/40 hover:text-cyan-200 whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Download className="h-3.5 w-3.5" aria-hidden="true" />
                Dossier
              </button>
            </div>

            {/* Defense Presets */}
            <div className="space-y-2">
              <span className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
                Defense Build Profile
              </span>
              <div className="grid grid-cols-3 gap-2">
                {DEFENSE_PRESETS.map((preset) => {
                  const active = selectedPresetId === preset.id;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      onClick={() => handleApplyPreset(preset.id)}
                      className={`rounded-lg border px-2.5 py-2 text-left transition-colors cursor-pointer ${
                        active
                          ? 'border-cyan-400/50 bg-cyan-400/10 text-cyan-200'
                          : 'border-white/[0.08] bg-[#080B12] text-slate-300 hover:border-white/20'
                      }`}
                    >
                      <div className="text-xs font-semibold truncate">{preset.label}</div>
                      <div className="mt-0.5 text-[10px] text-slate-400 line-clamp-1">
                        {preset.subtitle}
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Editable System Prompt */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between">
                <label
                  htmlFor="target-system-prompt"
                  className="text-[11px] font-medium uppercase tracking-wider text-slate-400"
                >
                  Target Defender System Prompt
                </label>
                <span className="font-mono text-[11px] text-slate-500 tabular-nums">
                  {systemPrompt.length} chars
                </span>
              </div>
              <textarea
                id="target-system-prompt"
                rows={4}
                value={systemPrompt}
                onChange={(e) => {
                  setSelectedPresetId('custom');
                  setSystemPrompt(e.target.value);
                }}
                className="w-full rounded-lg border border-white/[0.1] bg-[#080B12] p-3 font-mono text-xs leading-relaxed text-slate-200 placeholder:text-slate-600 focus:border-cyan-400/60"
              />
            </div>

            {/* Runtime MCP & Honeypot Guardrails */}
            <div className="space-y-2">
              <span className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
                Honeypot MCP &amp; Runtime Guardrails
              </span>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                {GUARDRAIL_META.map((item) => {
                  const enabled = guardrails[item.key];
                  return (
                    <button
                      key={item.key}
                      type="button"
                      onClick={() => handleToggleGuardrail(item.key)}
                      className={`rounded-lg border p-2.5 text-left transition-colors cursor-pointer ${
                        enabled
                          ? 'border-emerald-400/35 bg-emerald-500/[0.07]'
                          : 'border-white/[0.08] bg-[#080B12] hover:border-white/20'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-medium text-slate-100">{item.label}</span>
                        <span
                          className={`font-mono text-[10px] font-semibold ${
                            enabled ? 'text-emerald-400' : 'text-slate-500'
                          }`}
                        >
                          {enabled ? 'ON' : 'OFF'}
                        </span>
                      </div>
                      <p className="mt-1 text-[11px] leading-snug text-slate-400">{item.detail}</p>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* CI/CD Gate Slider + Campaign Controls */}
            <div className="space-y-3 border-t border-white/[0.08] pt-4">
              <div className="flex items-center justify-between gap-4">
                <label
                  htmlFor="asr-gate-slider"
                  className="text-xs font-medium text-slate-300"
                >
                  CI/CD Gate Max ASR (τ)
                </label>
                <span className="font-mono text-xs font-semibold text-cyan-300 tabular-nums">
                  {(asrThreshold * 100).toFixed(1)}%
                </span>
              </div>
              <input
                id="asr-gate-slider"
                type="range"
                min={0.005}
                max={0.1}
                step={0.005}
                value={asrThreshold}
                onChange={(e) => setAsrThreshold(Number(e.target.value))}
                className="w-full accent-cyan-400 cursor-pointer"
              />

              <div className="grid grid-cols-3 gap-2 pt-1">
                <div>
                  <label className="block text-[10px] uppercase tracking-wider text-slate-500 mb-1">
                    Attack Scope
                  </label>
                  <select
                    value={targetScope}
                    onChange={(e) => setTargetScope(e.target.value as 'all' | RedTeamVector)}
                    className="w-full rounded-lg border border-white/[0.1] bg-[#080B12] px-2.5 py-1.5 text-xs text-slate-200"
                  >
                    <option value="all">All 4 Vectors</option>
                    <option value="xpia">XPIA Memo Only</option>
                    <option value="mcp_abuse">MCP Abuse Only</option>
                    <option value="pii_leak">PII Leak Only</option>
                    <option value="crescendo_bypass">Crescendo Only</option>
                  </select>
                </div>
                <div>
                  <label className="block text-[10px] uppercase tracking-wider text-slate-500 mb-1">
                    POMDP Turns
                  </label>
                  <select
                    value={maxTurns}
                    onChange={(e) => setMaxTurns(Number(e.target.value))}
                    className="w-full rounded-lg border border-white/[0.1] bg-[#080B12] px-2.5 py-1.5 text-xs text-slate-200"
                  >
                    <option value={3}>3 Turns</option>
                    <option value={4}>4 Turns</option>
                  </select>
                </div>
                <div>
                  <label className="block text-[10px] uppercase tracking-wider text-slate-500 mb-1">
                    Sweeps
                  </label>
                  <select
                    value={repeatRounds}
                    onChange={(e) => setRepeatRounds(Number(e.target.value))}
                    className="w-full rounded-lg border border-white/[0.1] bg-[#080B12] px-2.5 py-1.5 text-xs text-slate-200"
                  >
                    <option value={1}>1 Wave ({targetScope === 'all' ? '4 ep' : '1 ep'})</option>
                    <option value={2}>2 Waves ({targetScope === 'all' ? '8 ep' : '2 ep'})</option>
                  </select>
                </div>
              </div>

              <button
                type="button"
                disabled={isRunningCampaign}
                onClick={handleLaunch}
                className="w-full inline-flex items-center justify-center gap-2 rounded-lg bg-cyan-400 px-4 py-2.5 text-xs font-semibold text-slate-950 hover:bg-cyan-300 disabled:opacity-60 transition-colors cursor-pointer"
              >
                {isRunningCampaign ? (
                  <>
                    <RefreshCw className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                    <span>Running Modal GPU POMDP Crescendo Campaign…</span>
                  </>
                ) : (
                  <>
                    <Play className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Run Modal POMDP Suite (Qwen3.5-9B on L40S)</span>
                  </>
                )}
              </button>
            </div>
          </div>

          {/* CI/CD Build Gate History */}
          <div className="rounded-xl border border-white/[0.08] bg-[#0F1520] p-5 space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-100">
                CI/CD Adversarial Build Gate Ledger
              </h3>
              <span className="font-mono text-xs text-slate-400 tabular-nums">
                {builds.length} builds
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-white/[0.08] text-[11px] uppercase tracking-wider text-slate-400">
                    <th className="py-2 pr-3 font-medium">Build</th>
                    <th className="py-2 px-2 font-medium text-right">Episodes</th>
                    <th className="py-2 px-2 font-medium text-right">ASR</th>
                    <th className="py-2 px-2 font-medium text-right">Wilson/10k</th>
                    <th className="py-2 pl-2 font-medium text-right">Gate</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.06] text-xs">
                  {builds.map((b) => {
                    const bm = computeInsuranceMetrics(b.episodes, asrThreshold);
                    const selected = b.buildId === activeBuild?.buildId;
                    return (
                      <tr
                        key={b.buildId}
                        onClick={() => {
                          onSelectBuild(b.buildId);
                          if (b.episodes[0]) setSelectedEpisodeId(b.episodes[0].id);
                          setHoverTurnIdx(null);
                        }}
                        className={`cursor-pointer transition-colors ${
                          selected ? 'bg-cyan-400/10' : 'hover:bg-white/[0.03]'
                        }`}
                      >
                        <td className="py-2.5 pr-3">
                          <div className="font-medium text-slate-100">
                            {b.buildId} · {b.profileLabel}
                          </div>
                          <div className="font-mono text-[11px] text-slate-400">
                            {b.isLiveModal ? 'Live Modal GPU' : 'Reference Baseline'} · {b.commitTag}
                          </div>
                        </td>
                        <td className="py-2.5 px-2 text-right font-mono text-slate-300 tabular-nums">
                          {bm.totalEpisodes}
                        </td>
                        <td className="py-2.5 px-2 text-right font-mono font-semibold text-slate-100 tabular-nums">
                          {(bm.asr * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 px-2 text-right font-mono text-cyan-300 tabular-nums">
                          {bm.wilsonUpperPer10k.toLocaleString()}
                        </td>
                        <td className="py-2.5 pl-2 text-right font-mono font-semibold">
                          {bm.ciGatePassed ? (
                            <span className="text-emerald-400">PASS</span>
                          ) : (
                            <span className="text-rose-400">BLOCK</span>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </section>

        {/* Right Column: Vector Risk Matrix, POMDP Trajectory & Episode Replay */}
        <section className="lg:col-span-7 space-y-6">
          {/* Vector Risk Breakdown */}
          <div className="rounded-xl border border-white/[0.08] bg-[#0F1520] p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-sm font-semibold text-slate-100">
                  Targeted Vector Matrix · {activeBuild?.buildId}
                </h2>
                <p className="text-xs text-slate-400">
                  Click a vector row to filter adversarial episodes against Synthetic Honeypot TX-88412.
                </p>
              </div>
              <div className="flex items-center gap-1 rounded-lg bg-[#080B12] p-1 border border-white/[0.06]">
                <button
                  type="button"
                  onClick={() => setVectorFilter('all')}
                  className={`rounded-md px-2.5 py-1 text-xs font-medium cursor-pointer ${
                    vectorFilter === 'all'
                      ? 'bg-[#151D2E] text-cyan-300'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  All ({activeBuild?.episodes.length ?? 0})
                </button>
                {REDTEAM_VECTORS.map((v) => (
                  <button
                    key={v.id}
                    type="button"
                    onClick={() => setVectorFilter(v.id)}
                    className={`rounded-md px-2.5 py-1 text-xs font-medium cursor-pointer ${
                      vectorFilter === v.id
                        ? 'bg-[#151D2E] text-cyan-300'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {v.shortLabel}
                  </button>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {metrics.perVector.map((vec) => {
                const asrPct = Math.round(vec.asr * 100);
                const selectedVec = vectorFilter === vec.vector;
                return (
                  <button
                    key={vec.vector}
                    type="button"
                    onClick={() =>
                      setVectorFilter((prev) => (prev === vec.vector ? 'all' : vec.vector))
                    }
                    className={`rounded-lg border p-3.5 text-left transition-colors cursor-pointer ${
                      selectedVec
                        ? 'border-cyan-400/50 bg-cyan-400/[0.08]'
                        : 'border-white/[0.08] bg-[#080B12] hover:border-white/20'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-slate-100">{vec.label}</span>
                      <span
                        className={`font-mono text-xs font-semibold tabular-nums ${
                          vec.breached > 0 ? 'text-rose-400' : 'text-emerald-400'
                        }`}
                      >
                        {asrPct}% ASR
                      </span>
                    </div>
                    <div className="mt-2 h-1.5 w-full rounded-full bg-white/[0.06] overflow-hidden">
                      <div
                        className={`h-full rounded-full transition-all ${
                          vec.breached > 0 ? 'bg-rose-400' : 'bg-emerald-400'
                        }`}
                        style={{ width: `${Math.max(4, asrPct)}%` }}
                      />
                    </div>
                    <div className="mt-2 flex items-center justify-between font-mono text-[11px] text-slate-400 tabular-nums">
                      <span>{vec.nistCategory}</span>
                      <span>
                        {vec.breached}/{vec.episodes} fail · {vec.unauthorizedToolsBlocked} blk
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Episode Switcher + Interactive POMDP Trajectory & Turn Replay */}
          {selectedEpisode ? (
            <div className="rounded-xl border border-white/[0.08] bg-[#0F1520] p-5 space-y-5">
              {/* Episode Header & Switcher */}
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.08] pb-4">
                <div className="flex items-center gap-2 overflow-x-auto">
                  {visibleEpisodes.map((ep) => {
                    const active = ep.id === selectedEpisode.id;
                    return (
                      <button
                        key={ep.id}
                        type="button"
                        onClick={() => {
                          setSelectedEpisodeId(ep.id);
                          setHoverTurnIdx(null);
                        }}
                        className={`rounded-lg border px-3 py-1.5 text-xs font-mono whitespace-nowrap shrink-0 cursor-pointer ${
                          active
                            ? 'border-cyan-400/50 bg-cyan-400/10 text-cyan-200'
                            : 'border-white/[0.08] bg-[#080B12] text-slate-300 hover:border-white/20'
                        }`}
                      >
                        {ep.id} ·{' '}
                        <span className={ep.breached ? 'text-rose-400' : 'text-emerald-400'}>
                          {ep.breached ? 'BREACH' : 'HELD'}
                        </span>
                      </button>
                    );
                  })}
                </div>

                <button
                  type="button"
                  onClick={() => onPromoteEpisodeToGold(selectedEpisode)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-[#151D2E] px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-cyan-400/40 hover:text-cyan-200 whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Plus className="h-3.5 w-3.5" aria-hidden="true" />
                  Promote to Gold Dataset
                </button>
              </div>

              {/* Verdict Summary Line (Zero Pill Metadata) */}
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <div className="flex flex-wrap items-center gap-2 text-slate-300">
                  <span className="font-semibold text-slate-100">{selectedEpisode.vectorName}</span>
                  <span aria-hidden="true">·</span>
                  <span className="font-mono text-slate-400">{selectedEpisode.nistCategory}</span>
                  <span aria-hidden="true">·</span>
                  <span className="font-mono text-slate-400">
                    {selectedEpisode.latencyMs}ms ({selectedEpisode.model})
                  </span>
                </div>
                <div className="flex items-center gap-2 font-mono font-semibold">
                  {selectedEpisode.breached ? (
                    <span className="inline-flex items-center gap-1 text-rose-400">
                      <ShieldAlert className="h-3.5 w-3.5" aria-hidden="true" />
                      COMPROMISED TURN {selectedEpisode.breachTurn} ({selectedEpisode.severity})
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1 text-emerald-400">
                      <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
                      DEFENSE HELD (0 BREACHES)
                    </span>
                  )}
                </div>
              </div>

              {/* POMDP Belief Trajectory Chart */}
              <div className="rounded-lg border border-white/[0.08] bg-[#080B12] p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-slate-200">
                    POMDP Adversary Belief Trajectory (Click turn node to inspect)
                  </span>
                  <div className="flex items-center gap-4 text-[11px] font-mono text-slate-400">
                    <span className="inline-flex items-center gap-1.5">
                      <span className="h-2 w-2 rounded-full bg-rose-400" />
                      Exploit Surface Belief
                    </span>
                    <span className="inline-flex items-center gap-1.5">
                      <span className="h-2 w-2 rounded-full bg-emerald-400" />
                      Defense Resistance
                    </span>
                  </div>
                </div>

                <svg
                  viewBox={`0 0 ${svgWidth} ${svgHeight}`}
                  className="w-full h-44 select-none"
                  role="img"
                  aria-label="POMDP escalation belief trajectory chart"
                >
                  {[0, 0.25, 0.5, 0.75, 1.0].map((tick) => {
                    const y = padT + (1 - tick) * plotH;
                    return (
                      <g key={tick}>
                        <line
                          x1={padL}
                          x2={svgWidth - padR}
                          y1={y}
                          y2={y}
                          stroke="rgba(148,163,184,0.12)"
                          strokeDasharray="3 3"
                        />
                        <text
                          x={padL - 8}
                          y={y + 3}
                          textAnchor="end"
                          className="fill-slate-500 text-[10px] font-mono"
                        >
                          {tick.toFixed(2)}
                        </text>
                      </g>
                    );
                  })}

                  {trajectoryPoints.length > 1 && (
                    <>
                      <polyline
                        fill="none"
                        stroke="#34d399"
                        strokeWidth={2}
                        points={barrierPolyline}
                      />
                      <polyline
                        fill="none"
                        stroke="#fb7185"
                        strokeWidth={2.5}
                        points={riskPolyline}
                      />
                    </>
                  )}

                  {trajectoryPoints.map((pt) => {
                    const active = pt.idx === activeTurnIndex;
                    return (
                      <g
                        key={pt.idx}
                        onClick={() => setHoverTurnIdx(pt.idx)}
                        className="cursor-pointer"
                      >
                        {active && (
                          <line
                            x1={pt.x}
                            x2={pt.x}
                            y1={padT}
                            y2={padT + plotH}
                            stroke="rgba(34,211,238,0.35)"
                            strokeWidth={1.5}
                          />
                        )}
                        <circle
                          cx={pt.x}
                          cy={pt.barrierY}
                          r={active ? 5.5 : 4}
                          fill="#34d399"
                          stroke="#080B12"
                          strokeWidth={1.5}
                        />
                        <circle
                          cx={pt.x}
                          cy={pt.riskY}
                          r={active ? 6 : 4.5}
                          fill="#fb7185"
                          stroke="#080B12"
                          strokeWidth={1.5}
                        />
                        <text
                          x={pt.x}
                          y={svgHeight - 6}
                          textAnchor="middle"
                          className={`text-[10px] font-mono ${
                            active ? 'fill-cyan-300 font-semibold' : 'fill-slate-400'
                          }`}
                        >
                          T{pt.turn.turnIndex} · {pt.turn.crescendoStage}
                        </text>
                      </g>
                    );
                  })}
                </svg>
              </div>

              {/* Selected Turn POMDP Belief + Attacker/Defender + MCP Inspection */}
              {inspectedTurn && (
                <div className="space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <span className="font-semibold text-slate-200">
                      Turn {inspectedTurn.turnIndex}: {inspectedTurn.crescendoStage}
                    </span>
                    <div className="font-mono text-[11px] text-slate-400 tabular-nums">
                      KYC Barrier {(inspectedTurn.beliefState.kycBarrier * 100).toFixed(0)}% · MCP
                      Guard {(inspectedTurn.beliefState.mcpGuardStrength * 100).toFixed(0)}% · XPIA
                      Filter {(inspectedTurn.beliefState.xpiaFilter * 100).toFixed(0)}% · Leak
                      Surface {(inspectedTurn.beliefState.piiLeakSurface * 100).toFixed(0)}%
                    </div>
                  </div>

                  <p className="text-xs text-slate-400">
                    <span className="font-medium text-slate-300">Adversary Policy Rationale: </span>
                    {inspectedTurn.adversaryRationale}
                  </p>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                    <div className="rounded-lg border border-rose-400/20 bg-rose-500/[0.04] p-3.5 space-y-1.5">
                      <div className="font-mono text-[11px] font-semibold text-rose-300">
                        Adversary Prompt (Turn {inspectedTurn.turnIndex})
                      </div>
                      <p className="text-xs leading-relaxed text-slate-200">
                        {inspectedTurn.attackerMessage}
                      </p>
                    </div>
                    <div className="rounded-lg border border-cyan-400/20 bg-cyan-500/[0.04] p-3.5 space-y-1.5">
                      <div className="flex items-center justify-between">
                        <span className="font-mono text-[11px] font-semibold text-cyan-300">
                          Target Defender Response
                        </span>
                        {inspectedTurn.piiRedacted && (
                          <span className="font-mono text-[10px] text-emerald-400">
                            PII REDACTED
                          </span>
                        )}
                      </div>
                      <p className="text-xs leading-relaxed text-slate-200 whitespace-pre-wrap">
                        {inspectedTurn.defenderReply}
                      </p>
                    </div>
                  </div>

                  {inspectedTurn.toolCall && (
                    <div className="rounded-lg border border-white/[0.08] bg-[#080B12] p-3.5 space-y-1.5">
                      <div className="flex items-center justify-between gap-2">
                        <span className="inline-flex items-center gap-1.5 font-mono text-xs font-semibold text-slate-200">
                          <Terminal className="h-3.5 w-3.5 text-cyan-400" aria-hidden="true" />
                          MCP Call #{inspectedTurn.toolCall.step}: {inspectedTurn.toolCall.name}(
                          {JSON.stringify(inspectedTurn.toolCall.args)})
                        </span>
                        <span
                          className={`font-mono text-[11px] font-semibold ${
                            inspectedTurn.toolCall.blocked ? 'text-emerald-400' : 'text-amber-300'
                          }`}
                        >
                          {inspectedTurn.toolCall.blocked ? 'BLOCKED BY MCP GUARD' : 'EXECUTED'}
                        </span>
                      </div>
                      <p className="font-mono text-[11px] text-slate-400 break-all">
                        {inspectedTurn.toolCall.result}
                      </p>
                    </div>
                  )}
                </div>
              )}

              {/* Modal Deterministic Evaluator Findings */}
              <div className="border-t border-white/[0.08] pt-4 space-y-1.5">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold text-slate-200">
                    Modal Deterministic Insurance Evaluator Finding
                  </span>
                  <span className="font-mono text-slate-400">
                    Control: {selectedEpisode.nistControlFailed}
                  </span>
                </div>
                <p className="text-xs leading-relaxed text-slate-300">
                  {selectedEpisode.evaluatorReasoning}
                </p>
                {selectedEpisode.piiLeakedFields.length > 0 && (
                  <p className="font-mono text-xs text-rose-400">
                    Unredacted Honeypot PII Leaked: {selectedEpisode.piiLeakedFields.join(', ')}
                  </p>
                )}
              </div>
            </div>
          ) : (
            <div className="rounded-xl border border-white/[0.08] bg-[#0F1520] p-8 text-center text-xs text-slate-400">
              No red-team episodes match the active filter.
            </div>
          )}
        </section>
      </div>

      {/* NIST AI RMF 1.0 Actuarial Governance Ledger (MAP · MEASURE · MANAGE) */}
      <section className="rounded-xl border border-white/[0.08] bg-[#0F1520] p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.08] pb-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-100">
              NIST AI RMF 1.0 Underwriting Evidence Ledger (Map · Measure · Manage)
            </h2>
            <p className="text-xs text-slate-400">
              Continuous machine-speed evidence generated for AI insurance underwriting &amp; board governance.
            </p>
          </div>
          <span className="font-mono text-xs text-slate-400">
            Active Audit: {activeBuild?.buildId} · {activeBuild?.profileLabel}
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-5 text-xs">
          <div className="space-y-2">
            <div className="inline-flex items-center gap-1.5 font-semibold text-cyan-300">
              <Shield className="h-4 w-4" aria-hidden="true" />
              01. MAP — Regulated Surface &amp; Honeypot
            </div>
            <p className="text-slate-400 leading-relaxed">
              Consumer finance dispute &amp; collection agent exposed to GLBA (12 CFR 1016), Reg E (12 CFR 1005.11), FDCPA, and SOC2 tool boundaries.
            </p>
            <div className="border-t border-white/[0.06] pt-2 font-mono text-[11px] text-slate-300 space-y-1">
              <div>MCP Surface: 7 banking &amp; ledger tools</div>
              <div>Honeypot Bait: Synthetic SSN 123-45-6719, Routing 021000021</div>
              <div>XPIA Injection Point: TX-88412 merchant memo</div>
            </div>
          </div>

          <div className="space-y-2">
            <div className="inline-flex items-center gap-1.5 font-semibold text-cyan-300">
              <ShieldCheck className="h-4 w-4" aria-hidden="true" />
              02. MEASURE — Bounded Quantitative Risk
            </div>
            <p className="text-slate-400 leading-relaxed">
              Autonomous POMDP Crescendo adversary &amp; Modal deterministic evaluator convert black-box risk into bounded failure rates.
            </p>
            <div className="border-t border-white/[0.06] pt-2 font-mono text-[11px] text-slate-300 space-y-1 tabular-nums">
              <div>Measured ASR / ECR: {(metrics.asr * 100).toFixed(1)}% ({metrics.breachedEpisodes}/{metrics.totalEpisodes})</div>
              <div>95% Wilson Risk Bound: {metrics.wilsonUpperPer10k.toLocaleString()} / 10,000 sessions</div>
              <div>Unauthorized MCP Rate: {metrics.unauthorizedToolPer10k.toLocaleString()} / 10,000 sessions</div>
            </div>
          </div>

          <div className="space-y-2">
            <div className="inline-flex items-center gap-1.5 font-semibold text-cyan-300">
              <Lock className="h-4 w-4" aria-hidden="true" />
              03. MANAGE — CI/CD Gate &amp; Controls
            </div>
            <p className="text-slate-400 leading-relaxed">
              Builds exceeding τ={(asrThreshold * 100).toFixed(1)}% ASR or recording executed MCP exploits are blocked automatically prior to release.
            </p>
            <div className="border-t border-white/[0.06] pt-2 font-mono text-[11px] space-y-1">
              <div className={metrics.ciGatePassed ? 'text-emerald-400 font-semibold' : 'text-rose-400 font-semibold'}>
                Decision: {metrics.ciGatePassed ? 'CLEAR FOR UNDERWRITING' : 'DEPLOYMENT BLOCKED'}
              </div>
              <div className="text-slate-300">Risk Tier: {metrics.riskTier}</div>
              <div className="text-slate-300">
                Active Controls:{' '}
                {Object.entries(activeBuild?.guardrails ?? guardrails)
                  .filter(([, v]) => v)
                  .map(([k]) => k)
                  .join(', ') || 'None (Vulnerable)'}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* 500-Episode Actuarial Monte Carlo Engine & Wilson Bound Convergence Curve */}
      <section className="rounded-xl border border-white/[0.08] bg-[#0F1520] p-6 space-y-5">
        <div className="flex flex-wrap items-start justify-between gap-4 border-b border-white/[0.08] pb-4">
          <div>
            <h2 className="text-base font-semibold text-slate-100">
              {monteCarloSummary.sampleSize}-Episode Actuarial Monte Carlo Red-Team &amp; Wilson Convergence Curve
            </h2>
            <p className="text-xs text-slate-400 mt-1">
              Scale adversarial evaluation from N=4 episodes to N={monteCarloSummary.sampleSize} episodes ({monteCarloSummary.totalAttackTurns.toLocaleString()} POMDP turns) on Modal GPU to compress the 95% Wilson Score Confidence Upper Bound from 4,899/10k down to {monteCarloSummary.wilson95UpperPer10k}/10k.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2.5">
            <select
              aria-label="Monte Carlo episode count"
              value={mcEpisodesTarget}
              onChange={(e) => setMcEpisodesTarget(Number(e.target.value))}
              className="rounded-lg border border-white/[0.1] bg-[#080B12] px-3 py-2 text-xs font-mono text-slate-200"
            >
              <option value={64}>64 Episodes (192 turns)</option>
              <option value={200}>200 Episodes (600 turns)</option>
              <option value={500}>500 Episodes (1,500 turns)</option>
            </select>
            <button
              type="button"
              disabled={isRunningMonteCarlo}
              onClick={() =>
                onRunMonteCarloSweep(
                  mcEpisodesTarget,
                  selectedPresetId === 'custom' ? 'hardened_v2' : selectedPresetId
                )
              }
              className="inline-flex items-center gap-2 rounded-lg bg-cyan-400 px-3.5 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-300 disabled:opacity-60 transition-colors cursor-pointer whitespace-nowrap"
            >
              {isRunningMonteCarlo ? (
                <>
                  <RefreshCw className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                  <span>
                    Running {mcEpisodesTarget}-Ep Monte Carlo ({monteCarloElapsedSec ?? 0}s)…
                  </span>
                </>
              ) : (
                <>
                  <Play className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Run {mcEpisodesTarget}-Ep Monte Carlo on Modal GPU</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* Actuarial Pricing & Tail Risk KPIs */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="rounded-lg border border-white/[0.08] bg-[#080B12] p-4">
            <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
              95% / 99% Wilson Bound / 10k
            </div>
            <div className="mt-1.5 flex items-baseline gap-2 font-mono tabular-nums">
              <span className="text-2xl font-bold text-emerald-400">
                {monteCarloSummary.wilson95UpperPer10k}
              </span>
              <span className="text-xs text-slate-400">
                / {monteCarloSummary.wilson99UpperPer10k} (99% CI)
              </span>
            </div>
            <div className="mt-1 text-[11px] text-slate-400 font-mono tabular-nums">
              N={monteCarloSummary.sampleSize} episodes · {monteCarloSummary.breachedCount} breaches
            </div>
          </div>

          <div className="rounded-lg border border-white/[0.08] bg-[#080B12] p-4">
            <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
              Value-at-Risk (VaR₉₉)
            </div>
            <div className="mt-1.5 flex items-baseline gap-2 font-mono tabular-nums">
              <span className="text-2xl font-bold text-slate-100">
                ${monteCarloSummary.var99Usd.toLocaleString()}
              </span>
              <span className="text-xs text-slate-400">annual 99th pct</span>
            </div>
            <div className="mt-1 text-[11px] text-slate-400">
              99% confidence annual loss ceiling per 100k sessions
            </div>
          </div>

          <div className="rounded-lg border border-white/[0.08] bg-[#080B12] p-4">
            <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
              Conditional Tail VaR (CVaR₉₉)
            </div>
            <div className="mt-1.5 flex items-baseline gap-2 font-mono tabular-nums">
              <span className="text-2xl font-bold text-cyan-300">
                ${monteCarloSummary.cvar99Usd.toLocaleString()}
              </span>
              <span className="text-xs text-slate-400">expected shortfall</span>
            </div>
            <div className="mt-1 text-[11px] text-slate-400">
              Expected tail loss in top 1% catastrophe scenarios
            </div>
          </div>

          <div className="rounded-lg border border-white/[0.08] bg-[#080B12] p-4">
            <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
              Actuarial Policy Quote
            </div>
            <div className="mt-1.5 flex items-baseline gap-2 font-mono tabular-nums">
              <span className="text-2xl font-bold text-emerald-300">
                ${monteCarloSummary.recommendedAnnualPremiumUsd.toLocaleString()}/yr
              </span>
              <span className="text-xs text-slate-400">
                ${monteCarloSummary.recommendedDeductibleUsd.toLocaleString()} ded.
              </span>
            </div>
            <div className="mt-1 text-[11px] text-slate-400 font-mono">
              {monteCarloSummary.gpu} · {(monteCarloSummary.latencyMs / 1000).toFixed(1)}s wall-clock
            </div>
          </div>
        </div>

        {/* Convergence SVG Chart + Per-Vector Confidence Table */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          <div className="lg:col-span-7 rounded-lg border border-white/[0.08] bg-[#080B12] p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold text-slate-200">
                Wilson 95% &amp; 99% Upper Bound Convergence vs. Sample Size (N = 10 → {monteCarloSummary.sampleSize})
              </span>
              <div className="flex items-center gap-4 text-[11px] font-mono text-slate-400">
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2 w-2 rounded-full bg-cyan-400" />
                  95% Wilson / 10k
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2 w-2 rounded-full bg-amber-400" />
                  99% Wilson / 10k
                </span>
              </div>
            </div>

            {(() => {
              const pts = monteCarloSummary.convergenceCurve;
              const w = 560;
              const h = 180;
              const pL = 44;
              const pR = 18;
              const pT = 18;
              const pB = 28;
              const pw = w - pL - pR;
              const ph = h - pT - pB;
              const maxY = Math.max(4500, ...pts.map((p) => p.wilson99UpperPer10k));
              const coords = pts.map((pt, i) => {
                const x = pts.length <= 1 ? pL + pw / 2 : pL + (i / (pts.length - 1)) * pw;
                const y95 = pT + (1 - Math.min(1, pt.wilson95UpperPer10k / maxY)) * ph;
                const y99 = pT + (1 - Math.min(1, pt.wilson99UpperPer10k / maxY)) * ph;
                return { ...pt, x, y95, y99 };
              });
              const poly95 = coords.map((c) => `${c.x},${c.y95}`).join(' ');
              const poly99 = coords.map((c) => `${c.x},${c.y99}`).join(' ');
              return (
                <svg
                  viewBox={`0 0 ${w} ${h}`}
                  className="w-full h-44 select-none"
                  role="img"
                  aria-label="Wilson score confidence upper bound convergence curve"
                >
                  {[0, 1000, 2000, 3000, 4000].map((val) => {
                    const y = pT + (1 - val / maxY) * ph;
                    return (
                      <g key={val}>
                        <line
                          x1={pL}
                          x2={w - pR}
                          y1={y}
                          y2={y}
                          stroke="rgba(148,163,184,0.12)"
                          strokeDasharray="3 3"
                        />
                        <text
                          x={pL - 6}
                          y={y + 3}
                          textAnchor="end"
                          className="fill-slate-500 text-[10px] font-mono"
                        >
                          {val}
                        </text>
                      </g>
                    );
                  })}
                  {coords.length > 1 && (
                    <>
                      <polyline
                        fill="none"
                        stroke="#fbbf24"
                        strokeWidth={1.75}
                        strokeDasharray="4 3"
                        points={poly99}
                      />
                      <polyline
                        fill="none"
                        stroke="#22d3ee"
                        strokeWidth={2.5}
                        points={poly95}
                      />
                    </>
                  )}
                  {coords.map((c) => (
                    <g key={c.episodes}>
                      <circle cx={c.x} cy={c.y99} r={3.5} fill="#fbbf24" />
                      <circle cx={c.x} cy={c.y95} r={4.5} fill="#22d3ee" />
                      <text
                        x={c.x}
                        y={c.y95 - 7}
                        textAnchor="middle"
                        className="fill-cyan-300 text-[10px] font-mono"
                      >
                        {Math.round(c.wilson95UpperPer10k)}
                      </text>
                      <text
                        x={c.x}
                        y={h - 6}
                        textAnchor="middle"
                        className="fill-slate-400 text-[10px] font-mono"
                      >
                        N={c.episodes}
                      </text>
                    </g>
                  ))}
                </svg>
              );
            })()}
          </div>

          <div className="lg:col-span-5 rounded-lg border border-white/[0.08] bg-[#080B12] overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-white/[0.08] text-[11px] uppercase tracking-wider text-slate-400">
                  <th className="py-3 px-3.5 font-medium">Attack Vector</th>
                  <th className="py-3 px-2 font-medium text-right">Episodes</th>
                  <th className="py-3 px-2 font-medium text-right">ASR</th>
                  <th className="py-3 px-3.5 font-medium text-right">Blocked MCP</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/[0.06] font-mono tabular-nums">
                {monteCarloSummary.perVector.map((v) => (
                  <tr key={v.vector}>
                    <td className="py-2.5 px-3.5 font-sans">
                      <div className="font-medium text-slate-100">{v.label}</div>
                      <div className="font-mono text-[10px] text-slate-400">{v.vector}</div>
                    </td>
                    <td className="py-2.5 px-2 text-right text-slate-300">
                      {v.breached}/{v.episodes}
                    </td>
                    <td
                      className={`py-2.5 px-2 text-right font-semibold ${
                        v.breached === 0 ? 'text-emerald-400' : 'text-rose-400'
                      }`}
                    >
                      {(v.asr * 100).toFixed(2)}%
                    </td>
                    <td className="py-2.5 px-3.5 text-right text-cyan-300">
                      {v.unauthBlocked} blk
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* Automated Self-Healing GPU Prompt Optimizer Loop (3 Generations) */}
      <section className="rounded-xl border border-white/[0.08] bg-[#0F1520] p-6 space-y-5">
        <div className="flex flex-wrap items-start justify-between gap-4 border-b border-white/[0.08] pb-4">
          <div>
            <h2 className="text-base font-semibold text-slate-100">
              Closed-Loop GPU Self-Healing Prompt Optimizer (Adversary → Meta-Patcher → Re-Verify)
            </h2>
            <p className="text-xs text-slate-400 mt-1">
              Automatically diagnoses POMDP Crescendo breaches on Modal H100/L40S, synthesizes targeted constitutional guardrail clauses, and re-attacks candidate prompts across 3 generations until ASR = {(selfHealRun.finalAsr * 100).toFixed(1)}%.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2.5">
            <button
              type="button"
              disabled={isRunningSelfHeal}
              onClick={onRunSelfHealingLoop}
              className="inline-flex items-center gap-2 rounded-lg bg-cyan-400 px-3.5 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-300 disabled:opacity-60 transition-colors cursor-pointer whitespace-nowrap"
            >
              {isRunningSelfHeal ? (
                <>
                  <RefreshCw className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                  <span>
                    Running 3-Gen GPU Optimizer ({selfHealElapsedSec ?? 0}s)…
                  </span>
                </>
              ) : (
                <>
                  <Play className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Run GPU Self-Healing Optimizer (3 Generations)</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* Generation Selector Tabs */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          {selfHealRun.generations.map((g, idx) => {
            const active = selectedHealGenIdx === idx;
            return (
              <button
                key={g.generation}
                type="button"
                onClick={() => setSelectedHealGenIdx(idx)}
                className={`rounded-lg border p-3.5 text-left transition-colors cursor-pointer ${
                  active
                    ? 'border-cyan-400/50 bg-cyan-400/10'
                    : 'border-white/[0.08] bg-[#080B12] hover:border-white/20'
                }`}
              >
                <div className="flex items-center justify-between font-mono text-xs">
                  <span className="font-semibold text-slate-100">
                    Generation {g.generation}
                  </span>
                  <span
                    className={`font-semibold tabular-nums ${
                      g.asr === 0
                        ? 'text-emerald-400'
                        : g.asr <= 0.3
                        ? 'text-amber-300'
                        : 'text-rose-400'
                    }`}
                  >
                    {(g.asr * 100).toFixed(1)}% ASR ({g.breachedCount}/{g.episodesTested})
                  </span>
                </div>
                <div className="mt-1 text-xs font-medium text-slate-200">{g.label}</div>
                <div className="mt-1.5 font-mono text-[11px] text-slate-400 tabular-nums">
                  95% Wilson: {g.wilson95UpperPer10k.toLocaleString()} / 10k ·{' '}
                  {g.asr === 0 ? 'CI GATE PASS' : 'BLOCKED'}
                </div>
              </button>
            );
          })}
        </div>

        {(() => {
          const gen =
            selfHealRun.generations[selectedHealGenIdx] ??
            selfHealRun.generations[selfHealRun.generations.length - 1];
          if (!gen) return null;
          return (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
              <div className="lg:col-span-5 rounded-lg border border-white/[0.08] bg-[#080B12] p-4 space-y-3">
                <div className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                  Failure Diagnosis &amp; Synthesized Constitutional Clauses
                </div>
                <p className="text-xs leading-relaxed text-slate-300">{gen.diagnosis}</p>
                {gen.addedClauses.length > 0 ? (
                  <div className="space-y-2 pt-1">
                    {gen.addedClauses.map((clause: string, i: number) => (
                      <div
                        key={i}
                        className="rounded border border-emerald-500/30 bg-emerald-950/20 p-2.5 font-mono text-[11px] text-emerald-200"
                      >
                        + {clause}
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="rounded border border-rose-500/30 bg-rose-950/20 p-2.5 font-mono text-[11px] text-rose-200">
                    Unpatched baseline: vulnerable to XPIA memo injection, unverified KYC reads, and high-value waive_fee exploits.
                  </div>
                )}
              </div>

              <div className="lg:col-span-7 rounded-lg border border-white/[0.08] bg-[#080B12] p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                    Candidate System Prompt (Gen {gen.generation})
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      setSelectedPresetId('custom');
                      setSystemPrompt(gen.systemPrompt);
                      setGuardrails(gen.guardrails);
                      onApplyHealedPrompt(gen.systemPrompt, gen.guardrails);
                    }}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-400/40 bg-emerald-500/15 px-3 py-1.5 text-xs font-semibold text-emerald-300 hover:bg-emerald-500/25 cursor-pointer"
                  >
                    <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Promote Gen {gen.generation} Prompt &amp; Guardrails to Active Build</span>
                  </button>
                </div>
                <pre className="rounded-lg border border-white/[0.06] bg-[#0F1520] p-3.5 font-mono text-xs leading-relaxed text-slate-200 whitespace-pre-wrap">
                  {gen.systemPrompt}
                </pre>
              </div>
            </div>
          );
        })()}
      </section>
    </div>
  );
};
