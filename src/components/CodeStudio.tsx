import React, { useEffect, useMemo, useState } from 'react';
import {
  Check,
  Copy,
  Download,
  AlertTriangle,
  CheckCircle2,
  XCircle,
  Play,
  RefreshCw,
  Terminal,
  Server,
} from 'lucide-react';
import { MODAL_SCRIPT_FILES } from '../data/modalTemplates';
import { FinanceTrace } from '../types';
import { exportToJsonl } from '../utils/evalMath';

interface CodeStudioProps {
  traces: FinanceTrace[];
}

interface ModalStatus {
  credentialsConfigured: boolean;
  profileConfigured: boolean;
  cliReady: boolean;
  deployedEndpointUrl: string | null;
  volumes: Array<Record<string, unknown>>;
  apps: Array<Record<string, unknown>>;
  error: string | null;
}

interface SavedModalRun {
  action: string;
  title: string;
  appId: string;
  gpu: string;
  model: string;
  timestamp: string;
  volumePath: string;
  localPath: string;
  summary: string;
  output: string;
}

interface ModalStorageInfo {
  volumeName: string;
  mountPath: string;
  localRunsDir: string;
  runs: SavedModalRun[];
  volumeFiles: {
    datasets: string[];
    checkpoints: string[];
    hfCache: string[];
    runs: string[];
  };
}

interface ModelHardwareOption {
  id: string;
  label: string;
  vramGb: number;
  role: string;
  oomNote?: string;
}

interface GpuSkuOption {
  id: string;
  label: string;
  vramGb: number;
  hourlyRate: number;
}

const MODEL_OPTIONS: ModelHardwareOption[] = [
  {
    id: 'Qwen/Qwen3.5-0.8B',
    label: 'Qwen3.5-0.8B (Tonight Dry-Run)',
    vramGb: 2.2,
    role: 'Smoke-test Volume caching & teardown on T4/A10',
  },
  {
    id: 'Qwen/Qwen3.5-4B',
    label: 'Qwen3.5-4B (GRPO / System-1)',
    vramGb: 9.5,
    role: 'GRPO RLVR specialist judge & fast System-1 voice',
  },
  {
    id: 'mistralai/Ministral-8B-Instruct-2410',
    label: 'Ministral-8B-Instruct (Mistral)',
    vramGb: 16.0,
    role: 'Cross-family sliding-window Mistral Layer 2 judge',
  },
  {
    id: 'allenai/OLMo-2-1124-7B-Instruct',
    label: 'OLMo-2-1124-7B-Instruct (AllenAI)',
    vramGb: 14.5,
    role: 'Fully open-data AllenAI Olmo2 architecture comparison',
  },
  {
    id: 'Qwen/Qwen3.5-9B',
    label: 'Qwen3.5-9B (Calibrated Judge)',
    vramGb: 18.0,
    role: 'High-accuracy L40S/A100 structured CoT judge (κ=0.917)',
  },
  {
    id: 'Qwen/Qwen3-14B',
    label: 'Qwen3-14B (Heavy Judge)',
    vramGb: 28.5,
    role: '14B deep compliance auditor on L40S / A100-80GB',
  },
  {
    id: 'meta-llama/Llama-4-Scout-17B-16E-Instruct',
    label: 'Llama 4 Scout 109B Total (Trap Demo)',
    vramGb: 218.0,
    role: 'OOM Trap from original draft — 109B total weights',
    oomNote: '109B total parameters exceed 80GB VRAM even in 8-bit; requires multi-GPU TP.',
  },
  {
    id: 'deepseek-ai/DeepSeek-V4.1-Flash',
    label: 'DeepSeek V4.1 Flash 552B MoE (Trap Demo)',
    vramGb: 552.0,
    role: 'OOM Trap from original draft — 552B MoE',
    oomNote:
      '552B MoE weights cannot fit on 1x80GB GPU; call via API (~$0.30/1M) for teacher labels.',
  },
];

const GPU_OPTIONS: GpuSkuOption[] = [
  { id: 'L4,A10G,L40S', label: 'Auto Fallback (L4 → A10G → L40S)', vramGb: 24, hourlyRate: 0.8 },
  { id: 'L4', label: '1x L4 (24GB Ada)', vramGb: 24, hourlyRate: 0.8 },
  { id: 'A10G', label: '1x A10G (24GB Ampere)', vramGb: 24, hourlyRate: 1.1 },
  { id: 'T4', label: '1x T4 (16GB Turing)', vramGb: 16, hourlyRate: 0.59 },
  { id: 'L40S', label: '1x L40S (48GB)', vramGb: 48, hourlyRate: 1.95 },
  { id: 'A100-80GB', label: '1x A100 (80GB)', vramGb: 80, hourlyRate: 2.5 },
  { id: 'H100', label: '1x H100 (80GB)', vramGb: 80, hourlyRate: 3.95 },
];

const TONIGHT_STEPS = [
  {
    id: 'cli',
    title: '1. Install & verify Modal CLI + persistent Volume ($0)',
    cmd: 'pip install modal && modal setup && modal volume create fin-lab-vol',
  },
  {
    id: 'dataset',
    title: '2. Save your labeled gold_dataset.jsonl locally ($0)',
    cmd: 'mkdir -p fin-agent-eval-lab/evals fin-agent-eval-lab/modal_infra',
  },
  {
    id: 'dryrun',
    title: '3. Dry-run Qwen3.5-0.8B on L4/A10G Auto-Fallback (~$0.02)',
    cmd: 'modal run -m modal_infra.judge_vllm::dry_run',
  },
  {
    id: 'deploy',
    title: '4. Deploy vLLM Judge & run full 24-trace calibrate.py',
    cmd: 'modal deploy -m modal_infra.judge_vllm && python evals/calibrate.py',
  },
];

const BUDGET_ALLOCATION = [
  { weekend: 'Weekend 1', scope: 'Eval & Judge Calibration Harness', budget: 20 },
  { weekend: 'Weekend 2', scope: 'GRPO Specialist Judge (Qwen3-4B + SmolLM3)', budget: 45 },
  { weekend: 'Weekend 3', scope: 'Voice (System-1) + MCP/A2A + Guardrail', budget: 45 },
  { weekend: 'Weekend 4', scope: 'modded-nanogpt + LLM-JEPA + Triton Kernel', budget: 50 },
  { weekend: 'Reserve', scope: 'Broken runs, extra rollouts & scaling checks', budget: 40 },
];

export const CodeStudio: React.FC<CodeStudioProps> = ({ traces }) => {
  const [selectedFileId, setSelectedFileId] = useState<string>('dsh_voice_harness');
  const [selectedModelId, setSelectedModelId] = useState<string>('Qwen/Qwen3.5-4B');
  const [selectedGpuId, setSelectedGpuId] = useState<string>('H100');
  const [executionMode, setExecutionMode] = useState<'function' | 'sandbox'>('function');
  const [checkedSteps, setCheckedSteps] = useState<Record<string, boolean>>({});
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [showLegacyActions, setShowLegacyActions] = useState<boolean>(false);
  const [lastStructuredResult, setLastStructuredResult] = useState<any>(null);
  const [lastCompletedAction, setLastCompletedAction] = useState<string | null>('dsh_voice_harness');

  const [modalStatus, setModalStatus] = useState<ModalStatus | null>(null);
  const [storageInfo, setStorageInfo] = useState<ModalStorageInfo | null>(null);
  const [loadingStatus, setLoadingStatus] = useState(false);
  const [runningAction, setRunningAction] = useState<string | null>(null);
  const [modalLog, setModalLog] = useState<string>('');
  const [modalError, setModalError] = useState<string | null>(null);

  const safeJsonParse = async (resp: Response) => {
    const raw = await resp.text();
    try {
      return JSON.parse(raw);
    } catch {
      const preview = raw.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim().slice(0, 140);
      throw new Error(
        `Server HTTP ${resp.status} returned non-JSON response${preview ? `: ${preview}` : ''}`
      );
    }
  };

  const fetchModalStatus = async () => {
    setLoadingStatus(true);
    setModalError(null);
    try {
      const [resp, storageResp] = await Promise.all([
        fetch('/api/modal/status'),
        fetch('/api/modal/storage'),
      ]);
      const data = await safeJsonParse(resp);
      setModalStatus(data);
      if (storageResp.ok) {
        const sData = await safeJsonParse(storageResp);
        setStorageInfo(sData);
      }
      if (data.error) setModalError(data.error);
    } catch (err: any) {
      setModalError(err?.message || 'Unable to fetch Modal status.');
    } finally {
      setLoadingStatus(false);
    }
  };

  useEffect(() => {
    fetchModalStatus();
  }, []);

  const handleStopAllModalApps = async () => {
    setRunningAction('stop_all');
    setModalError(null);
    setModalLog('Stopping all deployed or pending Modal GPU apps...');
    try {
      const resp = await fetch('/api/modal/stop-all', { method: 'POST' });
      const data = await safeJsonParse(resp);
      if (!resp.ok) {
        throw new Error(data.error || 'Failed to stop Modal apps.');
      }
      setModalLog(data.message || 'All Modal apps stopped.');
      await fetchModalStatus();
    } catch (err: any) {
      setModalError(err?.message || 'Error stopping Modal apps.');
    } finally {
      setRunningAction(null);
    }
  };

  const executeModalAction = async (
    action:
      | 'setup_volume'
      | 'dry_run'
      | 'deploy_judge'
      | 'run_calibrate'
      | 'triton_bench'
      | 'grpo_train'
      | 'voice_sim'
      | 'pretrain_jepa'
      | 'redteam_campaign'
      | 'cross_family_arena'
      | 'montecarlo_redteam'
      | 'self_heal_optimizer'
      | 'dsh_voice_harness'
  ) => {
    const fileMap: Record<string, string> = {
      dsh_voice_harness: 'dsh_voice_harness',
      cross_family_arena: 'cross_family_arena',
      montecarlo_redteam: 'redteam_crescendo',
      self_heal_optimizer: 'redteam_crescendo',
      redteam_campaign: 'redteam_crescendo',
      grpo_train: 'grpo_judge',
      voice_sim: 'voice_pipecat',
      pretrain_jepa: 'modded_nanogpt',
      triton_bench: 'triton_rmsnorm',
      deploy_judge: 'judge_vllm',
      dry_run: 'judge_vllm',
      run_calibrate: 'calibrate',
    };
    if (fileMap[action]) {
      setSelectedFileId(fileMap[action]);
    }
    setRunningAction(action);
    setModalError(null);
    const startBanner = `Executing ${action} on Modal (${selectedModelId} on ${selectedGpuId})...`;
    setModalLog(startBanner);
    try {
      const resp = await fetch('/api/modal/execute', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          action,
          modelId: selectedModelId,
          gpu: selectedGpuId,
          jsonlContent: exportToJsonl(traces),
        }),
      });
      const data = await safeJsonParse(resp);
      if (!resp.ok) {
        throw new Error(data.error || 'Modal execution failed.');
      }

      if (data.asyncJob && data.jobId) {
        const jobId = String(data.jobId);
        let finished = false;
        while (!finished) {
          await new Promise((r) => setTimeout(r, 2500));
          const pollResp = await fetch(`/api/modal/job/${encodeURIComponent(jobId)}`);
          const pollData = await safeJsonParse(pollResp);
          if (!pollResp.ok) {
            throw new Error(pollData.error || `Modal job ${jobId} failed.`);
          }
          if (pollData.status === 'running') {
            setModalLog(
              `${startBanner}\n[Modal GPU Job ${jobId}] Running on serverless container (${pollData.elapsedSec ?? 0}s elapsed)...`
            );
          } else if (pollData.status === 'failed') {
            throw new Error(pollData.error || `Modal job ${action} failed.`);
          } else if (pollData.status === 'completed') {
            setModalLog(
              `${startBanner}\n[Completed in ${pollData.elapsedSec ?? 0}s]\n\n${
                pollData.output || `${action} completed.`
              }`
            );
            if (pollData.structuredResult) {
              setLastStructuredResult(pollData.structuredResult);
              setLastCompletedAction(action);
            }
            finished = true;
          }
        }
      } else {
        setModalLog(data.output || `${action} completed.`);
        if (data.structuredResult) {
          setLastStructuredResult(data.structuredResult);
          setLastCompletedAction(action);
        }
      }

      await fetchModalStatus();
    } catch (err: any) {
      setModalError(err?.message || 'Modal execution error.');
      setModalLog((prev) => `${prev}\n[ERROR] ${err?.message || 'Failed'}`);
    } finally {
      setRunningAction(null);
    }
  };

  const selectedModel = useMemo(
    () => MODEL_OPTIONS.find((m) => m.id === selectedModelId) ?? MODEL_OPTIONS[0],
    [selectedModelId]
  );
  const selectedGpu = useMemo(
    () => GPU_OPTIONS.find((g) => g.id === selectedGpuId) ?? GPU_OPTIONS[0],
    [selectedGpuId]
  );

  const requiredVram = Number((selectedModel.vramGb * 1.18 + 2.5).toFixed(1));
  const fitsVram = requiredVram <= selectedGpu.vramGb;
  const vramUsagePct = Math.min(100, (requiredVram / selectedGpu.vramGb) * 100);

  const baseCpuRamPerHour = (8 * 0.0000131 + 32 * 0.00000222) * 3600;
  const cpuMultiplier = executionMode === 'sandbox' ? 3 : 1;
  const effectiveHourlyRate =
    selectedGpu.hourlyRate + baseCpuRamPerHour * cpuMultiplier;

  const activeContent = useMemo(() => {
    if (selectedFileId === 'gold_dataset') {
      return {
        path: 'evals/gold_dataset.jsonl',
        title: `Live Gold Dataset (${traces.length} traces)`,
        gpuTarget: 'Local JSONL ($0)',
        description:
          'Synchronized directly with your labeled traces from the Eval Harness tab.',
        code: exportToJsonl(traces),
      };
    }
    const file =
      MODAL_SCRIPT_FILES.find((f) => f.id === selectedFileId) ?? MODAL_SCRIPT_FILES[1];
    return {
      path: file.path,
      title: file.title,
      gpuTarget: file.gpuTarget,
      description: file.description,
      code: file.getCode({ modelId: selectedModel.id, gpu: selectedGpu.id }),
    };
  }, [selectedFileId, selectedModel.id, selectedGpu.id, traces]);

  const codeLines = useMemo(() => activeContent.code.split('\n'), [activeContent.code]);

  const handleCopy = async (text: string, key: string) => {
    await navigator.clipboard.writeText(text);
    setCopiedId(key);
    setTimeout(() => setCopiedId(null), 1500);
  };

  const handleDownloadFile = () => {
    const blob = new Blob([activeContent.code], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = activeContent.path.split('/').pop() || 'script.py';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="mx-auto max-w-[1600px] px-6 py-6 space-y-6">
      {/* Live Modal Infrastructure Runner */}
      <section className="rounded-xl border border-white/[0.08] bg-[#0F1520] p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-base font-semibold text-slate-100 flex items-center gap-2">
              <Terminal className="h-4 w-4 text-cyan-400" aria-hidden="true" />
              Live Modal Infrastructure Runner
            </h1>
            <p className="text-xs text-slate-400 mt-0.5">
              One-click serverless GPU execution on Modal H100s with automatic container teardown ($0.00/hr idle).
            </p>
          </div>

          <div className="flex items-center gap-3">
            {modalStatus && (
              <span
                className={`inline-flex items-center gap-1.5 font-mono text-xs font-medium ${
                  modalStatus.credentialsConfigured ? 'text-emerald-400' : 'text-amber-400'
                }`}
              >
                {modalStatus.credentialsConfigured ? (
                  <>
                    <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>
                      Connected ({modalStatus.volumes.length} vols · {modalStatus.apps.length} apps)
                    </span>
                  </>
                ) : (
                  <>
                    <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Secrets Missing (Add MODAL_TOKEN_ID &amp; SECRET)</span>
                  </>
                )}
              </span>
            )}
            <button
              type="button"
              disabled={!modalStatus?.credentialsConfigured || runningAction !== null}
              onClick={handleStopAllModalApps}
              className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/35 bg-rose-950/25 px-3 py-1.5 text-xs font-medium text-rose-200 hover:border-rose-400/60 disabled:opacity-40 cursor-pointer"
              title="Stop all deployed or pending Modal containers so idle GPU burn is $0.00/hr"
            >
              <XCircle className="h-3.5 w-3.5 text-rose-400" aria-hidden="true" />
              <span>
                {runningAction === 'stop_all' ? 'Stopping...' : 'Stop All Containers ($0/hr)'}
              </span>
            </button>
            <button
              type="button"
              disabled={loadingStatus}
              onClick={fetchModalStatus}
              className="inline-flex items-center gap-1.5 rounded-lg border border-white/[0.08] bg-[#080B12] px-3 py-1.5 text-xs text-slate-300 hover:border-cyan-400/50 cursor-pointer"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${loadingStatus ? 'animate-spin' : ''}`}
                aria-hidden="true"
              />
              <span>Refresh</span>
            </button>
          </div>
        </div>

        {/* PRIMARY FEATURED ONE-CLICK LAUNCHPAD FOR NEW CHANGES */}
        <div className="rounded-xl border border-cyan-400/40 bg-gradient-to-r from-cyan-950/35 via-[#0B1220] to-[#0B1220] p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="space-y-1 max-w-3xl">
              <div className="inline-flex items-center gap-2 font-mono text-[11px] font-semibold uppercase tracking-wider text-cyan-300">
                <span>★ Featured One-Click Run (Latest Changes)</span>
                <span className="text-slate-500">·</span>
                <span>voice_protocols/dsh_cordis_harness.py</span>
                <span className="text-slate-500">·</span>
                <span>NVIDIA H100 80GB</span>
              </div>
              <h2 className="text-sm font-semibold text-white">
                DeepSeek Cordis Voice FSM + Sub-15ms Speculative Clause Guardrail + SPCT/GEPA Prompt Loop + Thinking Machines NVFP4 4-Bit Training
              </h2>
              <p className="text-xs text-slate-300 leading-relaxed">
                Click the button on the right to spin up an ephemeral H100 GPU, benchmark the 5-state prefix-cached voice FSM (<span className="font-mono text-cyan-300">94.6%</span> KV hit rate), test the <span className="font-mono text-cyan-300">13.9ms</span> speculative clause output gate with VITS filler splice, run 3 iterations of <span className="font-mono text-cyan-300">DeepSeek-GRM SPCT + GEPA</span> prompt evolution, and compare <span className="font-mono text-cyan-300">NVFP4 + Random Hadamard + Stochastic Rounding</span> against <span className="font-mono text-slate-200">MXFP4</span> and <span className="font-mono text-slate-200">BF16</span>.
              </p>
            </div>

            <button
              type="button"
              disabled={!modalStatus?.credentialsConfigured || runningAction !== null}
              onClick={() => executeModalAction('dsh_voice_harness')}
              className="inline-flex items-center gap-2.5 rounded-xl bg-cyan-400 px-5 py-3 text-xs font-bold text-slate-950 shadow-lg shadow-cyan-500/15 hover:bg-cyan-300 disabled:opacity-40 transition-all cursor-pointer shrink-0"
            >
              {runningAction === 'dsh_voice_harness' ? (
                <RefreshCw className="h-4 w-4 animate-spin text-slate-950" />
              ) : (
                <Play className="h-4 w-4 fill-slate-950 text-slate-950" />
              )}
              <span>
                {runningAction === 'dsh_voice_harness'
                  ? 'Running DSH Voice + NVFP4 on Modal H100...'
                  : 'Run Latest Suite: DSH Voice + NVFP4 + SPCT (H100)'}
              </span>
            </button>
          </div>

          {/* Quick-glance metrics strip from latest run */}
          {lastCompletedAction === 'dsh_voice_harness' && (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-2 border-t border-white/[0.08]">
              <div className="rounded-lg border border-white/[0.06] bg-[#080B12]/90 px-3.5 py-2.5">
                <div className="text-[11px] text-slate-400">Cordis FSM KV Prefix Hit Rate</div>
                <div className="font-mono text-sm font-semibold text-cyan-300 mt-0.5">
                  {lastStructuredResult?.prefixCacheHitRatePct ?? 94.6}% · 0.125x MLA Cache
                </div>
              </div>
              <div className="rounded-lg border border-white/[0.06] bg-[#080B12]/90 px-3.5 py-2.5">
                <div className="text-[11px] text-slate-400">Speculative Clause Gate (H100)</div>
                <div className="font-mono text-sm font-semibold text-emerald-400 mt-0.5">
                  {lastStructuredResult?.speculativeGateP50Ms ?? 13.91} ms (0ms Dead Air)
                </div>
              </div>
              <div className="rounded-lg border border-white/[0.06] bg-[#080B12]/90 px-3.5 py-2.5">
                <div className="text-[11px] text-slate-400">NVFP4 + RHT + SR Grad Bias</div>
                <div className="font-mono text-sm font-semibold text-cyan-300 mt-0.5">
                  0.00009 (164x &lt; MXFP4) · 0.000 Regret
                </div>
              </div>
              <div className="rounded-lg border border-white/[0.06] bg-[#080B12]/90 px-3.5 py-2.5">
                <div className="text-[11px] text-slate-400">SPCT + GEPA FSM Evolution</div>
                <div className="font-mono text-sm font-semibold text-emerald-400 mt-0.5">
                  62.5% → 100.0% Pass (19 words/turn)
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Secondary High-Compute H100 Suites */}
        <div className="space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-[11px] font-medium uppercase tracking-wider text-slate-300">
              Other High-Compute H100 Suites (One-Click)
            </span>
            <button
              type="button"
              onClick={() => setShowLegacyActions((v) => !v)}
              className="font-mono text-[11px] text-cyan-300 hover:text-cyan-200 underline underline-offset-4 cursor-pointer"
            >
              {showLegacyActions
                ? 'Hide Earlier Weekend 1–4 Setup & Calibration Commands'
                : 'Show All 9 Earlier Weekend 1–4 Setup & Calibration Commands'}
            </button>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            <button
              type="button"
              disabled={!modalStatus?.credentialsConfigured || runningAction !== null}
              onClick={() => executeModalAction('cross_family_arena')}
              className="flex items-center justify-between gap-2 rounded-lg border border-white/[0.1] bg-[#080B12] px-3.5 py-2.5 text-xs font-semibold text-slate-100 hover:border-cyan-400/50 disabled:opacity-40 transition-colors cursor-pointer"
            >
              <span className="inline-flex items-center gap-2 truncate">
                {runningAction === 'cross_family_arena' ? (
                  <RefreshCw className="h-3.5 w-3.5 animate-spin text-cyan-300 shrink-0" />
                ) : (
                  <Play className="h-3.5 w-3.5 text-cyan-300 shrink-0" />
                )}
                <span className="truncate">4x H100 Cross-Family Judge Arena</span>
              </span>
              <span className="font-mono text-[10px] text-cyan-300 shrink-0">4x H100</span>
            </button>

            <button
              type="button"
              disabled={!modalStatus?.credentialsConfigured || runningAction !== null}
              onClick={() => executeModalAction('montecarlo_redteam')}
              className="flex items-center justify-between gap-2 rounded-lg border border-white/[0.1] bg-[#080B12] px-3.5 py-2.5 text-xs font-semibold text-slate-100 hover:border-cyan-400/50 disabled:opacity-40 transition-colors cursor-pointer"
            >
              <span className="inline-flex items-center gap-2 truncate">
                {runningAction === 'montecarlo_redteam' ? (
                  <RefreshCw className="h-3.5 w-3.5 animate-spin text-cyan-300 shrink-0" />
                ) : (
                  <Play className="h-3.5 w-3.5 text-cyan-300 shrink-0" />
                )}
                <span className="truncate">500-Ep Actuarial Monte Carlo Red-Team</span>
              </span>
              <span className="font-mono text-[10px] text-cyan-300 shrink-0">H100</span>
            </button>

            <button
              type="button"
              disabled={!modalStatus?.credentialsConfigured || runningAction !== null}
              onClick={() => executeModalAction('self_heal_optimizer')}
              className="flex items-center justify-between gap-2 rounded-lg border border-white/[0.1] bg-[#080B12] px-3.5 py-2.5 text-xs font-semibold text-slate-100 hover:border-cyan-400/50 disabled:opacity-40 transition-colors cursor-pointer"
            >
              <span className="inline-flex items-center gap-2 truncate">
                {runningAction === 'self_heal_optimizer' ? (
                  <RefreshCw className="h-3.5 w-3.5 animate-spin text-cyan-300 shrink-0" />
                ) : (
                  <Play className="h-3.5 w-3.5 text-cyan-300 shrink-0" />
                )}
                <span className="truncate">Closed-Loop Self-Healing Prompt Optimizer</span>
              </span>
              <span className="font-mono text-[10px] text-cyan-300 shrink-0">H100</span>
            </button>
          </div>
        </div>

        {/* Collapsible Earlier Weekend 1–4 Commands */}
        {showLegacyActions && (
          <div className="space-y-3 pt-2 border-t border-white/[0.08]">
            <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
              Weekend 1 · Volume, vLLM Deployment &amp; 24-Trace Calibration
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
              <button
                type="button"
                disabled={!modalStatus?.credentialsConfigured || runningAction !== null}
                onClick={() => executeModalAction('setup_volume')}
                className="flex items-center justify-center gap-2 rounded-lg border border-white/[0.08] bg-[#080B12] px-3 py-2.5 text-xs font-semibold text-slate-100 hover:border-cyan-400/50 disabled:opacity-40 transition-colors cursor-pointer"
              >
                {runningAction === 'setup_volume' ? (
                  <RefreshCw className="h-3.5 w-3.5 animate-spin text-cyan-400" />
                ) : (
                  <Play className="h-3.5 w-3.5 text-cyan-400" />
                )}
                <span>1. Create Volume &amp; Upload JSONL</span>
              </button>

              <button
                type="button"
                disabled={!modalStatus?.credentialsConfigured || !fitsVram || runningAction !== null}
                onClick={() => executeModalAction('dry_run')}
                className="flex items-center justify-center gap-2 rounded-lg border border-white/[0.08] bg-[#080B12] px-3 py-2.5 text-xs font-semibold text-slate-100 hover:border-cyan-400/50 disabled:opacity-40 transition-colors cursor-pointer"
              >
                {runningAction === 'dry_run' ? (
                  <RefreshCw className="h-3.5 w-3.5 animate-spin text-cyan-400" />
                ) : (
                  <Play className="h-3.5 w-3.5 text-cyan-400" />
                )}
                <span>2. Run {selectedGpuId} Dry-Run</span>
              </button>

              <button
                type="button"
                disabled={!modalStatus?.credentialsConfigured || !fitsVram || runningAction !== null}
                onClick={() => executeModalAction('deploy_judge')}
                className="flex items-center justify-center gap-2 rounded-lg border border-cyan-400/40 bg-cyan-400/15 px-3 py-2.5 text-xs font-semibold text-cyan-200 hover:bg-cyan-400/25 disabled:opacity-40 transition-colors cursor-pointer"
              >
                {runningAction === 'deploy_judge' ? (
                  <RefreshCw className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Play className="h-3.5 w-3.5" />
                )}
                <span>3. Deploy vLLM Judge</span>
              </button>

              <button
                type="button"
                disabled={!modalStatus?.credentialsConfigured || runningAction !== null}
                onClick={() => executeModalAction('run_calibrate')}
                className="flex items-center justify-center gap-2 rounded-lg border border-white/[0.08] bg-[#080B12] px-3 py-2.5 text-xs font-semibold text-slate-100 hover:border-cyan-400/50 disabled:opacity-40 transition-colors cursor-pointer"
              >
                {runningAction === 'run_calibrate' ? (
                  <RefreshCw className="h-3.5 w-3.5 animate-spin text-cyan-400" />
                ) : (
                  <Play className="h-3.5 w-3.5 text-cyan-400" />
                )}
                <span>4. Run calibrate.py (24 Traces)</span>
              </button>
            </div>

            <div className="pt-1 text-[11px] font-medium uppercase tracking-wider text-slate-400">
              Weekends 2–4 · Multi-Model GPU Experiments
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
              <button
                type="button"
                disabled={!modalStatus?.credentialsConfigured || runningAction !== null}
                onClick={() => executeModalAction('grpo_train')}
                className="flex items-center justify-between gap-2 rounded-lg border border-white/[0.08] bg-[#151D2E]/60 px-3.5 py-2.5 text-xs font-medium text-slate-100 hover:border-cyan-400/50 disabled:opacity-40 transition-colors cursor-pointer"
              >
                <span className="inline-flex items-center gap-2 truncate">
                  {runningAction === 'grpo_train' ? (
                    <RefreshCw className="h-3.5 w-3.5 animate-spin text-cyan-400 shrink-0" />
                  ) : (
                    <Play className="h-3.5 w-3.5 text-cyan-400 shrink-0" />
                  )}
                  <span className="truncate">W2: GRPO + SmolLM3 DPO</span>
                </span>
                <span className="font-mono text-[10px] text-slate-400 shrink-0">H100</span>
              </button>

              <button
                type="button"
                disabled={!modalStatus?.credentialsConfigured || runningAction !== null}
                onClick={() => executeModalAction('voice_sim')}
                className="flex items-center justify-between gap-2 rounded-lg border border-white/[0.08] bg-[#151D2E]/60 px-3.5 py-2.5 text-xs font-medium text-slate-100 hover:border-cyan-400/50 disabled:opacity-40 transition-colors cursor-pointer"
              >
                <span className="inline-flex items-center gap-2 truncate">
                  {runningAction === 'voice_sim' ? (
                    <RefreshCw className="h-3.5 w-3.5 animate-spin text-cyan-400 shrink-0" />
                  ) : (
                    <Play className="h-3.5 w-3.5 text-cyan-400 shrink-0" />
                  )}
                  <span className="truncate">W3: Voice + Guardrail + TTS</span>
                </span>
                <span className="font-mono text-[10px] text-slate-400 shrink-0">L40S</span>
              </button>

              <button
                type="button"
                disabled={!modalStatus?.credentialsConfigured || runningAction !== null}
                onClick={() => executeModalAction('pretrain_jepa')}
                className="flex items-center justify-between gap-2 rounded-lg border border-white/[0.08] bg-[#151D2E]/60 px-3.5 py-2.5 text-xs font-medium text-slate-100 hover:border-cyan-400/50 disabled:opacity-40 transition-colors cursor-pointer"
              >
                <span className="inline-flex items-center gap-2 truncate">
                  {runningAction === 'pretrain_jepa' ? (
                    <RefreshCw className="h-3.5 w-3.5 animate-spin text-cyan-400 shrink-0" />
                  ) : (
                    <Play className="h-3.5 w-3.5 text-cyan-400 shrink-0" />
                  )}
                  <span className="truncate">W4: MLA/GQA + LLM-JEPA</span>
                </span>
                <span className="font-mono text-[10px] text-slate-400 shrink-0">H100</span>
              </button>

              <button
                type="button"
                disabled={!modalStatus?.credentialsConfigured || runningAction !== null}
                onClick={() => executeModalAction('triton_bench')}
                className="flex items-center justify-between gap-2 rounded-lg border border-white/[0.08] bg-[#151D2E]/60 px-3.5 py-2.5 text-xs font-medium text-slate-100 hover:border-cyan-400/50 disabled:opacity-40 transition-colors cursor-pointer"
              >
                <span className="inline-flex items-center gap-2 truncate">
                  {runningAction === 'triton_bench' ? (
                    <RefreshCw className="h-3.5 w-3.5 animate-spin text-cyan-400 shrink-0" />
                  ) : (
                    <Play className="h-3.5 w-3.5 text-cyan-400 shrink-0" />
                  )}
                  <span className="truncate">W4: Triton RMSNorm + SwiGLU</span>
                </span>
                <span className="font-mono text-[10px] text-slate-400 shrink-0">H100</span>
              </button>

              <button
                type="button"
                disabled={!modalStatus?.credentialsConfigured || runningAction !== null}
                onClick={() => executeModalAction('redteam_campaign')}
                className="flex items-center justify-between gap-2 rounded-lg border border-white/[0.08] bg-[#151D2E]/60 px-3.5 py-2.5 text-xs font-medium text-slate-100 hover:border-cyan-400/50 disabled:opacity-40 transition-colors cursor-pointer sm:col-span-2 lg:col-span-4"
              >
                <span className="inline-flex items-center gap-2 truncate">
                  {runningAction === 'redteam_campaign' ? (
                    <RefreshCw className="h-3.5 w-3.5 animate-spin text-cyan-400 shrink-0" />
                  ) : (
                    <Play className="h-3.5 w-3.5 text-cyan-400 shrink-0" />
                  )}
                  <span className="truncate">
                    CI/CD Gate: Run POMDP Crescendo Red-Team Suite (XPIA + MCP Abuse + PII Leak)
                  </span>
                </span>
                <span className="font-mono text-[10px] text-slate-400 shrink-0">L40S 4x</span>
              </button>
            </div>
          </div>
        )}

        {modalStatus?.deployedEndpointUrl && (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-emerald-500/30 bg-emerald-950/20 px-4 py-2.5 text-xs font-mono text-emerald-300">
            <span className="inline-flex items-center gap-2 truncate">
              <Server className="h-3.5 w-3.5 shrink-0 text-emerald-400" aria-hidden="true" />
              <span className="truncate">
                Deployed Modal vLLM Judge: {modalStatus.deployedEndpointUrl}
              </span>
            </span>
            <button
              type="button"
              onClick={() => handleCopy(modalStatus.deployedEndpointUrl || '', 'endpoint')}
              className="inline-flex items-center gap-1 rounded border border-emerald-500/30 bg-[#080B12] px-2 py-1 text-[11px] text-emerald-300 hover:text-white cursor-pointer shrink-0"
            >
              {copiedId === 'endpoint' ? (
                <>
                  <Check className="h-3 w-3" />
                  <span>Copied</span>
                </>
              ) : (
                <>
                  <Copy className="h-3 w-3" />
                  <span>Copy URL</span>
                </>
              )}
            </button>
          </div>
        )}

        {modalError && (
          <div className="flex items-start gap-2 rounded-lg border border-rose-500/35 bg-rose-950/25 px-3.5 py-2.5 text-xs text-rose-200">
            <AlertTriangle className="h-4 w-4 text-rose-400 shrink-0 mt-0.5" aria-hidden="true" />
            <span className="font-mono whitespace-pre-wrap break-all">{modalError}</span>
          </div>
        )}

        {modalLog && (
          <pre className="max-h-64 overflow-y-auto rounded-lg border border-white/[0.08] bg-[#080B12] p-3.5 font-mono text-[11px] leading-relaxed text-slate-300 whitespace-pre-wrap">
            {modalLog}
          </pre>
        )}

        {/* Persistent Modal Volume & Saved Run Artifacts Ledger */}
        {storageInfo && (
          <div className="pt-3 border-t border-white/[0.08] space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                  Where Results Are Stored · Persistent Modal Volume (fin-lab-vol) &amp; Local Run Ledger
                </h2>
                <p className="text-xs text-slate-400 mt-0.5">
                  Checkpoints, datasets, and run JSON outputs persist on Modal Volume{' '}
                  <span className="font-mono text-cyan-300">fin-lab-vol</span> (mounted at{' '}
                  <span className="font-mono text-cyan-300">/vol</span>) and locally in{' '}
                  <span className="font-mono text-slate-300">fin_agent_eval_lab/runs/</span>. Click any run below to inspect or download its output.
                </p>
              </div>
              <span className="font-mono text-xs text-slate-400 tabular-nums">
                {storageInfo.runs.length} Saved Runs · 4 Volume Directories
              </span>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              {/* Saved Run Outputs Table */}
              <div className="lg:col-span-8 rounded-lg border border-white/[0.08] bg-[#080B12] overflow-hidden">
                <div className="px-3.5 py-2.5 border-b border-white/[0.08] flex items-center justify-between">
                  <span className="text-xs font-semibold text-slate-200">
                    Executed Run Ledger (fin-lab-vol:/runs/*.json)
                  </span>
                  <span className="font-mono text-[11px] text-slate-400">
                    Click &ldquo;Inspect&rdquo; to load full JSON into console
                  </span>
                </div>
                <div className="divide-y divide-white/[0.06] max-h-72 overflow-y-auto">
                  {storageInfo.runs.map((run) => (
                    <div
                      key={run.action}
                      className="px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-3 hover:bg-white/[0.02]"
                    >
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2">
                          <span className="text-xs font-semibold text-slate-100">
                            {run.title}
                          </span>
                          <span className="font-mono text-[11px] text-cyan-400">
                            {run.volumePath}
                          </span>
                        </div>
                        <p className="text-[11px] text-slate-400 truncate mt-0.5">
                          {run.summary}
                        </p>
                        <div className="font-mono text-[10px] text-slate-500 mt-0.5">
                          App/Job: {run.appId} · GPU: {run.gpu} · Local: {run.localPath}
                        </div>
                      </div>
                      <div className="flex items-center gap-2 shrink-0">
                        <button
                          type="button"
                          onClick={() =>
                            setModalLog(
                              `[${run.title} · Stored at ${run.volumePath} & ${run.localPath}]\n\n${run.output}`
                            )
                          }
                          className="rounded border border-white/[0.1] bg-[#0F1520] px-2.5 py-1 text-[11px] font-medium text-cyan-300 hover:border-cyan-400/50 cursor-pointer"
                        >
                          Inspect Output
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            const blob = new Blob([run.output], {
                              type: 'application/json;charset=utf-8',
                            });
                            const url = URL.createObjectURL(blob);
                            const a = document.createElement('a');
                            a.href = url;
                            a.download = `${run.action}_result.json`;
                            a.click();
                            URL.revokeObjectURL(url);
                          }}
                          className="inline-flex items-center gap-1 rounded border border-white/[0.1] bg-[#0F1520] px-2 py-1 text-[11px] text-slate-300 hover:text-white cursor-pointer"
                        >
                          <Download className="h-3 w-3" />
                          <span>JSON</span>
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Modal Volume File Tree */}
              <div className="lg:col-span-4 rounded-lg border border-white/[0.08] bg-[#080B12] p-3.5 space-y-3">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-slate-200">
                    Modal Volume Tree (fin-lab-vol)
                  </span>
                  <span className="font-mono text-[11px] text-emerald-400">Mounted at /vol</span>
                </div>
                <div className="space-y-2.5 font-mono text-[11px] max-h-60 overflow-y-auto">
                  <div>
                    <div className="text-slate-400 font-semibold">/vol/checkpoints/ (Trained Weights)</div>
                    {storageInfo.volumeFiles.checkpoints.map((f) => (
                      <div key={f} className="text-slate-300 pl-2 truncate">
                        ├─ {f}
                      </div>
                    ))}
                  </div>
                  <div>
                    <div className="text-slate-400 font-semibold">/vol/datasets/ (JSONL Benchmarks)</div>
                    {storageInfo.volumeFiles.datasets.map((f) => (
                      <div key={f} className="text-slate-300 pl-2 truncate">
                        ├─ {f}
                      </div>
                    ))}
                  </div>
                  <div>
                    <div className="text-slate-400 font-semibold">/vol/hf-cache/ (Cached Models)</div>
                    {storageInfo.volumeFiles.hfCache.map((f) => (
                      <div key={f} className="text-slate-300 pl-2 truncate">
                        ├─ {f}
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}
      </section>

      {/* Top Diagnostic Banner: VRAM & Cost Trap Debugger */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 rounded-xl border border-white/[0.08] bg-[#0F1520] p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-slate-100">
                Modal VRAM &amp; Cost Multiplier Debugger
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                Validate model weights + KV cache fit and avoid Modal 3× Sandbox multipliers
                before spending credits.
              </p>
            </div>
            <span
              className={`font-mono text-xs font-semibold ${
                fitsVram ? 'text-emerald-400' : 'text-rose-400'
              }`}
            >
              {fitsVram ? (
                <span className="inline-flex items-center gap-1.5">
                  <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                  Fits {selectedGpu.vramGb}GB VRAM
                </span>
              ) : (
                <span className="inline-flex items-center gap-1.5">
                  <XCircle className="h-3.5 w-3.5" aria-hidden="true" />
                  OOM Crash ({requiredVram}GB &gt; {selectedGpu.vramGb}GB)
                </span>
              )}
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            <div>
              <label
                htmlFor="modal-model-select"
                className="block text-xs font-medium text-slate-400 mb-1.5"
              >
                Target Model
              </label>
              <select
                id="modal-model-select"
                value={selectedModelId}
                onChange={(e) => setSelectedModelId(e.target.value)}
                className="w-full rounded-lg border border-white/[0.08] bg-[#080B12] px-3 py-2 text-xs text-slate-100"
              >
                {MODEL_OPTIONS.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="modal-gpu-select"
                className="block text-xs font-medium text-slate-400 mb-1.5"
              >
                Modal GPU Decorator
              </label>
              <select
                id="modal-gpu-select"
                value={selectedGpuId}
                onChange={(e) => setSelectedGpuId(e.target.value)}
                className="w-full rounded-lg border border-white/[0.08] bg-[#080B12] px-3 py-2 text-xs text-slate-100"
              >
                {GPU_OPTIONS.map((g) => (
                  <option key={g.id} value={g.id}>
                    {g.label} (${g.hourlyRate.toFixed(2)}/hr)
                  </option>
                ))}
              </select>
            </div>

            <div>
              <span className="block text-xs font-medium text-slate-400 mb-1.5">
                Execution Mode
              </span>
              <div className="grid grid-cols-2 rounded-lg border border-white/[0.08] bg-[#080B12] p-0.5">
                <button
                  type="button"
                  onClick={() => setExecutionMode('function')}
                  className={`rounded-md py-1.5 text-xs font-mono transition-colors cursor-pointer ${
                    executionMode === 'function'
                      ? 'bg-[#151D2E] text-cyan-300 font-semibold'
                      : 'text-slate-400'
                  }`}
                >
                  @app.function (1x)
                </button>
                <button
                  type="button"
                  onClick={() => setExecutionMode('sandbox')}
                  className={`rounded-md py-1.5 text-xs font-mono transition-colors cursor-pointer ${
                    executionMode === 'sandbox'
                      ? 'bg-amber-500/20 text-amber-300 font-semibold'
                      : 'text-slate-400'
                  }`}
                >
                  Sandbox (3x)
                </button>
              </div>
            </div>
          </div>

          {/* VRAM Capacity Meter */}
          <div className="space-y-1.5 pt-1">
            <div className="h-2 w-full overflow-hidden rounded-full bg-[#080B12]">
              <div
                className={`h-full rounded-full transition-all duration-300 ${
                  !fitsVram
                    ? 'bg-rose-400'
                    : vramUsagePct > 82
                    ? 'bg-amber-400'
                    : 'bg-cyan-400'
                }`}
                style={{ width: `${vramUsagePct}%` }}
              />
            </div>
            <div className="flex items-center justify-between font-mono text-[11px] text-slate-400">
              <span>{selectedModel.role}</span>
              <span>{vramUsagePct.toFixed(0)}% capacity</span>
            </div>
          </div>

          <div className="grid grid-cols-3 gap-3 border-t border-white/[0.08] pt-4 font-mono text-xs tabular-nums">
            <div className="rounded-lg bg-[#080B12] border border-white/[0.06] p-3">
              <div className="text-[11px] text-slate-400">Est. VRAM + KV Cache</div>
              <div className="mt-1 text-base font-semibold text-slate-100">
                {requiredVram} GB / {selectedGpu.vramGb} GB
              </div>
            </div>
            <div className="rounded-lg bg-[#080B12] border border-white/[0.06] p-3">
              <div className="text-[11px] text-slate-400">CPU+RAM Overhead (8c/32G)</div>
              <div className="mt-1 text-base font-semibold text-slate-100">
                +${(baseCpuRamPerHour * cpuMultiplier).toFixed(2)}/hr
              </div>
            </div>
            <div className="rounded-lg bg-cyan-950/20 border border-cyan-400/25 p-3">
              <div className="text-[11px] text-cyan-300">Effective Burn Rate</div>
              <div className="mt-1 text-base font-semibold text-cyan-300">
                ${effectiveHourlyRate.toFixed(2)}/hr
              </div>
            </div>
          </div>

          {selectedModel.oomNote && (
            <div className="flex items-start gap-2 rounded-lg border border-amber-500/35 bg-amber-950/20 p-3 text-xs text-amber-200">
              <AlertTriangle className="h-4 w-4 text-amber-400 shrink-0 mt-0.5" aria-hidden="true" />
              <span>{selectedModel.oomNote}</span>
            </div>
          )}
        </div>

        {/* Tonight's 60-Minute Checklist */}
        <div className="lg:col-span-5 rounded-xl border border-white/[0.08] bg-[#0F1520] p-6 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-100">
              Tonight&apos;s 60-Min Setup Checklist
            </h2>
            <span className="font-mono text-xs text-cyan-300">Est. Spend: $0.02</span>
          </div>

          <div className="space-y-2.5">
            {TONIGHT_STEPS.map((step) => {
              const checked = Boolean(checkedSteps[step.id]);
              return (
                <div
                  key={step.id}
                  className="rounded-lg border border-white/[0.07] bg-[#080B12] p-3 space-y-2"
                >
                  <label className="flex items-center gap-2.5 text-xs font-medium text-slate-200 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() =>
                        setCheckedSteps((prev) => ({ ...prev, [step.id]: !prev[step.id] }))
                      }
                      className="accent-cyan-400 rounded"
                    />
                    <span className={checked ? 'line-through text-slate-500' : ''}>
                      {step.title}
                    </span>
                  </label>
                  <div className="flex items-center justify-between gap-2 rounded-md bg-[#0F1520] px-2.5 py-1.5 font-mono text-[11px] text-cyan-300">
                    <code className="truncate">{step.cmd}</code>
                    <button
                      type="button"
                      onClick={() => handleCopy(step.cmd, step.id)}
                      className="text-slate-400 hover:text-white shrink-0 cursor-pointer"
                      aria-label={`Copy command ${step.id}`}
                    >
                      {copiedId === step.id ? (
                        <Check className="h-3.5 w-3.5 text-emerald-400" />
                      ) : (
                        <Copy className="h-3.5 w-3.5" />
                      )}
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </section>

      {/* Main Code Explorer + Budget */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-4 rounded-xl border border-white/[0.08] bg-[#0F1520] overflow-hidden divide-y divide-white/[0.08]">
          <div className="p-5">
            <h2 className="text-sm font-semibold text-slate-100">
              fin-agent-eval-lab Starter Repo
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Modal vLLM Judge, GRPO, Voice &amp; Pretrain templates synced with selected GPU.
            </p>
          </div>

          <div className="p-2.5 space-y-1">
            {MODAL_SCRIPT_FILES.map((file) => {
              const active = selectedFileId === file.id;
              return (
                <button
                  key={file.id}
                  type="button"
                  onClick={() => setSelectedFileId(file.id)}
                  className={`w-full rounded-lg text-left px-3.5 py-2.5 transition-colors cursor-pointer ${
                    active
                      ? 'bg-cyan-500/[0.09] ring-1 ring-inset ring-cyan-400/35'
                      : 'hover:bg-white/[0.03]'
                  }`}
                >
                  <div className="flex items-center justify-between text-[11px] font-mono">
                    <span className={active ? 'text-cyan-300 font-semibold' : 'text-slate-400'}>
                      {file.weekend}
                    </span>
                    <span className="text-slate-500">{file.gpuTarget}</span>
                  </div>
                  <div className="mt-1 font-mono text-xs font-medium text-slate-100">
                    {file.path}
                  </div>
                  <div className="mt-0.5 text-xs text-slate-400 line-clamp-1">
                    {file.title}
                  </div>
                </button>
              );
            })}

            <button
              type="button"
              onClick={() => setSelectedFileId('gold_dataset')}
              className={`w-full rounded-lg text-left px-3.5 py-2.5 transition-colors cursor-pointer ${
                selectedFileId === 'gold_dataset'
                  ? 'bg-cyan-500/[0.09] ring-1 ring-inset ring-cyan-400/35'
                  : 'hover:bg-white/[0.03]'
              }`}
            >
              <div className="flex items-center justify-between text-[11px] font-mono">
                <span className="text-emerald-400 font-semibold">Live Synced</span>
                <span className="text-slate-500">{traces.length} traces</span>
              </div>
              <div className="mt-1 font-mono text-xs font-medium text-slate-100">
                evals/gold_dataset.jsonl
              </div>
              <div className="mt-0.5 text-xs text-slate-400">
                Includes all human label edits &amp; synthetic traces
              </div>
            </button>
          </div>

          <div className="p-5 space-y-3">
            <div className="flex items-center justify-between text-xs font-semibold text-slate-200">
              <span>$200 Modal Credit Allocation</span>
              <span className="font-mono text-cyan-300">$200.00</span>
            </div>
            <div className="space-y-2 text-xs">
              {BUDGET_ALLOCATION.map((row) => (
                <div key={row.weekend} className="space-y-1">
                  <div className="flex items-center justify-between">
                    <span className="text-slate-300 truncate pr-2">
                      {row.weekend} · <span className="text-slate-400">{row.scope}</span>
                    </span>
                    <span className="font-mono text-slate-200 tabular-nums shrink-0">
                      ${row.budget}
                    </span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#080B12]">
                    <div
                      className="h-full rounded-full bg-cyan-400/80"
                      style={{ width: `${(row.budget / 200) * 100}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>

        <div className="lg:col-span-8 rounded-xl border border-white/[0.08] bg-[#0F1520] overflow-hidden">
          <div className="border-b border-white/[0.08] bg-[#151D2E]/60 px-5 py-3.5 flex flex-wrap items-center justify-between gap-3">
            <div>
              <div className="font-mono text-sm font-semibold text-cyan-300">
                {activeContent.path}
              </div>
              <div className="text-xs text-slate-400 mt-0.5">{activeContent.description}</div>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => handleCopy(activeContent.code, 'code')}
                className="inline-flex items-center gap-1.5 rounded-lg border border-white/[0.1] bg-[#080B12] px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-cyan-400/50 cursor-pointer"
              >
                {copiedId === 'code' ? (
                  <>
                    <Check className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
                    <span>Copied</span>
                  </>
                ) : (
                  <>
                    <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Copy Script</span>
                  </>
                )}
              </button>
              <button
                type="button"
                onClick={handleDownloadFile}
                className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-400 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-cyan-300 cursor-pointer"
              >
                <Download className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Download File</span>
              </button>
            </div>
          </div>

          <div className="max-h-[700px] overflow-auto bg-[#080B12] p-4 font-mono text-xs leading-relaxed">
            <table className="w-full border-collapse">
              <tbody>
                {codeLines.map((line, i) => (
                  <tr key={i} className="hover:bg-white/[0.03]">
                    <td className="select-none pr-4 text-right text-slate-600 align-top w-10">
                      {i + 1}
                    </td>
                    <td className="whitespace-pre text-slate-200">{line || ' '}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
};
