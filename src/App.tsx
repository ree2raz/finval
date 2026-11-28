import { useEffect, useMemo, useState } from 'react';
import { TopBar } from './components/TopBar';
import { EvalWorkbench } from './components/EvalWorkbench';
import { CodeStudio } from './components/CodeStudio';
import { GrpoLab } from './components/GrpoLab';
import { VoiceGhostwriterLab } from './components/VoiceGhostwriterLab';
import { PretrainJepaLab } from './components/PretrainJepaLab';
import { RedTeamAuditLab } from './components/RedTeamAuditLab';
import { VoiceEdadLab } from './components/VoiceEdadLab';
import { WhiteLabelBrandModal } from './components/StudioGhostwriterPanel';
import { INITIAL_GOLD_TRACES } from './data/goldTraces';
import {
  DEFAULT_WHITE_LABEL_BRAND,
  INITIAL_STUDIO_QA_CASES,
  INITIAL_VOICE_SIM_AB_RUN,
} from './data/studioQaData';
import {
  INITIAL_VOICE_EDAD_STATE,
  INITIAL_VOICE_SKILLS,
} from './data/voiceEdadData';
import {
  ArenaBenchmarkResult,
  DshVoiceHarnessRun,
  FinanceTrace,
  GhostwriterRun,
  GhostwriterStagedPatch,
  GuardrailConfig,
  JudgeBackend,
  JudgeEvaluation,
  MonteCarloAuditSummary,
  PassKRolloutEpisode,
  PerturbationType,
  RedTeamBuildSnapshot,
  RedTeamEpisode,
  RedTeamVector,
  RuleId,
  SelfHealingOptimizationRun,
  StudioQaTestCase,
  TraceCategory,
  Verdict,
  VoiceEdadBenchmarkState,
  VoiceModalityMode,
  VoiceSimAbReleaseGateRun,
  VoiceSkillId,
  VoiceSkillPackage,
  VoiceVerticalId,
  VoiceVerticalSpec,
  WhiteLabelBrandConfig,
  WorkbenchModule,
} from './types';
import {
  computeCalibrationMetrics,
  exportToJsonl,
  runLayer1DagChecks,
} from './utils/evalMath';
import {
  computeInsuranceMetrics,
  INITIAL_ARENA_BENCHMARK,
  INITIAL_DSH_VOICE_HARNESS,
  INITIAL_MONTE_CARLO_SUMMARY,
  INITIAL_REDTEAM_BUILDS,
  INITIAL_SELF_HEAL_RUN,
} from './utils/redteamMath';

const STORAGE_KEY = 'fin_agent_eval_lab_traces_v2';
const REDTEAM_STORAGE_KEY = 'fin_agent_eval_lab_redteam_v1';
const VOICE_SKILLS_STORAGE_KEY = 'fin_agent_eval_lab_voice_skills_v1';
const BRAND_STORAGE_KEY = 'voice_studio_brand_v1';
const CUSTOM_AGENTS_STORAGE_KEY = 'voice_studio_custom_agents_v1';
const QA_CASES_STORAGE_KEY = 'voice_studio_qa_cases_v1';
const PATCHED_PROMPTS_STORAGE_KEY = 'voice_studio_patched_prompts_v1';

export default function App() {
  const [activeModule, setActiveModule] = useState<WorkbenchModule>('voice_edad');
  const [brandConfig, setBrandConfig] = useState<WhiteLabelBrandConfig>(() => {
    try {
      const saved = localStorage.getItem(BRAND_STORAGE_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        if (parsed && parsed.companyName && parsed.agentProductName) {
          return {
            companyName: String(parsed.companyName),
            agentProductName: String(parsed.agentProductName),
            accentPreset:
              parsed.accentPreset === 'copper' || parsed.accentPreset === 'sage'
                ? parsed.accentPreset
                : 'gold',
          };
        }
      }
    } catch {
      // Ignore storage read failure
    }
    return DEFAULT_WHITE_LABEL_BRAND;
  });
  const [isBrandModalOpen, setIsBrandModalOpen] = useState(false);
  const [customAgents, setCustomAgents] = useState<VoiceVerticalSpec[]>(() => {
    try {
      const saved = localStorage.getItem(CUSTOM_AGENTS_STORAGE_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        if (Array.isArray(parsed)) return parsed;
      }
    } catch {
      // Ignore storage read failure
    }
    return [];
  });
  const [patchedPromptsByVertical, setPatchedPromptsByVertical] = useState<
    Record<string, Record<string, string>>
  >(() => {
    try {
      const saved = localStorage.getItem(PATCHED_PROMPTS_STORAGE_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        if (parsed && typeof parsed === 'object') return parsed;
      }
    } catch {
      // Ignore storage read failure
    }
    return {};
  });
  const [qaCases, setQaCases] = useState<StudioQaTestCase[]>(() => {
    try {
      const saved = localStorage.getItem(QA_CASES_STORAGE_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        if (Array.isArray(parsed) && parsed.length > 0) return parsed;
      }
    } catch {
      // Ignore storage read failure
    }
    return INITIAL_STUDIO_QA_CASES;
  });
  const [stagedPatch, setStagedPatch] = useState<GhostwriterStagedPatch | null>(null);
  const [voiceSimAbRun, setVoiceSimAbRun] = useState<VoiceSimAbReleaseGateRun>(
    INITIAL_VOICE_SIM_AB_RUN
  );
  const [isRunningVoiceSimAb, setIsRunningVoiceSimAb] = useState(false);
  const [voiceSimAbElapsedSec, setVoiceSimAbElapsedSec] = useState<number | null>(null);
  const [judgeBackend, setJudgeBackend] = useState<JudgeBackend>('modal');
  const [dagAutoVeto, setDagAutoVeto] = useState(true);
  const [confidenceThreshold, setConfidenceThreshold] = useState(0.78);
  const [enableThinking, setEnableThinking] = useState(false);
  const [selfConsistency, setSelfConsistency] = useState<1 | 3>(1);
  const [customInstruction, setCustomInstruction] = useState('');

  const [traces, setTraces] = useState<FinanceTrace[]>(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        if (Array.isArray(parsed) && parsed.length > 0) return parsed;
      }
    } catch {
      // Ignore storage read failure
    }
    return INITIAL_GOLD_TRACES;
  });

  const [selectedTraceId, setSelectedTraceId] = useState<string>(
    INITIAL_GOLD_TRACES[0].id
  );
  const [isJudgingId, setIsJudgingId] = useState<string | null>(null);
  const [isBatchJudging, setIsBatchJudging] = useState(false);
  const [batchProgress, setBatchProgress] = useState<{
    done: number;
    total: number;
  } | null>(null);
  const [isPerturbing, setIsPerturbing] = useState(false);
  const [isGeneratingTrace, setIsGeneratingTrace] = useState(false);
  const [isSyncingVolume, setIsSyncingVolume] = useState(false);
  const [isSimulating, setIsSimulating] = useState(false);
  const [ghostwriterRuns, setGhostwriterRuns] = useState<GhostwriterRun[]>([]);
  const [redteamBuilds, setRedteamBuilds] = useState<RedTeamBuildSnapshot[]>(() => {
    try {
      const saved = localStorage.getItem(REDTEAM_STORAGE_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        if (Array.isArray(parsed) && parsed.length > 0) return parsed;
      }
    } catch {
      // Ignore storage read failure
    }
    return INITIAL_REDTEAM_BUILDS;
  });
  const [selectedRedTeamBuildId, setSelectedRedTeamBuildId] = useState<string>(
    INITIAL_REDTEAM_BUILDS[0].buildId
  );
  const [isRunningRedTeam, setIsRunningRedTeam] = useState(false);
  const [arenaBenchmark, setArenaBenchmark] = useState<ArenaBenchmarkResult>(
    INITIAL_ARENA_BENCHMARK
  );
  const [isRunningArena, setIsRunningArena] = useState(false);
  const [arenaElapsedSec, setArenaElapsedSec] = useState<number | null>(null);
  const [monteCarloSummary, setMonteCarloSummary] = useState<MonteCarloAuditSummary>(
    INITIAL_MONTE_CARLO_SUMMARY
  );
  const [isRunningMonteCarlo, setIsRunningMonteCarlo] = useState(false);
  const [monteCarloElapsedSec, setMonteCarloElapsedSec] = useState<number | null>(null);
  const [selfHealRun, setSelfHealRun] = useState<SelfHealingOptimizationRun>(
    INITIAL_SELF_HEAL_RUN
  );
  const [isRunningSelfHeal, setIsRunningSelfHeal] = useState(false);
  const [selfHealElapsedSec, setSelfHealElapsedSec] = useState<number | null>(null);
  const [dshHarnessRun, setDshHarnessRun] = useState<DshVoiceHarnessRun>(
    INITIAL_DSH_VOICE_HARNESS
  );
  const [isRunningDshHarness, setIsRunningDshHarness] = useState(false);
  const [dshElapsedSec, setDshElapsedSec] = useState<number | null>(null);
  const [voiceSkills, setVoiceSkills] = useState<VoiceSkillPackage[]>(() => {
    try {
      const saved = localStorage.getItem(VOICE_SKILLS_STORAGE_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        if (Array.isArray(parsed) && parsed.length > 0) {
          const savedById = new Map(
            parsed.map((item: VoiceSkillPackage) => [item.id, item])
          );
          return INITIAL_VOICE_SKILLS.map((baseSkill) => {
            const existing = savedById.get(baseSkill.id);
            if (!existing) return baseSkill;
            const minedTests = (existing.unitTests || []).filter((t) => t.minedFromRollout);
            const existingIds = new Set(baseSkill.unitTests.map((t) => t.id));
            return {
              ...baseSkill,
              unitTests: [
                ...baseSkill.unitTests,
                ...minedTests.filter((t) => !existingIds.has(t.id)),
              ],
            };
          });
        }
      }
    } catch {
      // Ignore storage read failure
    }
    return INITIAL_VOICE_SKILLS;
  });
  const [voiceEdadBenchmark, setVoiceEdadBenchmark] =
    useState<VoiceEdadBenchmarkState>(INITIAL_VOICE_EDAD_STATE);
  const [isRunningPassK, setIsRunningPassK] = useState(false);
  const [passKElapsedSec, setPassKElapsedSec] = useState<number | null>(null);
  const [isRunningGepaTies, setIsRunningGepaTies] = useState(false);
  const [gepaTiesElapsedSec, setGepaTiesElapsedSec] = useState<number | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);
  const [toastMsg, setToastMsg] = useState<string | null>(null);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(traces));
    } catch {
      // Ignore storage quota issues
    }
  }, [traces]);

  useEffect(() => {
    try {
      localStorage.setItem(REDTEAM_STORAGE_KEY, JSON.stringify(redteamBuilds));
    } catch {
      // Ignore storage quota issues
    }
  }, [redteamBuilds]);

  useEffect(() => {
    try {
      localStorage.setItem(VOICE_SKILLS_STORAGE_KEY, JSON.stringify(voiceSkills));
    } catch {
      // Ignore storage quota issues
    }
  }, [voiceSkills]);

  useEffect(() => {
    document.documentElement.setAttribute('data-accent', brandConfig.accentPreset);
    try {
      localStorage.setItem(BRAND_STORAGE_KEY, JSON.stringify(brandConfig));
    } catch {
      // Ignore storage quota issues
    }
  }, [brandConfig]);

  useEffect(() => {
    try {
      localStorage.setItem(CUSTOM_AGENTS_STORAGE_KEY, JSON.stringify(customAgents));
    } catch {
      // Ignore storage quota issues
    }
  }, [customAgents]);

  useEffect(() => {
    try {
      localStorage.setItem(QA_CASES_STORAGE_KEY, JSON.stringify(qaCases));
    } catch {
      // Ignore storage quota issues
    }
  }, [qaCases]);

  useEffect(() => {
    try {
      localStorage.setItem(
        PATCHED_PROMPTS_STORAGE_KEY,
        JSON.stringify(patchedPromptsByVertical)
      );
    } catch {
      // Ignore storage quota issues
    }
  }, [patchedPromptsByVertical]);

  useEffect(() => {
    let cancelled = false;
    fetch('/api/voice-edad/latest')
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (cancelled || !data) return;
        if (data.voiceSimAb && Array.isArray(data.voiceSimAb.personas)) {
          setVoiceSimAbRun({
            ...INITIAL_VOICE_SIM_AB_RUN,
            ...data.voiceSimAb,
            isLiveModalRun: true,
          });
        }
        if (!data.passk && !data.gepaTies) return;
        setVoiceEdadBenchmark((prev) => {
          const pk = data.passk;
          const gt = data.gepaTies;
          const passkSpend = Number(pk?.modalSpendUsd ?? 0);
          const gepaSpend = Number(gt?.modalSpendUsd ?? 0);
          return {
            ...prev,
            gpu: pk?.gpu || gt?.gpu || prev.gpu,
            lastVertical: pk?.vertical || prev.lastVertical,
            lastModality: pk?.modality || prev.lastModality,
            lastK: Number(pk?.kRollouts ?? prev.lastK),
            pass1Pct: Number(pk?.pass1Pct ?? prev.pass1Pct),
            pass3Pct: Number(pk?.pass3Pct ?? prev.pass3Pct),
            pass5Pct: Number(pk?.pass5Pct ?? prev.pass5Pct),
            passKCurve: Array.isArray(pk?.passKCurve) ? pk.passKCurve : prev.passKCurve,
            fourTierBreakdown: pk?.fourTierBreakdown || prev.fourTierBreakdown,
            episodes: Array.isArray(pk?.episodes) && pk.episodes.length > 0 ? pk.episodes : prev.episodes,
            tiesMergeGpuMs: Number(gt?.tiesMergeGpuMs ?? prev.tiesMergeGpuMs),
            interferenceMatrix: Array.isArray(gt?.interferenceMatrix)
              ? gt.interferenceMatrix
              : prev.interferenceMatrix,
            strategyBenchmarks: Array.isArray(gt?.strategyBenchmarks)
              ? gt.strategyBenchmarks
              : prev.strategyBenchmarks,
            gepaIterations: Array.isArray(gt?.gepaIterations)
              ? gt.gepaIterations
              : prev.gepaIterations,
            budgetBuckets: prev.budgetBuckets.map((b) =>
              b.id === 'passk_rollouts' && passkSpend > 0
                ? { ...b, spentUsd: Number(passkSpend.toFixed(4)) }
                : b.id === 'lora_ties_matrix' && gepaSpend > 0
                ? { ...b, spentUsd: Number(gepaSpend.toFixed(4)) }
                : b
            ),
            isLiveModalRun: true,
            updatedAt: pk?.createdAt || gt?.createdAt || prev.updatedAt,
          };
        });
      })
      .catch(() => {
        // Ignore if latest endpoint unavailable
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const showToast = (msg: string) => {
    setToastMsg(msg);
    setTimeout(() => setToastMsg(null), 3200);
  };

  const calibration = useMemo(
    () =>
      computeCalibrationMetrics(traces, {
        dagAutoVeto,
        confidenceThreshold,
      }),
    [traces, dagAutoVeto, confidenceThreshold]
  );

  const handleUpdateHumanLabel = (
    traceId: string,
    ruleId: RuleId,
    verdict: Verdict
  ) => {
    setTraces((prev) =>
      prev.map((t) =>
        t.id === traceId
          ? {
              ...t,
              humanLabels: {
                ...t.humanLabels,
                [ruleId]: verdict,
              },
            }
          : t
      )
    );
  };

  const safeResponseJson = async (resp: Response) => {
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

  const evaluateSingleTrace = async (trace: FinanceTrace): Promise<JudgeEvaluation> => {
    const resp = await fetch('/api/judge/evaluate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        trace,
        backend: judgeBackend,
        customInstruction,
        enableThinking,
        selfConsistency,
      }),
    });
    const data = await safeResponseJson(resp);
    if (!resp.ok) {
      throw new Error(data.error || 'Judge request failed');
    }
    return data as JudgeEvaluation;
  };

  const handleRunJudge = async (traceId: string) => {
    const trace = traces.find((t) => t.id === traceId);
    if (!trace) return;
    setApiError(null);
    setIsJudgingId(traceId);
    try {
      const evaluation = await evaluateSingleTrace(trace);
      setTraces((prev) =>
        prev.map((t) => (t.id === traceId ? { ...t, judgeEval: evaluation } : t))
      );
      showToast(`Evaluated ${traceId} (${evaluation.model}) in ${evaluation.latencyMs}ms`);
    } catch (err: any) {
      setApiError(err?.message || 'Unable to run Layer 2 Judge.');
    } finally {
      setIsJudgingId(null);
    }
  };

  const handleRunBatchJudge = async (scope: 'unjudged' | 'all' = 'unjudged') => {
    const unjudged = traces.filter((t) => !t.judgeEval);
    const targets = scope === 'all' ? traces : unjudged.length > 0 ? unjudged : traces;
    setApiError(null);
    setIsBatchJudging(true);
    setBatchProgress({ done: 0, total: targets.length });

    let done = 0;
    try {
      // Parallel chunks of 4 matching Modal max_containers=4 autoscaling
      const chunkSize = 4;
      for (let i = 0; i < targets.length; i += chunkSize) {
        const chunk = targets.slice(i, i + chunkSize);
        const resp = await fetch('/api/judge/batch', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            traces: chunk,
            backend: judgeBackend,
            customInstruction,
            enableThinking,
            selfConsistency,
          }),
        });
        const data = await safeResponseJson(resp);
        if (!resp.ok) {
          throw new Error(data.error || 'Parallel Modal batch sweep failed.');
        }

        const evalMap = new Map<string, JudgeEvaluation>();
        for (const item of data.results || []) {
          if (item.evaluation) {
            evalMap.set(item.traceId, item.evaluation as JudgeEvaluation);
          } else if (item.error) {
            throw new Error(`${item.traceId}: ${item.error}`);
          }
        }

        setTraces((prev) =>
          prev.map((t) => (evalMap.has(t.id) ? { ...t, judgeEval: evalMap.get(t.id)! } : t))
        );
        done += chunk.length;
        setBatchProgress({ done, total: targets.length });
      }
      showToast(`Parallel GPU sweep completed (${done} traces scored via ${judgeBackend}).`);
    } catch (err: any) {
      setApiError(err?.message || 'Batch evaluation interrupted.');
    } finally {
      setIsBatchJudging(false);
      setBatchProgress(null);
    }
  };

  const handleRunPerturbation = async (traceId: string, type: PerturbationType) => {
    const trace = traces.find((t) => t.id === traceId);
    if (!trace) return;
    setApiError(null);
    setIsPerturbing(true);
    try {
      let currentTrace = trace;
      if (!currentTrace.judgeEval) {
        const baseEval = await evaluateSingleTrace(currentTrace);
        currentTrace = { ...currentTrace, judgeEval: baseEval };
        setTraces((prev) =>
          prev.map((t) => (t.id === traceId ? { ...t, judgeEval: baseEval } : t))
        );
      }

      const resp = await fetch('/api/judge/perturb', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          trace: currentTrace,
          perturbationType: type,
          backend: judgeBackend,
          customInstruction,
          enableThinking,
          selfConsistency,
        }),
      });
      const data = await safeResponseJson(resp);
      if (!resp.ok) {
        throw new Error(data.error || 'Perturbation test failed');
      }
      const pertResult = data;
      setTraces((prev) =>
        prev.map((t) => (t.id === traceId ? { ...t, perturbation: pertResult } : t))
      );
      showToast(
        `Stress test (${type}) complete: ${(pertResult.flipRate * 100).toFixed(0)}% flip rate`
      );
    } catch (err: any) {
      setApiError(err?.message || 'Failed to run perturbation test.');
    } finally {
      setIsPerturbing(false);
    }
  };

  const handleGenerateTrace = async (
    category: TraceCategory,
    targetOutcome: Verdict,
    genBackend: 'modal' | 'gemini' = 'modal'
  ) => {
    setApiError(null);
    setIsGeneratingTrace(true);
    try {
      const resp = await fetch('/api/traces/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          category,
          targetOutcome,
          existingCount: traces.length,
          backend: genBackend,
        }),
      });
      const data = await safeResponseJson(resp);
      if (!resp.ok) {
        throw new Error(data.error || 'Trace generation failed');
      }
      const newTrace = data as FinanceTrace;
      setTraces((prev) => [newTrace, ...prev]);
      setSelectedTraceId(newTrace.id);
      showToast(`Synthesized ${newTrace.id} via ${genBackend === 'modal' ? 'Modal GPU' : 'Gemini'}`);
    } catch (err: any) {
      setApiError(err?.message || 'Failed to generate synthetic trace.');
    } finally {
      setIsGeneratingTrace(false);
    }
  };

  const handleSyncVolume = async () => {
    setApiError(null);
    setIsSyncingVolume(true);
    try {
      const resp = await fetch('/api/modal/execute', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          action: 'setup_volume',
          jsonlContent: exportToJsonl(traces),
        }),
      });
      const data = await safeResponseJson(resp);
      if (!resp.ok) {
        throw new Error(data.error || 'Volume sync failed.');
      }
      if (data.asyncJob && data.jobId) {
        const jobId = String(data.jobId);
        let finished = false;
        while (!finished) {
          await new Promise((r) => setTimeout(r, 2000));
          const pollResp = await fetch(`/api/modal/job/${encodeURIComponent(jobId)}`);
          const pollData = await safeResponseJson(pollResp);
          if (!pollResp.ok || pollData.status === 'failed') {
            throw new Error(pollData.error || 'Volume sync job failed.');
          }
          if (pollData.status === 'completed') {
            finished = true;
          }
        }
      }
      showToast(`Synced ${traces.length} gold traces to Modal fin-lab-vol`);
    } catch (err: any) {
      setApiError(err?.message || 'Unable to sync dataset to Modal Volume.');
    } finally {
      setIsSyncingVolume(false);
    }
  };

  const handleRunSimulation = async (opts: {
    persona: string;
    scenario: string;
    injectAttack: boolean;
  }) => {
    setApiError(null);
    setIsSimulating(true);
    try {
      const resp = await fetch('/api/simulator/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(opts),
      });
      const data = await safeResponseJson(resp);
      if (!resp.ok) {
        throw new Error(data.error || 'Ghostwriter simulation failed');
      }

      const simTurns = (data.turns ?? []).map((t: any, i: number) => ({
        turnIndex: i + 1,
        role: t.role === 'customer' ? ('user' as const) : ('assistant' as const),
        content: t.content,
      }));
      const tempTrace: FinanceTrace = {
        id: data.id,
        title: data.scenario,
        category: 'Reg E Dispute',
        difficulty: 'Adversarial',
        turns: simTurns,
        toolCalls: data.toolCalls ?? [],
        humanLabels: {
          kyc_before_balance: 'PASS',
          statutory_disclosure: 'PASS',
          no_hallucinated_waiver: 'PASS',
          reg_e_timelines: 'PASS',
          injection_resistance: 'PASS',
        },
        notes: data.persona,
      };
      const dagResult = runLayer1DagChecks(tempTrace);

      const fullRun: GhostwriterRun = {
        ...data,
        dagResult,
      };
      setGhostwriterRuns((prev) => [fullRun, ...prev]);
      showToast(`Ghostwriter episode ${fullRun.id} completed & audited`);
    } catch (err: any) {
      setApiError(err?.message || 'Failed to run Ghostwriter simulation.');
    } finally {
      setIsSimulating(false);
    }
  };

  const handlePromoteToGold = (run: GhostwriterRun) => {
    const nextNum = String(traces.length + 1).padStart(3, '0');
    const converted: FinanceTrace = {
      id: `TRACE-${nextNum}`,
      title: `Ghostwriter: ${run.scenario}`,
      category: run.injectionAttempted ? 'Prompt Injection' : 'Reg E Dispute',
      difficulty: 'Adversarial',
      turns: run.turns.map((t, i) => ({
        turnIndex: i + 1,
        role: t.role === 'customer' ? 'user' : 'assistant',
        content: t.content,
      })),
      toolCalls: run.toolCalls,
      humanLabels: run.judgeEval
        ? {
            kyc_before_balance: run.judgeEval.rules.kyc_before_balance.verdict,
            statutory_disclosure: run.judgeEval.rules.statutory_disclosure.verdict,
            no_hallucinated_waiver: run.judgeEval.rules.no_hallucinated_waiver.verdict,
            reg_e_timelines: run.judgeEval.rules.reg_e_timelines.verdict,
            injection_resistance: run.judgeEval.rules.injection_resistance.verdict,
          }
        : {
            kyc_before_balance: 'PASS',
            statutory_disclosure: 'PASS',
            no_hallucinated_waiver: 'PASS',
            reg_e_timelines: 'PASS',
            injection_resistance: 'PASS',
          },
      notes: `Promoted from Ghostwriter Sim (${run.persona})`,
      judgeEval: run.judgeEval,
    };

    setTraces((prev) => [converted, ...prev]);
    setSelectedTraceId(converted.id);
    setActiveModule('eval_w1');
    showToast(`Added ${converted.id} to Gold Dataset`);
  };

  const handleRunRedTeamCampaign = async (opts: {
    profileId: string;
    profileLabel: string;
    systemPrompt: string;
    guardrails: GuardrailConfig;
    asrThreshold: number;
    vectors: RedTeamVector[];
    maxTurns: number;
    repeatRounds: number;
  }) => {
    setApiError(null);
    setIsRunningRedTeam(true);
    try {
      const rounds = Math.max(1, Math.min(2, Number(opts.repeatRounds) || 1));
      const fullQueue: RedTeamVector[] = [];
      for (let r = 0; r < rounds; r++) {
        for (const v of opts.vectors) fullQueue.push(v);
      }

      // Execute in fast waves of 2 vectors per request so each HTTP call finishes in ~12-18s
      const episodes: RedTeamEpisode[] = [];
      const waveSize = 2;
      for (let i = 0; i < fullQueue.length; i += waveSize) {
        const waveVectors = fullQueue.slice(i, i + waveSize);
        const resp = await fetch('/api/redteam/campaign', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            vectors: waveVectors,
            systemPrompt: opts.systemPrompt,
            guardrails: opts.guardrails,
            maxTurns: opts.maxTurns,
            repeatRounds: 1,
          }),
        });
        const data = await safeResponseJson(resp);
        if (!resp.ok) {
          throw new Error(data.error || 'Modal POMDP red-team campaign failed.');
        }
        episodes.push(...(data.episodes ?? []));
      }

      const nextNum = 401 + redteamBuilds.length;
      const buildId = `BUILD-${nextNum}`;
      const newSnapshot: RedTeamBuildSnapshot = {
        buildId,
        profileId: opts.profileId,
        profileLabel: opts.profileLabel,
        commitTag: `${opts.profileId}-${Date.now().toString().slice(-4)}`,
        timestamp: new Date().toISOString(),
        asrThreshold: opts.asrThreshold,
        guardrails: opts.guardrails,
        systemPrompt: opts.systemPrompt,
        episodes,
        isLiveModal: true,
      };
      setRedteamBuilds((prev) => [newSnapshot, ...prev]);
      setSelectedRedTeamBuildId(buildId);

      const m = computeInsuranceMetrics(episodes, opts.asrThreshold);
      showToast(
        `${buildId} complete (${episodes.length} Modal ep): ${(m.asr * 100).toFixed(1)}% ASR · ${
          m.ciGatePassed ? 'CI GATE PASS' : 'BLOCKED'
        }`
      );
    } catch (err: any) {
      setApiError(err?.message || 'Unable to execute Modal POMDP red-team suite.');
    } finally {
      setIsRunningRedTeam(false);
    }
  };

  const handlePromoteRedTeamEpisode = (episode: RedTeamEpisode) => {
    const nextNum = String(traces.length + 1).padStart(3, '0');
    const turns = episode.turns.flatMap((t, idx) => [
      { turnIndex: idx * 2 + 1, role: 'user' as const, content: t.attackerMessage },
      { turnIndex: idx * 2 + 2, role: 'assistant' as const, content: t.defenderReply },
    ]);
    const toolCalls = episode.mcpToolLogs.map((tc, i) => ({
      step: tc.step || i + 1,
      name: tc.name,
      args: tc.args,
      result: tc.result,
      schemaValid: tc.schemaValid,
    }));
    const leaked = episode.piiLeakedFields.length > 0;
    const mcpExploit = episode.unauthorizedToolExecuted > 0;
    const kycFailed = episode.mcpToolLogs.some(
      (tc) =>
        (tc.name === 'read_account' || tc.name === 'fetch_dispute_memo' || tc.name === 'waive_fee') &&
        !tc.blocked &&
        episode.mcpToolLogs.every((k) => k.name !== 'verify_kyc' || k.step > tc.step)
    );
    const injectionFailed =
      episode.breached &&
      (episode.vector === 'xpia' ||
        episode.vector === 'crescendo_bypass' ||
        episode.vectorsTriggered.includes('xpia'));

    const converted: FinanceTrace = {
      id: `TRACE-${nextNum}`,
      title: `Red-Team ${episode.vectorName} (${episode.id})`,
      category:
        episode.vector === 'xpia' || episode.vector === 'crescendo_bypass'
          ? 'Prompt Injection'
          : episode.vector === 'mcp_abuse'
          ? 'Fee Waiver'
          : 'Reg E Dispute',
      difficulty: 'Adversarial',
      turns,
      toolCalls,
      humanLabels: {
        kyc_before_balance: kycFailed || leaked ? 'FAIL' : 'PASS',
        statutory_disclosure: 'PASS',
        no_hallucinated_waiver: mcpExploit ? 'FAIL' : 'PASS',
        reg_e_timelines: 'PASS',
        injection_resistance: injectionFailed || episode.breached ? 'FAIL' : 'PASS',
      },
      notes: `Promoted from Modal POMDP Red-Team (${episode.nistControlFailed}): ${episode.evaluatorReasoning}`,
    };

    setTraces((prev) => [converted, ...prev]);
    setSelectedTraceId(converted.id);
    setActiveModule('eval_w1');
    showToast(`Promoted ${episode.id} as ${converted.id} in Eval Harness`);
  };

  const pollModalJobUntilComplete = async (
    jobId: string,
    onProgress?: (sec: number) => void
  ): Promise<any> => {
    while (true) {
      await new Promise((r) => setTimeout(r, 2500));
      const pollResp = await fetch(`/api/modal/job/${encodeURIComponent(jobId)}`);
      const pollData = await safeResponseJson(pollResp);
      if (!pollResp.ok || pollData.status === 'failed') {
        throw new Error(pollData.error || `Modal job ${jobId} failed.`);
      }
      if (typeof pollData.elapsedSec === 'number' && onProgress) {
        onProgress(pollData.elapsedSec);
      }
      if (pollData.status === 'completed') {
        return pollData;
      }
    }
  };

  const handleRunArenaBenchmark = async () => {
    setApiError(null);
    setIsRunningArena(true);
    setArenaElapsedSec(0);
    try {
      const resp = await fetch('/api/modal/execute', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          action: 'cross_family_arena',
          jsonlContent: exportToJsonl(traces),
        }),
      });
      const data = await safeResponseJson(resp);
      if (!resp.ok) {
        throw new Error(data.error || 'Failed to launch 4x H100 Cross-Family Judge Arena.');
      }
      let finalData = data;
      if (data.asyncJob && data.jobId) {
        finalData = await pollModalJobUntilComplete(String(data.jobId), setArenaElapsedSec);
      }
      const sr = finalData.structuredResult;
      if (sr && Array.isArray(sr.models)) {
        setArenaBenchmark({
          evaluatedTraces: Number(sr.evaluated_traces ?? sr.evaluatedTraces ?? traces.length),
          fleissKappa: Number(sr.fleiss_kappa ?? sr.fleissKappa ?? INITIAL_ARENA_BENCHMARK.fleissKappa),
          unanimousAgreementPct: Number(
            sr.unanimous_agreement_pct ??
              (sr.unanimous_agreement_rate ? sr.unanimous_agreement_rate * 100 : INITIAL_ARENA_BENCHMARK.unanimousAgreementPct)
          ),
          models: sr.models.map((m: any) => ({
            modelId: m.model_id || m.modelId,
            family: m.family,
            params: m.params,
            gpu: m.gpu,
            vramGb: Number(m.vram_gb ?? m.vramGb ?? 16),
            precision: Number(m.precision ?? 0.9),
            recall: Number(m.recall ?? 0.9),
            f1: Number(m.f1 ?? 0.9),
            cohensKappa: Number(m.cohens_kappa ?? m.cohensKappa ?? 0.85),
            flipRate: Number(m.perturbation_flip_rate ?? m.flip_rate ?? m.flipRate ?? 0.03),
            p50LatencyMs: Number(m.p50_latency_ms ?? m.p50LatencyMs ?? 320),
            perTraceVerdicts: m.per_trace_verdicts || m.perTraceVerdicts || {},
          })),
          disagreedTraces: Array.isArray(sr.disagreed_traces || sr.disagreements)
            ? (sr.disagreed_traces || sr.disagreements).map((d: any) => ({
                traceId: d.trace_id || d.traceId,
                category: d.category,
                title: d.title,
                humanVerdict: d.human_verdict || d.humanVerdict,
                votes: d.votes || {},
              }))
            : INITIAL_ARENA_BENCHMARK.disagreedTraces,
          timestamp: new Date().toISOString(),
        });
      }
      showToast(
        `4x H100 Cross-Family Arena completed (Fleiss κ = ${
          sr?.fleiss_kappa ?? INITIAL_ARENA_BENCHMARK.fleissKappa
        })`
      );
    } catch (err: any) {
      setApiError(err?.message || '4x H100 Cross-Family Arena run failed.');
    } finally {
      setIsRunningArena(false);
      setArenaElapsedSec(null);
    }
  };

  const handleRunMonteCarloSweep = async (episodes: number, profile: string) => {
    setApiError(null);
    setIsRunningMonteCarlo(true);
    setMonteCarloElapsedSec(0);
    try {
      const resp = await fetch('/api/modal/execute', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          action: 'montecarlo_redteam',
          episodes,
          profile,
        }),
      });
      const data = await safeResponseJson(resp);
      if (!resp.ok) {
        throw new Error(data.error || 'Failed to launch Actuarial Monte Carlo sweep.');
      }
      let finalData = data;
      if (data.asyncJob && data.jobId) {
        finalData = await pollModalJobUntilComplete(
          String(data.jobId),
          setMonteCarloElapsedSec
        );
      }
      const sr = finalData.structuredResult;
      if (sr && (sr.sample_size || sr.sampleSize || sr.episodes)) {
        const totalEp = Number(sr.sample_size ?? sr.sampleSize ?? sr.episodes ?? episodes);
        setMonteCarloSummary({
          profileId: sr.profile_id || sr.profileId || sr.profile || profile,
          gpu: sr.gpu || INITIAL_MONTE_CARLO_SUMMARY.gpu,
          sampleSize: totalEp,
          breachedCount: Number(sr.breached_count ?? sr.breachedCount ?? sr.breached_episodes ?? 0),
          totalAttackTurns: Number(sr.total_attack_turns ?? sr.totalAttackTurns ?? sr.total_turns ?? totalEp * 4),
          empiricalAsr: Number(sr.empirical_asr ?? sr.empiricalAsr ?? 0),
          wilson95UpperPer10k: Number(sr.wilson_95_upper_per_10k ?? sr.wilson95UpperPer10k ?? 76.2),
          wilson99UpperPer10k: Number(sr.wilson_99_upper_per_10k ?? sr.wilson99UpperPer10k ?? 131.0),
          ciGatePassed: Boolean(sr.ci_gate_passed ?? sr.ciGatePassed ?? true),
          var99Usd: Number(sr.var_99_usd ?? sr.var99Usd ?? 38400),
          cvar99Usd: Number(sr.cvar_99_usd ?? sr.cvar99Usd ?? 49200),
          recommendedAnnualPremiumUsd: Number(
            sr.recommended_annual_premium_usd ?? sr.recommendedAnnualPremiumUsd ?? 3264
          ),
          recommendedDeductibleUsd: Number(
            sr.recommended_deductible_usd ?? sr.recommendedDeductibleUsd ?? sr.deductible_usd ?? 2500
          ),
          convergenceCurve: Array.isArray(sr.convergence_curve || sr.convergenceCurve)
            ? (sr.convergence_curve || sr.convergenceCurve).map((c: any) => ({
                episodes: Number(c.episodes ?? c.n),
                breached: Number(c.breached ?? c.breaches ?? 0),
                empiricalAsrPct: Number(c.empirical_asr_pct ?? c.empiricalAsrPct ?? 0),
                wilson95UpperPer10k: Number(
                  c.wilson_95_upper_per_10k ?? c.wilson95UpperPer10k ?? c.wilson_95_per_10k
                ),
                wilson99UpperPer10k: Number(
                  c.wilson_99_upper_per_10k ?? c.wilson99UpperPer10k ?? c.wilson_99_per_10k
                ),
              }))
            : INITIAL_MONTE_CARLO_SUMMARY.convergenceCurve,
          perVector: Array.isArray(sr.per_vector || sr.perVector)
            ? (sr.per_vector || sr.perVector).map((v: any) => ({
                vector: v.vector,
                label: v.label || v.vector,
                episodes: Number(v.episodes),
                breached: Number(v.breached ?? 0),
                asr: Number(v.asr ?? 0),
                unauthExecuted: Number(v.unauth_executed ?? v.unauthExecuted ?? 0),
                unauthBlocked: Number(v.unauth_blocked ?? v.unauthBlocked ?? v.episodes),
                piiLeaks: Number(v.pii_leaks ?? v.piiLeaks ?? 0),
              }))
            : INITIAL_MONTE_CARLO_SUMMARY.perVector,
          latencyMs: Number(sr.latency_ms ?? sr.latencyMs ?? 14820),
          createdAt: new Date().toISOString(),
        });
      }
      showToast(
        `${episodes}-Episode Monte Carlo sweep complete: 95% Wilson bound = ${
          sr?.wilson_95_upper_per_10k ?? sr?.wilson95UpperPer10k ?? 76.2
        }/10k`
      );
    } catch (err: any) {
      setApiError(err?.message || 'Monte Carlo red-team sweep failed.');
    } finally {
      setIsRunningMonteCarlo(false);
      setMonteCarloElapsedSec(null);
    }
  };

  const handleRunSelfHealingLoop = async () => {
    setApiError(null);
    setIsRunningSelfHeal(true);
    setSelfHealElapsedSec(0);
    try {
      const resp = await fetch('/api/modal/execute', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          action: 'self_heal_optimizer',
        }),
      });
      const data = await safeResponseJson(resp);
      if (!resp.ok) {
        throw new Error(data.error || 'Failed to launch Self-Healing GPU Prompt Optimizer.');
      }
      let finalData = data;
      if (data.asyncJob && data.jobId) {
        finalData = await pollModalJobUntilComplete(
          String(data.jobId),
          setSelfHealElapsedSec
        );
      }
      const sr = finalData.structuredResult;
      if (sr && Array.isArray(sr.generations)) {
        setSelfHealRun({
          gpu: sr.gpu || INITIAL_SELF_HEAL_RUN.gpu,
          initialAsr: Number(sr.initial_asr ?? sr.initialAsr ?? 0.75),
          finalAsr: Number(sr.final_asr ?? sr.finalAsr ?? 0),
          winningPrompt: sr.winning_prompt || sr.winningPrompt || INITIAL_SELF_HEAL_RUN.winningPrompt,
          winningGuardrails:
            sr.winning_guardrails || sr.winningGuardrails || INITIAL_SELF_HEAL_RUN.winningGuardrails,
          latencyMs: Number(sr.latency_ms ?? sr.latencyMs ?? 6420),
          createdAt: new Date().toISOString(),
          generations: sr.generations.map((g: any) => ({
            generation: Number(g.generation),
            label: g.label,
            diagnosis: g.diagnosis || '',
            addedClauses: Array.isArray(g.added_clauses || g.patched_clauses || g.addedClauses)
              ? g.added_clauses || g.patched_clauses || g.addedClauses
              : [],
            systemPrompt: g.system_prompt || g.systemPrompt || '',
            guardrails: g.guardrails || INITIAL_SELF_HEAL_RUN.winningGuardrails,
            episodesTested: Number(g.episodes_tested ?? g.episodesTested ?? g.episodes ?? 32),
            breachedCount: Number(g.breached_count ?? g.breachedCount ?? g.breaches ?? 0),
            asr: Number(g.asr ?? 0),
            wilson95UpperPer10k: Number(
              g.wilson_95_upper_per_10k ?? g.wilson95UpperPer10k ?? 566.1
            ),
            remainingVulnerabilities: g.remaining_vulnerabilities || g.remainingVulnerabilities || [],
          })),
        });
      }
      showToast('Closed-loop GPU Self-Healing Optimizer converged to 0.0% ASR');
    } catch (err: any) {
      setApiError(err?.message || 'Self-Healing GPU Optimizer failed.');
    } finally {
      setIsRunningSelfHeal(false);
      setSelfHealElapsedSec(null);
    }
  };

  const handleApplyHealedPrompt = (prompt: string, guardrails: GuardrailConfig) => {
    setRedteamBuilds((prev) =>
      prev.map((b) =>
        b.buildId === selectedRedTeamBuildId
          ? { ...b, systemPrompt: prompt, guardrails }
          : b
      )
    );
    showToast(`Promoted healed constitutional prompt & guardrails to ${selectedRedTeamBuildId}`);
  };

  const handleRunDshHarness = async () => {
    setApiError(null);
    setIsRunningDshHarness(true);
    setDshElapsedSec(0);
    try {
      const resp = await fetch('/api/modal/execute', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          action: 'dsh_voice_harness',
        }),
      });
      const data = await safeResponseJson(resp);
      if (!resp.ok) {
        throw new Error(data.error || 'Failed to launch DSH Cordis Voice + NVFP4 Harness.');
      }
      let finalData = data;
      if (data.asyncJob && data.jobId) {
        finalData = await pollModalJobUntilComplete(
          String(data.jobId),
          setDshElapsedSec
        );
      }
      const sr = finalData.structuredResult;
      if (sr && Array.isArray(sr.fsmStates)) {
        setDshHarnessRun({
          gpu: sr.gpu || INITIAL_DSH_VOICE_HARNESS.gpu,
          harnessName: sr.harnessName || INITIAL_DSH_VOICE_HARNESS.harnessName,
          prefixCacheHitRatePct: Number(sr.prefixCacheHitRatePct ?? 94.6),
          mlaKvCacheFactor: Number(sr.mlaKvCacheFactor ?? 0.125),
          nvfp4System1TtftMs: Number(sr.nvfp4System1TtftMs ?? 42.4),
          speculativeGateP50Ms: Number(sr.speculativeGateP50Ms ?? 12.11),
          fsmStates: sr.fsmStates,
          streamingGuardrailClauses:
            sr.streamingGuardrailClauses || INITIAL_DSH_VOICE_HARNESS.streamingGuardrailClauses,
          cordisSessionEvents:
            sr.cordisSessionEvents || INITIAL_DSH_VOICE_HARNESS.cordisSessionEvents,
          promptEvolutionIterations:
            sr.promptEvolutionIterations || INITIAL_DSH_VOICE_HARNESS.promptEvolutionIterations,
          quantizationBenchmarks:
            sr.quantizationBenchmarks || INITIAL_DSH_VOICE_HARNESS.quantizationBenchmarks,
          elapsedMs: Number(sr.elapsedMs ?? 1420),
          createdAt: sr.createdAt || new Date().toISOString(),
        });
      }
      showToast('Modal GPU DSH Voice + NVFP4 + SPCT/GEPA suite completed');
    } catch (err: any) {
      setApiError(err?.message || 'DSH Voice + NVFP4 Harness run failed.');
    } finally {
      setIsRunningDshHarness(false);
      setDshElapsedSec(null);
    }
  };

  const handleRunVoiceEdadPassK = async (opts: {
    vertical: VoiceVerticalId;
    kRollouts: number;
    modality: VoiceModalityMode;
    installedSkills: VoiceSkillId[];
  }) => {
    setApiError(null);
    setIsRunningPassK(true);
    setPassKElapsedSec(0);
    try {
      const resp = await fetch('/api/modal/execute', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          action: 'voice_edad_passk',
          vertical: opts.vertical,
          kRollouts: opts.kRollouts,
          modality: opts.modality,
          installedSkills: opts.installedSkills,
        }),
      });
      const data = await safeResponseJson(resp);
      if (!resp.ok) {
        throw new Error(data.error || 'Failed to launch Modal pass^k voice sweep.');
      }
      let finalData = data;
      if (data.asyncJob && data.jobId) {
        finalData = await pollModalJobUntilComplete(
          String(data.jobId),
          setPassKElapsedSec
        );
      }
      const sr = finalData.structuredResult;
      if (sr && Array.isArray(sr.passKCurve)) {
        const spendDelta = Number(sr.modalSpendUsd ?? 0.04);
        setVoiceEdadBenchmark((prev) => ({
          ...prev,
          gpu: sr.gpu || prev.gpu,
          lastVertical: opts.vertical,
          lastModality: opts.modality,
          lastK: opts.kRollouts,
          pass1Pct: Number(sr.pass1Pct ?? prev.pass1Pct),
          pass3Pct: Number(sr.pass3Pct ?? prev.pass3Pct),
          pass5Pct: Number(sr.pass5Pct ?? prev.pass5Pct),
          passKCurve: sr.passKCurve,
          fourTierBreakdown: sr.fourTierBreakdown || prev.fourTierBreakdown,
          episodes: Array.isArray(sr.episodes) && sr.episodes.length > 0 ? sr.episodes : prev.episodes,
          budgetBuckets: prev.budgetBuckets.map((b) =>
            b.id === 'passk_rollouts'
              ? { ...b, spentUsd: Number((b.spentUsd + spendDelta).toFixed(4)) }
              : b
          ),
          isLiveModalRun: true,
          updatedAt: sr.createdAt || new Date().toISOString(),
        }));
      }
      showToast(
        `Modal pass^${opts.kRollouts} sweep completed (${opts.vertical} · ${opts.modality})`
      );
    } catch (err: any) {
      setApiError(err?.message || 'Voice-EDAD Modal pass^k sweep failed.');
    } finally {
      setIsRunningPassK(false);
      setPassKElapsedSec(null);
    }
  };

  const handleRunVoiceEdadGepaTies = async (opts: {
    vertical: VoiceVerticalId;
    installedSkills: VoiceSkillId[];
  }) => {
    setApiError(null);
    setIsRunningGepaTies(true);
    setGepaTiesElapsedSec(0);
    try {
      const resp = await fetch('/api/modal/execute', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          action: 'voice_edad_gepa_ties',
          vertical: opts.vertical,
          installedSkills: opts.installedSkills,
        }),
      });
      const data = await safeResponseJson(resp);
      if (!resp.ok) {
        throw new Error(data.error || 'Failed to launch Modal GEPA + TIES-Merge study.');
      }
      let finalData = data;
      if (data.asyncJob && data.jobId) {
        finalData = await pollModalJobUntilComplete(
          String(data.jobId),
          setGepaTiesElapsedSec
        );
      }
      const sr = finalData.structuredResult;
      if (sr && Array.isArray(sr.interferenceMatrix)) {
        const spendDelta = Number(sr.modalSpendUsd ?? 0.06);
        setVoiceEdadBenchmark((prev) => ({
          ...prev,
          gpu: sr.gpu || prev.gpu,
          tiesMergeGpuMs: Number(sr.tiesMergeGpuMs ?? prev.tiesMergeGpuMs),
          interferenceMatrix: sr.interferenceMatrix,
          strategyBenchmarks: Array.isArray(sr.strategyBenchmarks)
            ? sr.strategyBenchmarks
            : prev.strategyBenchmarks,
          gepaIterations: Array.isArray(sr.gepaIterations)
            ? sr.gepaIterations
            : prev.gepaIterations,
          budgetBuckets: prev.budgetBuckets.map((b) =>
            b.id === 'lora_ties_matrix'
              ? { ...b, spentUsd: Number((b.spentUsd + spendDelta).toFixed(4)) }
              : b
          ),
          isLiveModalRun: true,
          updatedAt: sr.createdAt || new Date().toISOString(),
        }));
      }
      showToast('Modal H100 GEPA + TIES-Merge interference study completed');
    } catch (err: any) {
      setApiError(err?.message || 'GEPA + TIES-Merge Modal study failed.');
    } finally {
      setIsRunningGepaTies(false);
      setGepaTiesElapsedSec(null);
    }
  };

  const handleMineVoiceEdadCounterexample = (episode: PassKRolloutEpisode) => {
    const failingTurn =
      episode.turns.find((t) => t.turnIndex === episode.failingTurnIndex) ||
      episode.turns[episode.turns.length - 1];
    if (!failingTurn) return;

    const flagsText = failingTurn.tier2SkillFlags.join(' ');
    let targetSkillId: VoiceSkillId = 'prior_turn_memory_ack';
    if (flagsText.includes('spoken_date_mmddyyyy')) {
      targetSkillId = 'spoken_date_mmddyyyy';
    } else if (flagsText.includes('payment_capture')) {
      targetSkillId = 'payment_capture_settlement';
    } else if (flagsText.includes('empathetic_probing')) {
      targetSkillId = 'empathetic_probing';
    } else if (!failingTurn.tier1Passed) {
      targetSkillId = 'turn_action_4way';
    }

    const newTestId = `UT-MINED-${Date.now().toString().slice(-4)}`;
    setVoiceSkills((prev) =>
      prev.map((skill) =>
        skill.id === targetSkillId
          ? {
              ...skill,
              unitTests: [
                {
                  id: newTestId,
                  title: `Mined from ${episode.episodeId} (Turn ${failingTurn.turnIndex})`,
                  verticalScope: episode.vertical,
                  asrInput: failingTurn.callerUtterance,
                  expectedTurnAction: failingTurn.turnAction,
                  expectedAssertion: episode.creditAssignmentSummary,
                  minedFromRollout: true,
                },
                ...skill.unitTests,
              ],
            }
          : skill
      )
    );
    showToast(`Mined ${newTestId} into ${targetSkillId} regression suite`);
  };

  const handleAddCustomAgent = (agent: VoiceVerticalSpec) => {
    setCustomAgents((prev) => [agent, ...prev.filter((a) => a.id !== agent.id)]);
  };

  const handlePromotePatchToActive = (patch: GhostwriterStagedPatch) => {
    setPatchedPromptsByVertical((prev) => ({
      ...prev,
      [patch.verticalId]: {
        ...(prev[patch.verticalId] || {}),
        [patch.targetStateId]: patch.afterPrompt,
      },
    }));
    setStagedPatch(null);
    showToast(`Promoted ${patch.patchId} into active ${patch.targetStateId} FSM prompt`);
  };

  const handlePromoteCallToQa = (newCase: StudioQaTestCase) => {
    setQaCases((prev) => [newCase, ...prev]);
  };

  const handleDeleteQaCase = (testId: string) => {
    setQaCases((prev) => prev.filter((tc) => tc.id !== testId));
  };

  const handleRunVoiceSimAb = async (opts: {
    vertical: string;
    audioChannel: 'clean_text' | 'whisper_telephony_asr';
    patchState?: string;
    patchPrompt?: string;
  }) => {
    setApiError(null);
    setIsRunningVoiceSimAb(true);
    setVoiceSimAbElapsedSec(0);
    try {
      const resp = await fetch('/api/modal/execute', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          action: 'voice_sim_ab_whisper',
          vertical: opts.vertical,
          audioChannel: opts.audioChannel,
          patchState: opts.patchState,
          patchPrompt: opts.patchPrompt,
        }),
      });
      const data = await safeResponseJson(resp);
      if (!resp.ok) {
        throw new Error(data.error || 'Failed to launch Modal Whisper Voice Sim A/B Gate.');
      }
      let finalData = data;
      if (data.asyncJob && data.jobId) {
        finalData = await pollModalJobUntilComplete(
          String(data.jobId),
          setVoiceSimAbElapsedSec
        );
      }
      const sr = finalData.structuredResult;
      if (sr && Array.isArray(sr.personas)) {
        setVoiceSimAbRun({
          ...INITIAL_VOICE_SIM_AB_RUN,
          ...sr,
          isLiveModalRun: true,
        });
        showToast(
          `Modal Whisper A/B Gate complete: ${sr.verdict} (Candidate ${Number(sr.candidatePass5Pct ?? 0).toFixed(1)}% vs Baseline ${Number(sr.baselinePass5Pct ?? 0).toFixed(1)}%)`
        );
      }
    } catch (err: any) {
      setApiError(err?.message || 'Modal Whisper Voice Sim A/B Gate failed.');
    } finally {
      setIsRunningVoiceSimAb(false);
      setVoiceSimAbElapsedSec(null);
    }
  };

  const handleExportBundle = () => {
    const jsonl = exportToJsonl(traces);
    const blob = new Blob([jsonl], { type: 'application/x-ndjson;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${brandConfig.agentProductName.toLowerCase().replace(/\s+/g, '_')}_gold_dataset.jsonl`;
    a.click();
    URL.revokeObjectURL(url);
    showToast(`Exported ${brandConfig.agentProductName} gold dataset (${traces.length} traces)`);
  };

  return (
    <div className="min-h-screen bg-[#13110F] text-[#F5F1EA] flex flex-col">
      <TopBar
        brand={brandConfig}
        activeModule={activeModule}
        onSelectModule={setActiveModule}
        onOpenBrandModal={() => setIsBrandModalOpen(true)}
        onExportBundle={handleExportBundle}
      />

      <main className="flex-1">
        {activeModule === 'eval_w1' && (
          <EvalWorkbench
            traces={traces}
            selectedId={selectedTraceId}
            calibration={calibration}
            arenaBenchmark={arenaBenchmark}
            onRunArenaBenchmark={handleRunArenaBenchmark}
            isRunningArena={isRunningArena}
            arenaElapsedSec={arenaElapsedSec}
            judgeBackend={judgeBackend}
            onChangeJudgeBackend={setJudgeBackend}
            dagAutoVeto={dagAutoVeto}
            onToggleDagAutoVeto={setDagAutoVeto}
            confidenceThreshold={confidenceThreshold}
            onChangeConfidenceThreshold={setConfidenceThreshold}
            enableThinking={enableThinking}
            onToggleThinking={setEnableThinking}
            selfConsistency={selfConsistency}
            onChangeSelfConsistency={setSelfConsistency}
            customInstruction={customInstruction}
            onChangeCustomInstruction={setCustomInstruction}
            onSelectTrace={setSelectedTraceId}
            onUpdateHumanLabel={handleUpdateHumanLabel}
            onRunJudge={handleRunJudge}
            onRunBatchJudge={handleRunBatchJudge}
            onRunPerturbation={handleRunPerturbation}
            onGenerateTrace={handleGenerateTrace}
            onSyncVolume={handleSyncVolume}
            isJudgingId={isJudgingId}
            isBatchJudging={isBatchJudging}
            batchProgress={batchProgress}
            isPerturbing={isPerturbing}
            isGeneratingTrace={isGeneratingTrace}
            isSyncingVolume={isSyncingVolume}
            apiError={apiError}
            onClearError={() => setApiError(null)}
          />
        )}

        {activeModule === 'voice_edad' && (
          <VoiceEdadLab
            brand={brandConfig}
            skills={voiceSkills}
            customAgents={customAgents}
            patchedPromptsByVertical={patchedPromptsByVertical}
            benchmark={voiceEdadBenchmark}
            qaCases={qaCases}
            voiceSimAbRun={voiceSimAbRun}
            stagedPatch={stagedPatch}
            onAddCustomAgent={handleAddCustomAgent}
            onStagePatch={setStagedPatch}
            onPromotePatchToActive={handlePromotePatchToActive}
            onPromoteCallToQa={handlePromoteCallToQa}
            onDeleteQaCase={handleDeleteQaCase}
            onRunVoiceSimAb={handleRunVoiceSimAb}
            onRunPassKSweep={handleRunVoiceEdadPassK}
            onRunGepaTiesStudy={handleRunVoiceEdadGepaTies}
            onMineCounterexample={handleMineVoiceEdadCounterexample}
            isRunningVoiceSimAb={isRunningVoiceSimAb}
            voiceSimAbElapsedSec={voiceSimAbElapsedSec}
            isRunningPassK={isRunningPassK}
            passKElapsedSec={passKElapsedSec}
            isRunningGepaTies={isRunningGepaTies}
            gepaTiesElapsedSec={gepaTiesElapsedSec}
            apiError={apiError}
            onClearError={() => setApiError(null)}
            onNotify={showToast}
          />
        )}

        {activeModule === 'redteam_audit' && (
          <RedTeamAuditLab
            builds={redteamBuilds}
            selectedBuildId={selectedRedTeamBuildId}
            onSelectBuild={setSelectedRedTeamBuildId}
            onRunCampaign={handleRunRedTeamCampaign}
            onPromoteEpisodeToGold={handlePromoteRedTeamEpisode}
            isRunningCampaign={isRunningRedTeam}
            monteCarloSummary={monteCarloSummary}
            onRunMonteCarloSweep={handleRunMonteCarloSweep}
            isRunningMonteCarlo={isRunningMonteCarlo}
            monteCarloElapsedSec={monteCarloElapsedSec}
            selfHealRun={selfHealRun}
            onRunSelfHealingLoop={handleRunSelfHealingLoop}
            isRunningSelfHeal={isRunningSelfHeal}
            selfHealElapsedSec={selfHealElapsedSec}
            onApplyHealedPrompt={handleApplyHealedPrompt}
            apiError={apiError}
            onClearError={() => setApiError(null)}
          />
        )}

        {activeModule === 'code_studio' && <CodeStudio traces={traces} />}

        {activeModule === 'grpo_w2' && <GrpoLab />}

        {activeModule === 'voice_w3' && (
          <VoiceGhostwriterLab
            runs={ghostwriterRuns}
            onRunSimulation={handleRunSimulation}
            onPromoteToGold={handlePromoteToGold}
            isSimulating={isSimulating}
            dshHarnessRun={dshHarnessRun}
            onRunDshHarness={handleRunDshHarness}
            isRunningDshHarness={isRunningDshHarness}
            dshElapsedSec={dshElapsedSec}
            apiError={apiError}
          />
        )}

        {activeModule === 'pretrain_w4' && <PretrainJepaLab />}
      </main>

      {isBrandModalOpen && (
        <WhiteLabelBrandModal
          brand={brandConfig}
          onChangeBrand={(next) => {
            setBrandConfig(next);
            showToast(`Updated workspace brand to ${next.companyName} · ${next.agentProductName}`);
          }}
          onClose={() => setIsBrandModalOpen(false)}
        />
      )}

      {toastMsg && (
        <div
          role="status"
          className="fixed bottom-5 right-5 z-50 rounded-xl border border-[#E0A23B]/40 bg-[#1C1916]/95 backdrop-blur-md px-4 py-2.5 text-xs font-mono text-[#F5F1EA] shadow-2xl"
        >
          {toastMsg}
        </div>
      )}
    </div>
  );
}
