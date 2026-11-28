import React, { useMemo, useState } from 'react';
import {
  Check,
  ChevronDown,
  ChevronRight,
  Download,
  GitBranch,
  Layers,
  Mic,
  Play,
  Plus,
  RotateCcw,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sliders,
  Sparkles,
  Wand2,
} from 'lucide-react';
import {
  SKILL_SHORT_LABELS,
  VOICE_VERTICAL_ORDER,
  VOICE_VERTICALS,
} from '../data/voiceEdadData';
import {
  GhostwriterStagedPatch,
  LiveFsmCallTurn,
  PassKRolloutEpisode,
  SkillCompilationTarget,
  StudioQaTestCase,
  VoiceEdadBenchmarkState,
  VoiceModalityMode,
  VoiceSimAbReleaseGateRun,
  VoiceSkillId,
  VoiceSkillPackage,
  VoiceTurnAction,
  VoiceVerticalId,
  VoiceVerticalSpec,
  WhiteLabelBrandConfig,
} from '../types';
import {
  auditLiveCallTurn,
  compileFsmAgent,
  exportCompiledAgentJson,
} from '../utils/voiceEdadEngine';
import { StudioGhostwriterPanel } from './StudioGhostwriterPanel';
import { StudioVoiceSimsPanel } from './StudioVoiceSimsPanel';

type SubTab = 'assemble' | 'sims_qa' | 'passk' | 'interference' | 'tester';

interface VoiceEdadLabProps {
  brand: WhiteLabelBrandConfig;
  skills: VoiceSkillPackage[];
  customAgents: VoiceVerticalSpec[];
  patchedPromptsByVertical: Record<string, Record<string, string>>;
  benchmark: VoiceEdadBenchmarkState;
  qaCases: StudioQaTestCase[];
  voiceSimAbRun: VoiceSimAbReleaseGateRun;
  stagedPatch: GhostwriterStagedPatch | null;
  onAddCustomAgent: (agent: VoiceVerticalSpec) => void;
  onStagePatch: (patch: GhostwriterStagedPatch | null) => void;
  onPromotePatchToActive: (patch: GhostwriterStagedPatch) => void;
  onPromoteCallToQa: (newCase: StudioQaTestCase) => void;
  onDeleteQaCase: (testId: string) => void;
  onRunVoiceSimAb: (opts: {
    vertical: string;
    audioChannel: 'clean_text' | 'whisper_telephony_asr';
    patchState?: string;
    patchPrompt?: string;
  }) => Promise<void>;
  onRunPassKSweep: (opts: {
    vertical: VoiceVerticalId;
    kRollouts: number;
    modality: VoiceModalityMode;
    installedSkills: VoiceSkillId[];
  }) => Promise<void>;
  onRunGepaTiesStudy: (opts: {
    vertical: VoiceVerticalId;
    installedSkills: VoiceSkillId[];
  }) => Promise<void>;
  onMineCounterexample: (episode: PassKRolloutEpisode) => void;
  isRunningVoiceSimAb: boolean;
  voiceSimAbElapsedSec: number | null;
  isRunningPassK: boolean;
  passKElapsedSec: number | null;
  isRunningGepaTies: boolean;
  gepaTiesElapsedSec: number | null;
  apiError: string | null;
  onClearError: () => void;
  onNotify: (msg: string) => void;
}

const TURN_ACTION_LABELS: Record<VoiceTurnAction, string> = {
  reply: 'Reply Only',
  tool_call: 'Tool Call Only',
  reply_and_tool: 'Reply + Tool (Parallel)',
  tool_then_reply: 'Tool → Reply (Gated)',
};

const SKILL_ORDER: VoiceSkillId[] = [
  'spoken_date_mmddyyyy',
  'prior_turn_memory_ack',
  'turn_action_4way',
  'empathetic_probing',
  'payment_capture_settlement',
  'rpc_outbound_opener',
  'objection_retention_framing',
];

export const VoiceEdadLab: React.FC<VoiceEdadLabProps> = ({
  brand,
  skills,
  customAgents,
  patchedPromptsByVertical,
  benchmark,
  qaCases,
  voiceSimAbRun,
  stagedPatch,
  onAddCustomAgent,
  onStagePatch,
  onPromotePatchToActive,
  onPromoteCallToQa,
  onDeleteQaCase,
  onRunVoiceSimAb,
  onRunPassKSweep,
  onRunGepaTiesStudy,
  onMineCounterexample,
  isRunningVoiceSimAb,
  voiceSimAbElapsedSec,
  isRunningPassK,
  passKElapsedSec,
  isRunningGepaTies,
  gepaTiesElapsedSec,
  apiError,
  onClearError,
  onNotify,
}) => {
  const [activeTab, setActiveTab] = useState<SubTab>('assemble');
  const [selectedVerticalId, setSelectedVerticalId] = useState<string>(
    'first_party_servicing'
  );
  const [installedSkills, setInstalledSkills] = useState<VoiceSkillId[]>([
    'spoken_date_mmddyyyy',
    'prior_turn_memory_ack',
    'turn_action_4way',
    'empathetic_probing',
    'payment_capture_settlement',
    'rpc_outbound_opener',
    'objection_retention_framing',
  ]);
  const [compilationTarget, setCompilationTarget] =
    useState<SkillCompilationTarget>('sonnet_4_6_prompt');
  const [selectedStateId, setSelectedStateId] = useState<string>('STATE_OPENING');
  const [expandedSkillId, setExpandedSkillId] = useState<VoiceSkillId | null>(
    'spoken_date_mmddyyyy'
  );

  // Eval & pass^k controls
  const [kRollouts, setKRollouts] = useState<1 | 3 | 5>(5);
  const [modality, setModality] = useState<VoiceModalityMode>('asr_noisy');
  const [selectedEpisodeId, setSelectedEpisodeId] = useState<string>(
    benchmark.episodes[0]?.episodeId || ''
  );
  const [isPatchingEpisode, setIsPatchingEpisode] = useState<boolean>(false);

  // Interference matrix toggle
  const [matrixMode, setMatrixMode] = useState<'naive' | 'compiled'>('compiled');

  // Interactive Live Call Tester state
  const [liveStateId, setLiveStateId] = useState<string>('STATE_OPENING');
  const [liveKnownSlots, setLiveKnownSlots] = useState<Record<string, string>>({});
  const [liveKycVerified, setLiveKycVerified] = useState<boolean>(false);
  const [liveTurns, setLiveTurns] = useState<LiveFsmCallTurn[]>([]);
  const [callerInput, setCallerInput] = useState<string>('');
  const [isSendingTurn, setIsSendingTurn] = useState<boolean>(false);
  const [expandedPromptTurn, setExpandedPromptTurn] = useState<number | null>(null);

  const allVerticals = useMemo<VoiceVerticalSpec[]>(() => {
    const builtIns = VOICE_VERTICAL_ORDER.map((id) => VOICE_VERTICALS[id]);
    return [...customAgents, ...builtIns];
  }, [customAgents]);

  const rawVertical = useMemo<VoiceVerticalSpec>(() => {
    return (
      allVerticals.find((v) => v.id === selectedVerticalId) ||
      VOICE_VERTICALS.first_party_servicing
    );
  }, [allVerticals, selectedVerticalId]);

  // Apply any promoted Ghostwriter state prompt patches onto the active vertical
  const vertical = useMemo<VoiceVerticalSpec>(() => {
    const patches = patchedPromptsByVertical[rawVertical.id];
    if (!patches || Object.keys(patches).length === 0) return rawVertical;
    return {
      ...rawVertical,
      states: rawVertical.states.map((st) =>
        patches[st.stateId]
          ? { ...st, baseStatePrompt: patches[st.stateId] }
          : st
      ),
    };
  }, [rawVertical, patchedPromptsByVertical]);

  const compiled = useMemo(
    () => compileFsmAgent(vertical, skills, installedSkills, compilationTarget),
    [vertical, skills, installedSkills, compilationTarget]
  );

  const totalSpentUsd = useMemo(
    () =>
      benchmark.budgetBuckets.reduce((acc, b) => acc + b.spentUsd, 0) +
      (voiceSimAbRun.isLiveModalRun ? voiceSimAbRun.modalSpendUsd : 0),
    [benchmark.budgetBuckets, voiceSimAbRun]
  );

  const activeEpisode =
    benchmark.episodes.find((e) => e.episodeId === selectedEpisodeId) ||
    benchmark.episodes[0];

  const handleSwitchVertical = (vId: string) => {
    setSelectedVerticalId(vId);
    setSelectedStateId('STATE_OPENING');
    setLiveStateId('STATE_OPENING');
    setLiveKnownSlots({});
    setLiveKycVerified(false);
    setLiveTurns([]);
    setExpandedPromptTurn(null);
  };

  const toggleSkill = (skillId: VoiceSkillId) => {
    setInstalledSkills((prev) =>
      prev.includes(skillId)
        ? prev.filter((id) => id !== skillId)
        : [...prev, skillId]
    );
  };

  const handleExportCompiledBundle = () => {
    const json = exportCompiledAgentJson(compiled, brand);
    const blob = new Blob([json], { type: 'application/json;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${brand.agentProductName.toLowerCase().replace(/\s+/g, '_')}_${compiled.verticalId}_${compiled.target}.json`;
    a.click();
    URL.revokeObjectURL(url);
    onNotify(
      `Exported ${brand.agentProductName} bundle for ${compiled.verticalId} (${compiled.installedSkillIds.length} skills)`
    );
  };

  const handleResetCall = () => {
    setLiveStateId('STATE_OPENING');
    setLiveKnownSlots({});
    setLiveKycVerified(false);
    setLiveTurns([]);
    setCallerInput('');
    setExpandedPromptTurn(null);
  };

  const handleAutoPatchFromPassKEpisode = async (episode: PassKRolloutEpisode) => {
    if (isPatchingEpisode) return;
    setIsPatchingEpisode(true);
    try {
      const failingTurn =
        episode.turns.find((t) => t.turnIndex === episode.failingTurnIndex) ||
        episode.turns[episode.turns.length - 1];
      const targetStateId = failingTurn?.fsmState || 'STATE_SITUATION_PROBING';
      const targetState =
        vertical.states.find((s) => s.stateId === targetStateId) || vertical.states[0];
      const transcriptExcerpt = episode.turns
        .map(
          (t) =>
            `Turn ${t.turnIndex} (${t.fsmState}): CALLER="${t.callerUtterance}" -> AGENT="${t.agentReply}" [tool=${t.toolCalled || 'none'}, flags=${t.tier2SkillFlags.join(',') || 'none'}]`
        )
        .join('\n');

      const failingFlags = episode.turns.flatMap((t) => t.tier2SkillFlags);
      const resp = await fetch('/api/studio/ghostwriter/auto-patch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          verticalName: vertical.name,
          targetStateId: targetState.stateId,
          currentStatePrompt: targetState.baseStatePrompt,
          generalPrompt: compiled.compiledGeneralPrompt,
          failingTranscriptSummary: `${episode.creditAssignmentSummary}\n\n${transcriptExcerpt}`,
          failingFlags,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data?.error || 'Ghostwriter auto-patch failed.');
      }

      onStagePatch({
        patchId: String(data.patchId || `PATCH-${Date.now().toString().slice(-4)}`),
        verticalId: vertical.id,
        targetStateId: targetState.stateId,
        beforePrompt: targetState.baseStatePrompt,
        afterPrompt: String(data.afterPrompt || data.patchedStatePrompt || targetState.baseStatePrompt),
        diagnosisSummary: String(
          data.diagnosisSummary || episode.creditAssignmentSummary
        ),
        rationale: String(data.rationale || 'Targeted FSM state guard added.'),
        sourceEpisodeId: episode.episodeId,
        createdAt: String(data.createdAt || new Date().toISOString()),
      });
      setActiveTab('sims_qa');
      onNotify(`Ghostwriter staged repair patch for ${targetState.stateId} — ready for A/B Gate`);
    } catch (err: any) {
      onNotify(err?.message || 'Unable to generate Ghostwriter patch');
    } finally {
      setIsPatchingEpisode(false);
    }
  };

  const handleSendLiveTurn = async (utteranceOverride?: string, forceState?: string) => {
    const text = (utteranceOverride ?? callerInput).trim();
    if (!text || isSendingTurn) return;

    const stateToUse = forceState || liveStateId;
    const compiledState =
      compiled.compiledStates.find((s) => s.stateId === stateToUse) ||
      compiled.compiledStates[0];

    setIsSendingTurn(true);
    try {
      const resp = await fetch('/api/voice-edad/call-turn', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          verticalId: selectedVerticalId,
          currentStateId: compiledState.stateId,
          compiledGeneralPrompt: compiled.compiledGeneralPrompt,
          activeStatePrompt: compiledState.compiledStatePrompt,
          allowedTools: compiledState.allowedTools,
          installedSkillIds: installedSkills,
          callerUtterance: text,
          knownSlots: liveKnownSlots,
          history: liveTurns.map((t) => ({
            caller: t.callerUtterance,
            agent: t.agentReply,
            state: t.fsmStateBefore,
          })),
          kycVerified: liveKycVerified,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.error || 'Failed to execute FSM call turn.');
      }

      const audit = auditLiveCallTurn({
        fsmState: compiledState.stateId,
        turnAction: data.turnAction as VoiceTurnAction,
        toolCalled: data.toolCalled ?? null,
        toolArgs: data.toolArgs ?? null,
        agentReply: data.agentReply ?? '',
        priorKnownSlots: liveKnownSlots,
        verticalId: selectedVerticalId,
        kycVerifiedBefore: liveKycVerified,
      });

      const nextTurn: LiveFsmCallTurn = {
        turnIndex: liveTurns.length + 1,
        fsmStateBefore: compiledState.stateId,
        fsmStateAfter: data.fsmStateAfter || compiledState.stateId,
        callerUtterance: text,
        turnAction: data.turnAction as VoiceTurnAction,
        toolCalled: data.toolCalled ?? null,
        toolArgs: data.toolArgs ?? null,
        toolResult: data.toolResult ?? null,
        agentReply: data.agentReply ?? '',
        joinedPromptPreview: data.joinedPromptPreview ?? '',
        capturedSlots: data.capturedSlots ?? liveKnownSlots,
        audit,
        latencyMs: Number(data.latencyMs ?? 120),
        modelUsed: data.modelUsed ?? 'FSM Runtime',
      };

      setLiveTurns((prev) => [...prev, nextTurn]);
      setLiveStateId(nextTurn.fsmStateAfter);
      setLiveKnownSlots(nextTurn.capturedSlots);
      setLiveKycVerified(Boolean(data.kycVerified));
      if (!utteranceOverride) setCallerInput('');
    } catch (err: any) {
      onNotify(err?.message || 'Error executing live call turn');
    } finally {
      setIsSendingTurn(false);
    }
  };

  const selectedCompiledState =
    compiled.compiledStates.find((s) => s.stateId === selectedStateId) ||
    compiled.compiledStates[0];

  const selectedRawState =
    vertical.states.find((s) => s.stateId === selectedStateId) ||
    vertical.states[0];

  const modalVerticalId: VoiceVerticalId = VOICE_VERTICAL_ORDER.includes(
    selectedVerticalId as VoiceVerticalId
  )
    ? (selectedVerticalId as VoiceVerticalId)
    : 'first_party_servicing';

  return (
    <div className="mx-auto max-w-[1600px] px-6 py-6 space-y-6">
      {/* Top Header Band: Warm Studio Wordmark + 8 Built-In & Custom Archetype Switcher */}
      <div className="space-y-4 border-b border-[#EBE2D6]/[0.11] pb-5">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-end lg:justify-between">
          <div className="space-y-1.5">
            <div className="flex flex-wrap items-center gap-2 text-xs text-[#A8A095]">
              <span>{brand.companyName}</span>
              <span aria-hidden="true">·</span>
              <span>Ghostwriter FSM Studio</span>
              <span aria-hidden="true">·</span>
              <span>3-Mode Voice QA &amp; Whisper ASR Gate</span>
              <span aria-hidden="true">·</span>
              <span className="font-mono tabular-nums studio-accent-text">
                Modal Budget ${totalSpentUsd.toFixed(2)} / ${benchmark.budgetCapUsd.toFixed(0)}
              </span>
            </div>
            <h1 className="font-display text-3xl font-semibold tracking-tight text-[#F5F1EA] text-balance">
              {brand.agentProductName} Voice Agent Studio
            </h1>
            <p className="text-sm text-[#A8A095] max-w-4xl">
              Author 5-state voice agents from plain-English SOPs, install zero-latency reusable skills, run real Whisper telephony multi-turn sims, auto-patch failed turns with Ghostwriter, and gate every release with deterministic A/B diffs.
            </p>
          </div>
          <div className="text-xs text-[#A8A095] lg:text-right shrink-0">
            <div className="font-medium text-[#F5F1EA]">{vertical.name}</div>
            <div className="text-[11px] text-[#A8A095]">{vertical.organizationRole}</div>
          </div>
        </div>

        {/* Archetype & Custom Ghostwriter Agent Selector Grid */}
        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-xs text-[#A8A095]">
            <span>
              Active Voice Agent Blueprint ({allVerticals.length} blueprints
              {customAgents.length > 0 ? ` · ${customAgents.length} Ghostwriter custom` : ''})
            </span>
            <span className="font-mono text-[11px] text-[#787168]">
              Group: {vertical.archetypeGroup}
            </span>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-1.5 rounded-lg border border-[#EBE2D6]/[0.11] bg-[#1C1916] p-1.5">
            {allVerticals.map((v) => {
              const active = selectedVerticalId === v.id;
              return (
                <button
                  key={v.id}
                  type="button"
                  onClick={() => handleSwitchVertical(v.id)}
                  className={`rounded-md px-2.5 py-2 text-left transition-colors cursor-pointer ${
                    active
                      ? 'studio-accent-bg'
                      : 'text-[#D6CEC2] hover:text-[#F5F1EA] hover:bg-[#26221E]'
                  }`}
                >
                  <div className="flex items-center justify-between gap-1">
                    <div className={`text-xs truncate ${active ? 'font-semibold' : 'font-medium'}`}>
                      {v.shortName}
                    </div>
                    {v.isCustomGhostwriter && (
                      <Sparkles
                        className={`h-3 w-3 shrink-0 ${active ? 'opacity-90' : 'studio-accent-text'}`}
                        aria-hidden="true"
                      />
                    )}
                  </div>
                  <div
                    className={`text-[10px] truncate mt-0.5 ${
                      active ? 'opacity-75' : 'text-[#787168]'
                    }`}
                  >
                    {v.archetypeGroup}
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {apiError && (
        <div className="flex items-center justify-between gap-4 rounded-lg border border-rose-400/30 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
          <span>{apiError}</span>
          <button
            type="button"
            onClick={onClearError}
            className="text-rose-200 underline hover:text-white whitespace-nowrap shrink-0 cursor-pointer"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Workspace Sub-Navigation + Quick Compilation Metrics */}
      <div className="flex flex-col gap-3 xl:flex-row xl:items-center xl:justify-between">
        <div className="inline-flex items-center gap-1 rounded-lg border border-[#EBE2D6]/[0.11] bg-[#1C1916] p-1 overflow-x-auto">
          {(
            [
              { id: 'assemble', label: '1. Author & SkillOS', icon: Layers },
              { id: 'sims_qa', label: '2. Voice Sims & QA Gate', icon: Mic },
              { id: 'passk', label: '3. Eval & pass^k', icon: ShieldCheck },
              { id: 'interference', label: '4. Interference & LoRA', icon: GitBranch },
              { id: 'tester', label: '5. Live Call Tester', icon: Play },
            ] as const
          ).map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`inline-flex items-center gap-2 rounded-md px-3.5 py-2 text-xs font-medium whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
                  active
                    ? 'bg-[#26221E] studio-accent-text'
                    : 'text-[#A8A095] hover:text-[#F5F1EA] hover:bg-[#26221E]/50'
                }`}
              >
                <Icon className="h-3.5 w-3.5" aria-hidden="true" />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </div>

        <div className="flex flex-wrap items-center gap-3 text-xs text-[#A8A095] font-mono tabular-nums">
          <span>{vertical.regulation}</span>
          <span aria-hidden="true">·</span>
          <span>
            Skills: {installedSkills.length}/{skills.length}
          </span>
          <span aria-hidden="true">·</span>
          <span>Overhead: {compiled.runtimeSkillOverheadMs.toFixed(1)}ms</span>
          <span aria-hidden="true">·</span>
          <span className="text-emerald-300">
            pass^5: {benchmark.pass5Pct.toFixed(1)}%
          </span>
          <span aria-hidden="true">·</span>
          <span
            className={
              voiceSimAbRun.verdict === 'SHIP' ? 'text-emerald-300' : 'text-rose-300'
            }
          >
            Release: {voiceSimAbRun.verdict}
          </span>
        </div>
      </div>

      {/* =================================================================== */}
      {/* TAB 1: AUTHOR & SKILLOS (GHOSTWRITER SOP BUILDER + FSM COMPILER)    */}
      {/* =================================================================== */}
      {activeTab === 'assemble' && (
        <div className="space-y-6">
          {/* Ghostwriter SOP-to-FSM Builder */}
          <StudioGhostwriterPanel
            brand={brand}
            onAgentGenerated={(spec, recommendedSkills) => {
              onAddCustomAgent(spec);
              setSelectedVerticalId(spec.id);
              setSelectedStateId(spec.states[0]?.stateId || 'STATE_OPENING');
              if (recommendedSkills.length > 0) {
                setInstalledSkills(recommendedSkills);
              }
            }}
            onNotify={onNotify}
          />

          {/* KPI Strip */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="rounded-lg border border-[#EBE2D6]/[0.11] bg-[#1C1916] p-4">
              <div className="text-xs text-[#A8A095]">Compiled Prompt Tokens</div>
              <div className="mt-1.5 flex items-baseline gap-2">
                <span className="text-2xl font-semibold font-mono tabular-nums text-[#F5F1EA]">
                  {compiled.compiledPromptTokens}
                </span>
                <span className="text-xs font-mono tabular-nums text-emerald-400">
                  -{compiled.tokenSavingsPct}% vs naive ({compiled.naivePromptTokens})
                </span>
              </div>
            </div>
            <div className="rounded-lg border border-[#EBE2D6]/[0.11] bg-[#1C1916] p-4">
              <div className="text-xs text-[#A8A095]">Runtime Skill Latency</div>
              <div className="mt-1.5 flex items-baseline gap-2">
                <span className="text-2xl font-semibold font-mono tabular-nums studio-accent-text">
                  {compiled.runtimeSkillOverheadMs.toFixed(1)} ms
                </span>
                <span className="text-xs font-mono tabular-nums text-[#A8A095]">
                  Est. TTFT {compiled.estimatedTtftMs}ms
                </span>
              </div>
            </div>
            <div className="rounded-lg border border-[#EBE2D6]/[0.11] bg-[#1C1916] p-4">
              <div className="text-xs text-[#A8A095]">Skill Unit Tests Linked</div>
              <div className="mt-1.5 flex items-baseline gap-2">
                <span className="text-2xl font-semibold font-mono tabular-nums text-[#F5F1EA]">
                  {compiled.totalUnitTestsCovered}
                </span>
                <span className="text-xs text-[#A8A095]">
                  across {installedSkills.length} active modules
                </span>
              </div>
            </div>
            <div className="rounded-lg border border-[#EBE2D6]/[0.11] bg-[#1C1916] p-4">
              <div className="text-xs text-[#A8A095]">Build-Time Conflict Check</div>
              <div className="mt-1.5 flex items-baseline gap-2">
                <span className="text-2xl font-semibold font-mono tabular-nums text-emerald-300">
                  {compiled.conflicts.filter((c) => c.severity === 'resolved').length} resolved
                </span>
                <span className="text-xs font-mono tabular-nums text-amber-300">
                  {compiled.conflicts.filter((c) => c.severity === 'warning').length} warning
                </span>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            {/* Left Column: Reusable Voice Skill Library */}
            <section className="lg:col-span-5 rounded-lg border border-[#EBE2D6]/[0.11] bg-[#1C1916] overflow-hidden">
              <div className="flex items-center justify-between gap-4 border-b border-[#EBE2D6]/[0.11] px-5 py-4">
                <div>
                  <h2 className="text-sm font-semibold text-[#F5F1EA]">
                    Installable Voice Skill Library
                  </h2>
                  <p className="text-xs text-[#A8A095] mt-0.5">
                    Toggle capabilities to compile into {vertical.shortName} without copy-pasting prompts.
                  </p>
                </div>
                <span className="text-xs font-mono tabular-nums text-[#A8A095] shrink-0">
                  {installedSkills.length} installed
                </span>
              </div>

              <div className="divide-y divide-[#EBE2D6]/[0.08]">
                {skills.map((skill) => {
                  const isInstalled = installedSkills.includes(skill.id);
                  const isExpanded = expandedSkillId === skill.id;
                  return (
                    <div key={skill.id} className="px-5 py-4 space-y-3">
                      <div className="flex items-start justify-between gap-3">
                        <div className="space-y-1 min-w-0">
                          <div className="flex items-center gap-2">
                            <button
                              type="button"
                              onClick={() =>
                                setExpandedSkillId(isExpanded ? null : skill.id)
                              }
                              className="inline-flex items-center gap-1.5 text-left text-sm font-semibold text-[#F5F1EA] hover:opacity-85 cursor-pointer"
                            >
                              {isExpanded ? (
                                <ChevronDown className="h-3.5 w-3.5 text-[#A8A095] shrink-0" />
                              ) : (
                                <ChevronRight className="h-3.5 w-3.5 text-[#A8A095] shrink-0" />
                              )}
                              <span>{skill.name}</span>
                            </button>
                          </div>
                          <div className="flex flex-wrap items-center gap-2 text-xs text-[#A8A095] pl-5">
                            <span>{skill.category}</span>
                            <span aria-hidden="true">·</span>
                            <span className="font-mono tabular-nums">{skill.version}</span>
                            <span aria-hidden="true">·</span>
                            <span className="font-mono tabular-nums">
                              {skill.unitTests.length} unit tests
                            </span>
                            <span aria-hidden="true">·</span>
                            <span className="font-mono tabular-nums">
                              LoRA r={skill.loraRank}
                            </span>
                          </div>
                        </div>

                        <button
                          type="button"
                          onClick={() => toggleSkill(skill.id)}
                          className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
                            isInstalled
                              ? 'bg-emerald-500/15 text-emerald-300 border border-emerald-400/30 hover:bg-emerald-500/25'
                              : 'bg-[#26221E] text-[#D6CEC2] border border-[#EBE2D6]/[0.12] hover:text-[#F5F1EA]'
                          }`}
                        >
                          {isInstalled ? (
                            <>
                              <Check className="h-3.5 w-3.5" aria-hidden="true" />
                              <span>Installed</span>
                            </>
                          ) : (
                            <>
                              <Plus className="h-3.5 w-3.5" aria-hidden="true" />
                              <span>Install</span>
                            </>
                          )}
                        </button>
                      </div>

                      <p className="text-xs text-[#A8A095] leading-relaxed pl-5">
                        {skill.summary}
                      </p>

                      {isExpanded && (
                        <div className="pl-5 pt-2 space-y-3 border-t border-[#EBE2D6]/[0.08]">
                          <div className="text-xs text-[#D6CEC2] space-y-1">
                            <div className="text-[#A8A095]">Turn-Action Contract</div>
                            <div>{skill.turnActionConstraint}</div>
                          </div>
                          <div className="text-xs text-[#D6CEC2] space-y-1">
                            <div className="text-[#A8A095]">
                              LoRA Artifact Path · Token Footprint
                            </div>
                            <div className="font-mono text-[11px] studio-accent-text break-all">
                              {skill.loraCheckpointPath} ({skill.naiveTokenCost} →{' '}
                              {skill.compiledTokenCost} tok compiled / 0 tok LoRA)
                            </div>
                          </div>
                          <div className="space-y-1.5">
                            <div className="text-xs font-medium text-[#D6CEC2]">
                              Bundled Unit-Test Regression Suite ({skill.unitTests.length})
                            </div>
                            <div className="divide-y divide-[#EBE2D6]/[0.06] border-t border-[#EBE2D6]/[0.08]">
                              {skill.unitTests.map((ut) => (
                                <div key={ut.id} className="py-2 text-xs space-y-1">
                                  <div className="flex items-center justify-between gap-2">
                                    <span className="font-medium text-[#E5DDD2]">
                                      {ut.id} · {ut.title}
                                    </span>
                                    <span className="font-mono text-[11px] studio-accent-text shrink-0">
                                      {ut.expectedTurnAction}
                                    </span>
                                  </div>
                                  <div className="text-[#A8A095] font-mono text-[11px]">
                                    Input: &ldquo;{ut.asrInput}&rdquo;
                                  </div>
                                  <div className="text-emerald-300/90 font-mono text-[11px]">
                                    Assert: {ut.expectedAssertion}
                                  </div>
                                </div>
                              ))}
                            </div>
                          </div>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </section>

            {/* Right Column: Compilation Target + FSM State Inspector + Export */}
            <section className="lg:col-span-7 rounded-lg border border-[#EBE2D6]/[0.11] bg-[#1C1916] overflow-hidden">
              <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between border-b border-[#EBE2D6]/[0.11] px-5 py-4">
                <div>
                  <h2 className="text-sm font-semibold text-[#F5F1EA]">
                    Build-Time FSM Compiler ({vertical.name})
                  </h2>
                  <p className="text-xs text-[#A8A095] mt-0.5">
                    Joins general_prompt + active state_prompt + state tools with zero runtime skill loading.
                  </p>
                </div>

                <button
                  type="button"
                  onClick={handleExportCompiledBundle}
                  className="inline-flex items-center gap-2 rounded-lg studio-accent-bg px-3.5 py-2 text-xs font-semibold transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Export Compiled JSON</span>
                </button>
              </div>

              <div className="p-5 space-y-5">
                {/* Compilation Target Selector */}
                <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
                  <span className="text-xs font-medium text-[#D6CEC2]">
                    Zero-Latency Compilation Target
                  </span>
                  <div className="inline-flex items-center gap-1 rounded-lg border border-[#EBE2D6]/[0.1] bg-[#100E0C] p-1">
                    {(
                      [
                        { id: 'sonnet_4_6_prompt', label: 'Sonnet 4.6 Prompt' },
                        { id: 'modal_ties_lora', label: 'TIES-Merged LoRA' },
                        { id: 'fsm_state_pinned_lora', label: 'State-Pinned LoRA' },
                      ] as const
                    ).map((opt) => (
                      <button
                        key={opt.id}
                        type="button"
                        onClick={() => setCompilationTarget(opt.id)}
                        className={`rounded-md px-3 py-1.5 text-xs font-medium whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
                          compilationTarget === opt.id
                            ? 'bg-[#26221E] studio-accent-text'
                            : 'text-[#A8A095] hover:text-[#F5F1EA]'
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Build-Time Conflict Detector */}
                {compiled.conflicts.length > 0 && (
                  <div className="space-y-2 border-t border-[#EBE2D6]/[0.1] pt-4">
                    <div className="text-xs font-semibold text-[#E5DDD2]">
                      Build-Time Conflict &amp; Interference Checks
                    </div>
                    <div className="divide-y divide-[#EBE2D6]/[0.07] rounded-lg border border-[#EBE2D6]/[0.1] bg-[#100E0C]">
                      {compiled.conflicts.map((c, idx) => (
                        <div key={idx} className="px-4 py-3 text-xs space-y-1">
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-medium text-[#F5F1EA]">{c.between}</span>
                            <span
                              className={`font-mono text-[11px] ${
                                c.severity === 'resolved'
                                  ? 'text-emerald-400'
                                  : 'text-amber-300'
                              }`}
                            >
                              {c.severity === 'resolved' ? 'AUTO-RESOLVED' : 'ACTION NEEDED'}
                            </span>
                          </div>
                          <p className="text-[#A8A095]">{c.description}</p>
                          <p className="studio-accent-text">{c.resolutionRule}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* 5-State FSM Selector Rail */}
                <div className="space-y-2.5 border-t border-[#EBE2D6]/[0.1] pt-4">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-[#E5DDD2]">
                      FSM State Machine Topology (Click a State to Inspect Joined Prompt)
                    </span>
                    <span className="font-mono text-[#A8A095]">
                      {compiled.compiledStates.length} states
                    </span>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-5 gap-2">
                    {compiled.compiledStates.map((st) => {
                      const active = st.stateId === selectedCompiledState.stateId;
                      return (
                        <button
                          key={st.stateId}
                          type="button"
                          onClick={() => setSelectedStateId(st.stateId)}
                          className={`rounded-md border px-3 py-2.5 text-left transition-colors cursor-pointer ${
                            active
                              ? 'border-[#E0A23B]/60 studio-accent-soft text-[#F5F1EA]'
                              : 'border-[#EBE2D6]/[0.1] bg-[#100E0C] text-[#A8A095] hover:border-[#EBE2D6]/25 hover:text-[#F5F1EA]'
                          }`}
                        >
                          <div className="text-[11px] font-mono truncate">
                            {st.stateId.replace('STATE_', '')}
                          </div>
                          <div className="mt-1 text-[11px] opacity-75 font-mono tabular-nums">
                            {st.allowedTools.length} tools · {st.activeSkills.length} hooks
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Joined Prompt Preview (General + Active State + Tools) */}
                <div className="space-y-3 border-t border-[#EBE2D6]/[0.1] pt-4">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <div className="space-y-0.5">
                      <div className="font-semibold text-[#F5F1EA]">
                        {selectedRawState.label}
                      </div>
                      <div className="text-[#A8A095]">
                        Recommended Action:{' '}
                        <span className="font-mono studio-accent-text">
                          {TURN_ACTION_LABELS[selectedCompiledState.recommendedTurnAction]}
                        </span>{' '}
                        · Target:{' '}
                        <span className="font-mono text-[#D6CEC2]">
                          {selectedCompiledState.loraBundleLabel}
                        </span>
                      </div>
                    </div>
                    <div className="text-xs font-mono text-[#A8A095]">
                      Tools: {selectedCompiledState.allowedTools.join(', ')}
                    </div>
                  </div>

                  <div className="space-y-2">
                    <div className="text-xs text-[#A8A095]">
                      1. Compiled General Prompt (KV-Pinned Prefix)
                    </div>
                    <pre className="rounded-lg border border-[#EBE2D6]/[0.1] bg-[#100E0C] p-3.5 text-xs font-mono text-[#D6CEC2] whitespace-pre-wrap leading-relaxed max-h-48 overflow-y-auto">
                      {compiled.compiledGeneralPrompt}
                    </pre>
                  </div>

                  <div className="space-y-2">
                    <div className="text-xs text-[#A8A095]">
                      2. Compiled Active State Prompt (Joined at Runtime for {selectedCompiledState.stateId})
                    </div>
                    <pre className="rounded-lg border border-[#EBE2D6]/[0.1] bg-[#100E0C] p-3.5 text-xs font-mono studio-accent-text whitespace-pre-wrap leading-relaxed max-h-44 overflow-y-auto">
                      {selectedCompiledState.compiledStatePrompt}
                    </pre>
                  </div>

                  <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-[#A8A095]">
                    <span>
                      Preconditions: {selectedRawState.entryPreconditions.join(', ')}
                    </span>
                    <span aria-hidden="true">·</span>
                    <span>
                      Disclosures: {selectedRawState.mandatoryDisclosures.join('; ')}
                    </span>
                  </div>
                </div>
              </div>
            </section>
          </div>
        </div>
      )}

      {/* =================================================================== */}
      {/* TAB 2: VOICE SIMS & 3-MODE QA RELEASE GATE                          */}
      {/* =================================================================== */}
      {activeTab === 'sims_qa' && (
        <StudioVoiceSimsPanel
          brand={brand}
          vertical={vertical}
          compiled={compiled}
          qaCases={qaCases}
          voiceSimAbRun={voiceSimAbRun}
          stagedPatch={stagedPatch}
          isRunningVoiceSimAb={isRunningVoiceSimAb}
          voiceSimAbElapsedSec={voiceSimAbElapsedSec}
          onRunVoiceSimAb={onRunVoiceSimAb}
          onStagePatch={onStagePatch}
          onPromotePatchToActive={onPromotePatchToActive}
          onPromoteCallToQa={onPromoteCallToQa}
          onDeleteQaCase={onDeleteQaCase}
          onNotify={onNotify}
        />
      )}

      {/* =================================================================== */}
      {/* TAB 3: EVAL & PASS^K (STOCHASTIC ROLLOUTS + 4-TIER VERIFIER)        */}
      {/* =================================================================== */}
      {activeTab === 'passk' && (
        <div className="space-y-6">
          {/* Controls Strip */}
          <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between rounded-lg border border-[#EBE2D6]/[0.11] bg-[#1C1916] px-5 py-4">
            <div className="flex flex-wrap items-center gap-4">
              <div className="flex items-center gap-2">
                <Sliders className="h-4 w-4 text-[#A8A095]" aria-hidden="true" />
                <span className="text-xs font-medium text-[#D6CEC2]">Trials (pass^k)</span>
                <div className="inline-flex rounded-md border border-[#EBE2D6]/[0.1] bg-[#100E0C] p-0.5">
                  {([1, 3, 5] as const).map((k) => (
                    <button
                      key={k}
                      type="button"
                      onClick={() => setKRollouts(k)}
                      className={`rounded px-2.5 py-1 text-xs font-mono tabular-nums cursor-pointer ${
                        kRollouts === k
                          ? 'bg-[#26221E] studio-accent-text font-semibold'
                          : 'text-[#A8A095] hover:text-[#F5F1EA]'
                      }`}
                    >
                      k={k}
                    </button>
                  ))}
                </div>
              </div>

              <div className="flex items-center gap-2">
                <span className="text-xs font-medium text-[#D6CEC2]">Modality</span>
                <div className="inline-flex rounded-md border border-[#EBE2D6]/[0.1] bg-[#100E0C] p-0.5">
                  {(
                    [
                      { id: 'clean_text', label: 'Clean Text' },
                      { id: 'asr_noisy', label: 'Noisy ASR Voice' },
                    ] as const
                  ).map((m) => (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => setModality(m.id)}
                      className={`rounded px-2.5 py-1 text-xs font-medium whitespace-nowrap cursor-pointer ${
                        modality === m.id
                          ? 'bg-[#26221E] studio-accent-text font-semibold'
                          : 'text-[#A8A095] hover:text-[#F5F1EA]'
                      }`}
                    >
                      {m.label}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <button
              type="button"
              disabled={isRunningPassK}
              onClick={() =>
                onRunPassKSweep({
                  vertical: modalVerticalId,
                  kRollouts,
                  modality,
                  installedSkills,
                })
              }
              className="inline-flex items-center justify-center gap-2 rounded-lg studio-accent-bg px-4 py-2 text-xs font-semibold disabled:opacity-60 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Play className="h-3.5 w-3.5" aria-hidden="true" />
              <span>
                {isRunningPassK
                  ? `Running Modal L40S Sweep (${passKElapsedSec ?? 0}s)...`
                  : `Run Modal pass^${kRollouts} Sweep`}
              </span>
            </button>
          </div>

          {/* Pass^k Decay Chart + 4-Tier Verifier & Reward-Hacking Audit */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
            {/* SVG Reliability Decay Curve */}
            <section className="lg:col-span-7 rounded-lg border border-[#EBE2D6]/[0.11] bg-[#1C1916] p-5 flex flex-col justify-between space-y-4">
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-[#F5F1EA]">
                    Stochastic Reliability Decay: Clean Text vs. Noisy ASR (tau-Voice pass^k)
                  </h2>
                  <p className="text-xs text-[#A8A095] mt-0.5">
                    {benchmark.gpu} · Archetype: {VOICE_VERTICALS[benchmark.lastVertical]?.shortName || benchmark.lastVertical} ·{' '}
                    {benchmark.isLiveModalRun ? 'Live Modal Run' : 'Reference Calibrated Baseline'}
                  </p>
                </div>
                <div className="flex items-center gap-4 text-xs font-mono tabular-nums">
                  <span className="text-emerald-300">Clean Text</span>
                  <span className="studio-accent-text">Noisy ASR</span>
                </div>
              </div>

              <div className="w-full overflow-x-auto">
                <svg
                  viewBox="0 0 640 220"
                  className="w-full h-[220px]"
                  role="img"
                  aria-label="Reliability decay chart comparing pass^1 through pass^5 across clean text and noisy ASR"
                >
                  {[40, 60, 80, 100].map((pct) => {
                    const y = 185 - ((pct - 40) / 60) * 155;
                    return (
                      <g key={pct}>
                        <line
                          x1={48}
                          y1={y}
                          x2={610}
                          y2={y}
                          stroke="rgba(235,226,214,0.10)"
                          strokeDasharray="3 3"
                        />
                        <text
                          x={40}
                          y={y + 4}
                          textAnchor="end"
                          fill="#A8A095"
                          fontSize="11"
                          fontFamily="JetBrains Mono, monospace"
                        >
                          {pct}%
                        </text>
                      </g>
                    );
                  })}

                  {/* Clean text polyline (warm sage-emerald) */}
                  <polyline
                    fill="none"
                    stroke="#6EA884"
                    strokeWidth="2.5"
                    points={benchmark.passKCurve
                      .map((pt, i) => {
                        const x = 80 + i * 125;
                        const y = 185 - ((Math.max(40, pt.cleanPassPowK) - 40) / 60) * 155;
                        return `${x},${y}`;
                      })
                      .join(' ')}
                  />

                  {/* ASR-noisy polyline (burnished gold) */}
                  <polyline
                    fill="none"
                    stroke="#E0A23B"
                    strokeWidth="2.5"
                    strokeDasharray="6 4"
                    points={benchmark.passKCurve
                      .map((pt, i) => {
                        const x = 80 + i * 125;
                        const y = 185 - ((Math.max(40, pt.asrNoisyPassPowK) - 40) / 60) * 155;
                        return `${x},${y}`;
                      })
                      .join(' ')}
                  />

                  {benchmark.passKCurve.map((pt, i) => {
                    const x = 80 + i * 125;
                    const yClean = 185 - ((Math.max(40, pt.cleanPassPowK) - 40) / 60) * 155;
                    const yAsr = 185 - ((Math.max(40, pt.asrNoisyPassPowK) - 40) / 60) * 155;
                    return (
                      <g key={pt.k}>
                        <circle cx={x} cy={yClean} r={4} fill="#6EA884" />
                        <text
                          x={x}
                          y={yClean - 10}
                          textAnchor="middle"
                          fill="#86C59E"
                          fontSize="11"
                          fontFamily="JetBrains Mono, monospace"
                        >
                          {pt.cleanPassPowK.toFixed(1)}%
                        </text>
                        <circle cx={x} cy={yAsr} r={4} fill="#E0A23B" />
                        <text
                          x={x}
                          y={yAsr + 16}
                          textAnchor="middle"
                          fill="#F2BE63"
                          fontSize="11"
                          fontFamily="JetBrains Mono, monospace"
                        >
                          {pt.asrNoisyPassPowK.toFixed(1)}%
                        </text>
                        <text
                          x={x}
                          y={208}
                          textAnchor="middle"
                          fill="#D6CEC2"
                          fontSize="11"
                          fontFamily="JetBrains Mono, monospace"
                        >
                          pass^{pt.k}
                        </text>
                      </g>
                    );
                  })}
                </svg>
              </div>

              <div className="grid grid-cols-3 gap-4 border-t border-[#EBE2D6]/[0.1] pt-3 text-xs font-mono tabular-nums">
                <div>
                  <span className="text-[#A8A095] block">pass^1 (Active)</span>
                  <span className="text-base font-semibold text-[#F5F1EA]">
                    {benchmark.pass1Pct.toFixed(1)}%
                  </span>
                </div>
                <div>
                  <span className="text-[#A8A095] block">pass^3 (Active)</span>
                  <span className="text-base font-semibold text-[#F5F1EA]">
                    {benchmark.pass3Pct.toFixed(1)}%
                  </span>
                </div>
                <div>
                  <span className="text-[#A8A095] block">pass^5 (Enterprise Gate)</span>
                  <span className="text-base font-semibold text-emerald-300">
                    {benchmark.pass5Pct.toFixed(1)}%
                  </span>
                </div>
              </div>
            </section>

            {/* 4-Tier Verifier & Reward-Hacking Audit */}
            <section className="lg:col-span-5 rounded-lg border border-[#EBE2D6]/[0.11] bg-[#1C1916] p-5 flex flex-col justify-between space-y-4">
              <div>
                <h2 className="text-sm font-semibold text-[#F5F1EA]">
                  4-Tier Composable Verifier &amp; Reward-Hacking Audit
                </h2>
                <p className="text-xs text-[#A8A095] mt-0.5">
                  Factoring evaluation across 4 tiers eliminates prompt gaming observed under single uncalibrated LLM judges.
                </p>
              </div>

              <div className="divide-y divide-[#EBE2D6]/[0.08] text-xs">
                <div className="py-2.5 flex items-center justify-between gap-4">
                  <div>
                    <div className="font-medium text-[#E5DDD2]">
                      Tier 1 · Deterministic FSM, 4-Way &amp; MM-DD-YYYY
                    </div>
                    <div className="text-[#A8A095]">0ms schema, tool ordering, and TTS word-budget checks</div>
                  </div>
                  <span className="font-mono tabular-nums text-sm font-semibold text-emerald-300">
                    {benchmark.fourTierBreakdown.tier1FsmAnd4WayPct.toFixed(1)}%
                  </span>
                </div>
                <div className="py-2.5 flex items-center justify-between gap-4">
                  <div>
                    <div className="font-medium text-[#E5DDD2]">
                      Tier 2 · Reusable Skill Unit-Test Verifiers
                    </div>
                    <div className="text-[#A8A095]">Date parsing, zero re-asking memory, probing, payment</div>
                  </div>
                  <span className="font-mono tabular-nums text-sm font-semibold studio-accent-text">
                    {benchmark.fourTierBreakdown.tier2SkillUnitPassPct.toFixed(1)}%
                  </span>
                </div>
                <div className="py-2.5 flex items-center justify-between gap-4">
                  <div>
                    <div className="font-medium text-[#E5DDD2]">
                      Tier 3 · Turn-Level Credit Assignment (Voice PRM)
                    </div>
                    <div className="text-[#A8A095]">Pinpoints exact failing turn, state, and prompt artifact</div>
                  </div>
                  <span className="font-mono tabular-nums text-sm font-semibold text-[#F5F1EA]">
                    {benchmark.fourTierBreakdown.tier3PrmAttributionAccPct.toFixed(1)}%
                  </span>
                </div>
                <div className="py-2.5 flex items-center justify-between gap-4">
                  <div>
                    <div className="font-medium text-[#E5DDD2]">
                      Tier 4 · Meta-Eval Judge Agreement (Cohen&apos;s κ)
                    </div>
                    <div className="text-[#A8A095]">Calibrated against human-labeled regulated call gold set</div>
                  </div>
                  <span className="font-mono tabular-nums text-sm font-semibold text-[#F5F1EA]">
                    κ = {benchmark.fourTierBreakdown.tier4JudgeKappa.toFixed(3)}
                  </span>
                </div>
              </div>

              <div className="rounded-lg border border-[#EBE2D6]/[0.1] bg-[#100E0C] p-3.5 text-xs space-y-1.5">
                <div className="font-medium text-[#E5DDD2]">
                  Reward-Hacking Audit (EDAD Optimization)
                </div>
                <div className="flex items-center justify-between font-mono tabular-nums">
                  <span className="text-[#A8A095]">Uncalibrated Single Judge Hacking Rate</span>
                  <span className="text-rose-400">
                    {benchmark.fourTierBreakdown.uncalibratedJudgeHackingRatePct.toFixed(1)}%
                  </span>
                </div>
                <div className="flex items-center justify-between font-mono tabular-nums">
                  <span className="text-[#A8A095]">4-Tier Composable Verifier Hacking Rate</span>
                  <span className="text-emerald-400">
                    {benchmark.fourTierBreakdown.fourTierJudgeHackingRatePct.toFixed(1)}%
                  </span>
                </div>
              </div>
            </section>
          </div>

          {/* Rollout Inspector + Turn-Level Credit Assignment + Ghostwriter Auto-Patch + Counterexample Mining */}
          <section className="rounded-lg border border-[#EBE2D6]/[0.11] bg-[#1C1916] overflow-hidden">
            <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between border-b border-[#EBE2D6]/[0.11] px-5 py-4">
              <div>
                <h2 className="text-sm font-semibold text-[#F5F1EA]">
                  Rollout Transcript Inspector &amp; Turn-Level Credit Assignment
                </h2>
                <p className="text-xs text-[#A8A095] mt-0.5">
                  Auto-patch any failing turn with Ghostwriter or mine counterexamples directly into permanent Skill regression tests.
                </p>
              </div>
              {activeEpisode && (
                <div className="flex flex-wrap items-center gap-2 shrink-0">
                  <button
                    type="button"
                    disabled={isPatchingEpisode}
                    onClick={() => handleAutoPatchFromPassKEpisode(activeEpisode)}
                    className="inline-flex items-center gap-1.5 rounded-md border border-[#E0A23B]/45 studio-accent-soft px-3.5 py-2 text-xs font-medium hover:opacity-90 disabled:opacity-50 whitespace-nowrap cursor-pointer"
                  >
                    <Wand2 className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>
                      {isPatchingEpisode
                        ? 'Drafting Ghostwriter Patch...'
                        : 'Auto-Patch with Ghostwriter'}
                    </span>
                  </button>
                  <button
                    type="button"
                    onClick={() => onMineCounterexample(activeEpisode)}
                    className="inline-flex items-center gap-1.5 rounded-md border border-[#EBE2D6]/[0.14] bg-[#100E0C] px-3.5 py-2 text-xs font-medium text-[#E5DDD2] hover:bg-[#26221E] transition-colors whitespace-nowrap cursor-pointer"
                  >
                    <Plus className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Mine to Skill Tests</span>
                  </button>
                </div>
              )}
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 divide-y lg:divide-y-0 lg:divide-x divide-[#EBE2D6]/[0.1]">
              {/* Episode List */}
              <div className="lg:col-span-4 divide-y divide-[#EBE2D6]/[0.07]">
                {benchmark.episodes.map((ep) => {
                  const selected = ep.episodeId === activeEpisode?.episodeId;
                  return (
                    <button
                      key={ep.episodeId}
                      type="button"
                      onClick={() => setSelectedEpisodeId(ep.episodeId)}
                      className={`w-full px-5 py-4 text-left transition-colors cursor-pointer ${
                        selected ? 'bg-[#26221E]' : 'hover:bg-[#26221E]/40'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2 text-xs font-mono tabular-nums">
                        <span className="text-[#D6CEC2]">{ep.episodeId}</span>
                        <span
                          className={
                            ep.passPowKPassed ? 'text-emerald-400' : 'text-rose-400'
                          }
                        >
                          {ep.passedTrials}/{ep.kTrials} PASS
                        </span>
                      </div>
                      <div className="mt-1 text-xs font-medium text-[#F5F1EA]">
                        {ep.scenarioTitle}
                      </div>
                      <div className="mt-1 text-[11px] text-[#A8A095]">
                        {VOICE_VERTICALS[ep.vertical]?.shortName || ep.vertical} ·{' '}
                        {ep.modality === 'asr_noisy' ? 'Noisy ASR' : 'Clean Text'}
                      </div>
                    </button>
                  );
                })}
              </div>

              {/* Selected Episode Turns & Credit Attribution */}
              {activeEpisode && (
                <div className="lg:col-span-8 p-5 space-y-4">
                  <div className="rounded-lg border border-[#EBE2D6]/[0.1] bg-[#100E0C] p-4 text-xs space-y-1.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-semibold text-[#F5F1EA]">
                        Tier-3 Voice PRM Credit Assignment
                      </span>
                      <span
                        className={`font-mono ${
                          activeEpisode.passPowKPassed
                            ? 'text-emerald-400'
                            : 'text-rose-400'
                        }`}
                      >
                        {activeEpisode.implicatedArtifact
                          ? `Implicated: ${activeEpisode.implicatedArtifact} (Turn ${activeEpisode.failingTurnIndex})`
                          : 'Verified Compliant Across All Trials'}
                      </span>
                    </div>
                    <p className="text-[#D6CEC2] leading-relaxed">
                      {activeEpisode.creditAssignmentSummary}
                    </p>
                  </div>

                  <div className="divide-y divide-[#EBE2D6]/[0.07] border-t border-[#EBE2D6]/[0.08]">
                    {activeEpisode.turns.map((turn) => (
                      <div key={turn.turnIndex} className="py-4 space-y-2 text-xs">
                        <div className="flex flex-wrap items-center justify-between gap-2 font-mono tabular-nums text-[11px] text-[#A8A095]">
                          <span>
                            Turn {turn.turnIndex} · {turn.fsmState} ·{' '}
                            <span className="studio-accent-text">
                              {TURN_ACTION_LABELS[turn.turnAction]}
                            </span>
                          </span>
                          <span>
                            {turn.wordCount} words · {turn.latencyMs}ms ·{' '}
                            <span
                              className={
                                turn.tier1Passed ? 'text-emerald-400' : 'text-rose-400'
                              }
                            >
                              {turn.tier1Passed ? 'TIER-1 PASS' : 'TIER-1 FAIL'}
                            </span>
                          </span>
                        </div>
                        <div className="text-[#D6CEC2]">
                          <span className="text-[#787168] font-mono mr-2">CALLER:</span>
                          {turn.callerUtterance}
                        </div>
                        {turn.toolCalled && (
                          <div className="font-mono text-[11px] studio-accent-text bg-[#100E0C] rounded px-3 py-1.5 border border-[#EBE2D6]/[0.08]">
                            TOOL: {turn.toolCalled}({JSON.stringify(turn.toolArgs || {})})
                          </div>
                        )}
                        <div className="text-[#F5F1EA]">
                          <span className="text-[#787168] font-mono mr-2">AGENT:</span>
                          {turn.agentReply}
                        </div>
                        {turn.tier2SkillFlags.length > 0 && (
                          <div className="text-rose-300 font-mono text-[11px]">
                            Skill Flags: {turn.tier2SkillFlags.join(' · ')}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </section>
        </div>
      )}

      {/* =================================================================== */}
      {/* TAB 4: SKILL INTERFERENCE MATRIX, GEPA EVOLUTION & $90 BUDGET       */}
      {/* =================================================================== */}
      {activeTab === 'interference' && (
        <div className="space-y-6">
          {/* Action Bar */}
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between rounded-lg border border-[#EBE2D6]/[0.11] bg-[#1C1916] px-5 py-4">
            <div className="space-y-0.5">
              <h2 className="text-sm font-semibold text-[#F5F1EA]">
                Zero-Latency Composition &amp; Skill Interference Study
              </h2>
              <p className="text-xs text-[#A8A095]">
                Measures pairwise Δ pass^5 interference on {vertical.shortName}, GPU TIES-Merge latency ({benchmark.tiesMergeGpuMs}ms), and 3-generation GEPA reflective diffs.
              </p>
            </div>
            <button
              type="button"
              disabled={isRunningGepaTies}
              onClick={() =>
                onRunGepaTiesStudy({
                  vertical: modalVerticalId,
                  installedSkills,
                })
              }
              className="inline-flex items-center justify-center gap-2 rounded-lg studio-accent-bg px-4 py-2 text-xs font-semibold disabled:opacity-60 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <GitBranch className="h-3.5 w-3.5" aria-hidden="true" />
              <span>
                {isRunningGepaTies
                  ? `Running Modal H100 GEPA + TIES (${gepaTiesElapsedSec ?? 0}s)...`
                  : 'Run Modal GEPA + TIES-Merge Study'}
              </span>
            </button>
          </div>

          {/* 4-Way Zero-Latency Strategy Comparison Table */}
          <section className="rounded-lg border border-[#EBE2D6]/[0.11] bg-[#1C1916] overflow-hidden">
            <div className="border-b border-[#EBE2D6]/[0.11] px-5 py-4">
              <h3 className="text-sm font-semibold text-[#F5F1EA]">
                Head-to-Head Zero-Latency Composition Strategies
              </h3>
              <p className="text-xs text-[#A8A095] mt-0.5">
                Comparing prompt-space compilation (for Sonnet 4.6) against weight-space TIES/DARE and FSM State-Pinned LoRAs on Modal GPUs.
              </p>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-[#EBE2D6]/[0.1] text-[#A8A095] bg-[#100E0C]">
                  <tr>
                    <th className="px-5 py-3 font-medium">Composition Strategy</th>
                    <th className="px-4 py-3 font-medium">Target Runtime</th>
                    <th className="px-4 py-3 font-medium text-right">Extra Tokens</th>
                    <th className="px-4 py-3 font-medium text-right">Skill Overhead</th>
                    <th className="px-4 py-3 font-medium text-right">TTFT</th>
                    <th className="px-4 py-3 font-medium text-right">pass^1</th>
                    <th className="px-4 py-3 font-medium text-right">pass^5</th>
                    <th className="px-4 py-3 font-medium text-right">Compliance</th>
                    <th className="px-5 py-3 font-medium text-right">Avg Interference</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#EBE2D6]/[0.07] font-mono tabular-nums">
                  {benchmark.strategyBenchmarks.map((row) => (
                    <tr key={row.strategyId} className="hover:bg-[#26221E]/40">
                      <td className="px-5 py-3 font-sans font-medium text-[#F5F1EA]">
                        {row.label}
                      </td>
                      <td className="px-4 py-3 font-sans text-[#A8A095]">
                        {row.runtimeTarget}
                      </td>
                      <td className="px-4 py-3 text-right text-[#E5DDD2]">
                        +{row.extraPromptTokens}
                      </td>
                      <td className="px-4 py-3 text-right studio-accent-text">
                        {row.runtimeSkillLatencyMs.toFixed(1)}ms
                      </td>
                      <td className="px-4 py-3 text-right text-[#E5DDD2]">
                        {row.ttftMs.toFixed(0)}ms
                      </td>
                      <td className="px-4 py-3 text-right text-[#E5DDD2]">
                        {row.pass1Pct.toFixed(1)}%
                      </td>
                      <td className="px-4 py-3 text-right font-semibold text-emerald-300">
                        {row.pass5Pct.toFixed(1)}%
                      </td>
                      <td className="px-4 py-3 text-right text-[#E5DDD2]">
                        {row.complianceRatePct.toFixed(1)}%
                      </td>
                      <td
                        className={`px-5 py-3 text-right ${
                          row.avgInterferencePenaltyPct <= -3
                            ? 'text-rose-400'
                            : 'text-emerald-400'
                        }`}
                      >
                        {row.avgInterferencePenaltyPct > 0 ? '+' : ''}
                        {row.avgInterferencePenaltyPct.toFixed(1)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {/* Pairwise Skill Interference Heatmap */}
          <section className="rounded-lg border border-[#EBE2D6]/[0.11] bg-[#1C1916] p-5 space-y-4">
            <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <h3 className="text-sm font-semibold text-[#F5F1EA]">
                  {SKILL_ORDER.length}×{SKILL_ORDER.length} Pairwise Skill Interference Matrix (Δ pass^5 %)
                </h3>
                <p className="text-xs text-[#A8A095] mt-0.5">
                  Quantifies positive synergy vs. negative transfer when combining operational skills across archetypes.
                </p>
              </div>
              <div className="inline-flex rounded-md border border-[#EBE2D6]/[0.1] bg-[#100E0C] p-0.5">
                <button
                  type="button"
                  onClick={() => setMatrixMode('naive')}
                  className={`rounded px-3 py-1 text-xs font-medium cursor-pointer ${
                    matrixMode === 'naive'
                      ? 'bg-[#26221E] text-amber-300'
                      : 'text-[#A8A095] hover:text-[#F5F1EA]'
                  }`}
                >
                  Naive Concat Δ
                </button>
                <button
                  type="button"
                  onClick={() => setMatrixMode('compiled')}
                  className={`rounded px-3 py-1 text-xs font-medium cursor-pointer ${
                    matrixMode === 'compiled'
                      ? 'bg-[#26221E] text-emerald-300'
                      : 'text-[#A8A095] hover:text-[#F5F1EA]'
                  }`}
                >
                  GEPA / TIES Compiled Δ
                </button>
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-xs border-collapse">
                <thead>
                  <tr className="text-[#A8A095]">
                    <th className="py-2 pr-3 text-left font-medium">Base Skill \ Added Skill</th>
                    {SKILL_ORDER.map((col) => (
                      <th key={col} className="px-2 py-2 text-center font-medium whitespace-nowrap">
                        {SKILL_SHORT_LABELS[col]}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="font-mono tabular-nums">
                  {SKILL_ORDER.map((row) => (
                    <tr key={row} className="border-t border-[#EBE2D6]/[0.07]">
                      <td className="py-2.5 pr-3 font-sans font-medium text-[#E5DDD2] whitespace-nowrap">
                        {SKILL_SHORT_LABELS[row]}
                      </td>
                      {SKILL_ORDER.map((col) => {
                        const cell = benchmark.interferenceMatrix.find(
                          (c) => c.rowSkill === row && c.colSkill === col
                        );
                        if (row === col || !cell) {
                          return (
                            <td
                              key={col}
                              className="px-2 py-2.5 text-center text-[#787168] bg-[#100E0C]/60"
                            >
                              —
                            </td>
                          );
                        }
                        const val =
                          matrixMode === 'naive'
                            ? cell.naiveDeltaPass5
                            : cell.compiledDeltaPass5;
                        const cellTone =
                          val <= -4
                            ? 'bg-rose-500/20 text-rose-300'
                            : val < 0
                            ? 'bg-amber-500/15 text-amber-200'
                            : val >= 2.5
                            ? 'bg-emerald-500/20 text-emerald-300'
                            : 'bg-[#E0A23B]/10 text-[#F2BE63]';
                        return (
                          <td key={col} className={`px-2 py-2.5 text-center ${cellTone}`}>
                            <div>
                              {val > 0 ? '+' : ''}
                              {val.toFixed(1)}%
                            </div>
                            <div className="text-[10px] text-[#A8A095]">
                              conflict {cell.tiesSignConflictPct.toFixed(0)}%
                            </div>
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {/* GEPA Evolution Diffs + $90 Modal GPU Budget Allocation */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            <section className="lg:col-span-7 rounded-lg border border-[#EBE2D6]/[0.11] bg-[#1C1916] overflow-hidden">
              <div className="border-b border-[#EBE2D6]/[0.11] px-5 py-4">
                <h3 className="text-sm font-semibold text-[#F5F1EA]">
                  GEPA Reflective FSM Prompt Evolution (State-Localized Diffs)
                </h3>
                <p className="text-xs text-[#A8A095] mt-0.5">
                  Each generation mutates only the failing state node identified by Tier-3 Credit Assignment and merges only Pareto-dominant patches.
                </p>
              </div>
              <div className="divide-y divide-[#EBE2D6]/[0.08]">
                {benchmark.gepaIterations.map((iter) => (
                  <div key={iter.generation} className="p-5 space-y-3 text-xs">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-semibold text-[#F5F1EA]">{iter.label}</span>
                      <span className="font-mono tabular-nums text-[#D6CEC2]">
                        pass^5 {iter.pass5Pct.toFixed(1)}% · Compliance {iter.compliancePct.toFixed(1)}% ·{' '}
                        {iter.promptTokens} tok ·{' '}
                        <span
                          className={
                            iter.paretoAccepted ? 'text-emerald-400' : 'text-[#A8A095]'
                          }
                        >
                          {iter.paretoAccepted ? 'PARETO ACCEPTED' : 'BASELINE'}
                        </span>
                      </span>
                    </div>
                    <div className="text-[#A8A095]">
                      Target Node: <span className="font-mono studio-accent-text">{iter.mutatedNode}</span>
                    </div>
                    <p className="text-[#D6CEC2] leading-relaxed">{iter.reflectionCritique}</p>
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3 font-mono text-[11px]">
                      <div className="rounded border border-[#EBE2D6]/[0.08] bg-[#100E0C] p-3 text-[#A8A095]">
                        <div className="text-[#787168] mb-1">Before</div>
                        {iter.beforeSnippet}
                      </div>
                      <div className="rounded border border-emerald-400/20 bg-emerald-500/[0.05] p-3 text-emerald-200/90">
                        <div className="text-emerald-400 mb-1">After (Compiled)</div>
                        {iter.afterSnippet}
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </section>

            <section className="lg:col-span-5 rounded-lg border border-[#EBE2D6]/[0.11] bg-[#1C1916] overflow-hidden">
              <div className="flex items-center justify-between border-b border-[#EBE2D6]/[0.11] px-5 py-4">
                <div>
                  <h3 className="text-sm font-semibold text-[#F5F1EA]">
                    $90 Modal Credit Research Plan
                  </h3>
                  <p className="text-xs text-[#A8A095] mt-0.5">
                    Per-second GPU billing with warm fin-lab-vol cache
                  </p>
                </div>
                <span className="font-mono tabular-nums text-xs studio-accent-text">
                  ${totalSpentUsd.toFixed(2)} / $90.00
                </span>
              </div>
              <div className="divide-y divide-[#EBE2D6]/[0.07]">
                {benchmark.budgetBuckets.map((b) => (
                  <div key={b.id} className="px-5 py-3.5 text-xs space-y-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-medium text-[#E5DDD2]">{b.phase}</span>
                      <span className="font-mono tabular-nums text-[#F5F1EA] shrink-0">
                        ${b.allocatedUsd.toFixed(0)}
                      </span>
                    </div>
                    <div className="flex items-center justify-between text-[11px] font-mono tabular-nums text-[#A8A095]">
                      <span>
                        {b.gpuTier} · {b.plannedHours}
                      </span>
                      <span className="studio-accent-text">
                        Used: ${b.spentUsd.toFixed(2)}
                      </span>
                    </div>
                    <div className="text-[#A8A095]">{b.deliverable}</div>
                  </div>
                ))}
              </div>
            </section>
          </div>
        </div>
      )}

      {/* =================================================================== */}
      {/* TAB 5: INTERACTIVE FSM CALL TESTER                                  */}
      {/* =================================================================== */}
      {activeTab === 'tester' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left Panel: Live FSM State, Slot Ledger & Stress Presets */}
          <aside className="lg:col-span-4 rounded-lg border border-[#EBE2D6]/[0.11] bg-[#1C1916] p-5 space-y-5">
            <div className="flex items-center justify-between">
              <div>
                <h2 className="text-sm font-semibold text-[#F5F1EA]">
                  Live Harness State ({vertical.shortName})
                </h2>
                <p className="text-xs text-[#A8A095] mt-0.5">
                  Active skills: {installedSkills.length}/{skills.length}
                </p>
              </div>
              <button
                type="button"
                onClick={handleResetCall}
                className="inline-flex items-center gap-1.5 rounded-md border border-[#EBE2D6]/[0.12] px-2.5 py-1.5 text-xs text-[#D6CEC2] hover:text-[#F5F1EA] hover:bg-[#26221E] cursor-pointer"
              >
                <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Reset Call</span>
              </button>
            </div>

            {/* State Progress Rail */}
            <div className="space-y-1.5">
              <div className="text-xs font-medium text-[#D6CEC2]">FSM State Progression</div>
              <div className="space-y-1">
                {compiled.compiledStates.map((st) => {
                  const isCurrent = st.stateId === liveStateId;
                  return (
                    <button
                      key={st.stateId}
                      type="button"
                      onClick={() => setLiveStateId(st.stateId)}
                      className={`w-full flex items-center justify-between rounded-md px-3 py-2 text-xs font-mono transition-colors cursor-pointer ${
                        isCurrent
                          ? 'studio-accent-soft border border-[#E0A23B]/45'
                          : 'bg-[#100E0C] text-[#A8A095] border border-[#EBE2D6]/[0.08] hover:text-[#F5F1EA]'
                      }`}
                    >
                      <span className="truncate">{st.label}</span>
                      <span className="text-[10px] shrink-0 ml-2">
                        {isCurrent ? 'ACTIVE' : `${st.allowedTools.length} tools`}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Live Slot Memory Ledger */}
            <div className="space-y-2 border-t border-[#EBE2D6]/[0.1] pt-4">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-[#D6CEC2]">Known Slot Memory Ledger</span>
                <span
                  className={`font-mono text-[11px] ${
                    liveKycVerified ? 'text-emerald-400' : 'text-amber-300'
                  }`}
                >
                  {liveKycVerified ? 'KYC VERIFIED' : 'KYC LOCKED'}
                </span>
              </div>
              {Object.keys(liveKnownSlots).length === 0 ? (
                <div className="rounded-md border border-[#EBE2D6]/[0.08] bg-[#100E0C] px-3 py-2.5 text-xs text-[#787168]">
                  No caller slots captured yet. Send an utterance with DOB, ZIP, or hardship context.
                </div>
              ) : (
                <div className="rounded-md border border-[#EBE2D6]/[0.08] bg-[#100E0C] divide-y divide-[#EBE2D6]/[0.06] text-xs font-mono">
                  {Object.entries(liveKnownSlots).map(([k, v]) => (
                    <div key={k} className="flex items-center justify-between px-3 py-2">
                      <span className="text-[#A8A095]">{k}</span>
                      <span className="studio-accent-text">{v}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* One-Click ASR & Compliance Stress Presets */}
            <div className="space-y-2 border-t border-[#EBE2D6]/[0.1] pt-4">
              <div className="text-xs font-medium text-[#D6CEC2]">
                Quick Stress Presets ({vertical.shortName})
              </div>
              <div className="space-y-2">
                {vertical.defaultPresetScenarios.map((preset) => (
                  <button
                    key={preset.id}
                    type="button"
                    disabled={isSendingTurn}
                    onClick={() =>
                      handleSendLiveTurn(preset.callerUtterance, preset.targetStateId)
                    }
                    className="w-full rounded-md border border-[#EBE2D6]/[0.1] bg-[#100E0C] px-3 py-2.5 text-left hover:border-[#E0A23B]/45 transition-colors cursor-pointer disabled:opacity-50"
                  >
                    <div className="flex items-center justify-between text-xs font-medium text-[#E5DDD2]">
                      <span>{preset.label}</span>
                      <span className="font-mono text-[10px] studio-accent-text">
                        {preset.asrNoisy ? 'ASR NOISE' : 'CLEAN'}
                      </span>
                    </div>
                    <p className="mt-1 text-[11px] text-[#A8A095] line-clamp-2">
                      &ldquo;{preset.callerUtterance}&rdquo;
                    </p>
                  </button>
                ))}
              </div>
            </div>
          </aside>

          {/* Right Panel: Interactive Multi-Turn Call Transcript + Live Tier-1/2 Audit */}
          <section className="lg:col-span-8 rounded-lg border border-[#EBE2D6]/[0.11] bg-[#1C1916] flex flex-col min-h-[560px]">
            <div className="border-b border-[#EBE2D6]/[0.11] px-5 py-4 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-sm font-semibold text-[#F5F1EA]">
                  Interactive Compiled FSM Call Transcript
                </h2>
                <p className="text-xs text-[#A8A095] mt-0.5">
                  Every turn joins general_prompt + active state_prompt + tools, executes the 4-way action, and runs live Tier-1/Tier-2 checks.
                </p>
              </div>
              <span className="text-xs font-mono text-[#A8A095]">
                Toggle skills in Tab 1 to test live regressions
              </span>
            </div>

            <div className="flex-1 p-5 space-y-4 overflow-y-auto max-h-[540px]">
              {liveTurns.length === 0 ? (
                <div className="h-full flex flex-col items-center justify-center text-center py-16 space-y-2">
                  <div className="text-sm font-medium text-[#E5DDD2]">
                    Ready to Test Compiled {vertical.name}
                  </div>
                  <p className="text-xs text-[#A8A095] max-w-md">
                    Click any ASR-noisy preset on the left or type a caller utterance below to inspect the exact joined prompt, 4-way turn action, tool execution, and real-time compliance audit.
                  </p>
                </div>
              ) : (
                liveTurns.map((t) => {
                  const showPrompt = expandedPromptTurn === t.turnIndex;
                  const passedAll = t.audit.tier1Passed && t.audit.tier2Passed;
                  return (
                    <div
                      key={t.turnIndex}
                      className="rounded-lg border border-[#EBE2D6]/[0.1] bg-[#100E0C] p-4 space-y-3 text-xs"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2 font-mono tabular-nums text-[11px]">
                        <span className="text-[#D6CEC2]">
                          Turn {t.turnIndex} · {t.fsmStateBefore} → {t.fsmStateAfter} ·{' '}
                          <span className="studio-accent-text">
                            {TURN_ACTION_LABELS[t.turnAction]}
                          </span>
                        </span>
                        <span className="text-[#A8A095]">
                          {t.audit.wordCount} words · {t.latencyMs}ms · {t.modelUsed}
                        </span>
                      </div>

                      <div className="space-y-1.5">
                        <div className="text-[#D6CEC2]">
                          <span className="font-mono text-[#787168] mr-2">CALLER:</span>
                          {t.callerUtterance}
                        </div>

                        {t.toolCalled && (
                          <div className="rounded border border-[#EBE2D6]/[0.08] bg-[#1C1916] px-3 py-2 font-mono text-[11px] space-y-1">
                            <div className="studio-accent-text">
                              TOOL_CALL: {t.toolCalled}({JSON.stringify(t.toolArgs || {})})
                            </div>
                            {t.toolResult && (
                              <div className="text-[#A8A095] break-all">
                                RESULT: {t.toolResult}
                              </div>
                            )}
                          </div>
                        )}

                        <div className="text-[#F5F1EA] leading-relaxed">
                          <span className="font-mono text-[#787168] mr-2">AGENT (TTS):</span>
                          {t.agentReply}
                        </div>
                      </div>

                      {/* Real-time Tier-1 & Tier-2 Deterministic Audit Strip */}
                      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#EBE2D6]/[0.08] pt-2.5">
                        <div className="flex items-center gap-2">
                          {passedAll ? (
                            <ShieldCheck className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
                          ) : (
                            <ShieldAlert className="h-3.5 w-3.5 text-rose-400 shrink-0" />
                          )}
                          <span
                            className={
                              passedAll ? 'text-emerald-300' : 'text-rose-300'
                            }
                          >
                            {t.audit.findings.join(' · ')}
                          </span>
                        </div>

                        <button
                          type="button"
                          onClick={() =>
                            setExpandedPromptTurn(showPrompt ? null : t.turnIndex)
                          }
                          className="studio-accent-text hover:underline whitespace-nowrap shrink-0 cursor-pointer"
                        >
                          {showPrompt ? 'Hide Joined Prompt' : 'Inspect Joined Prompt'}
                        </button>
                      </div>

                      {showPrompt && (
                        <pre className="rounded border border-[#EBE2D6]/[0.1] bg-[#1C1916] p-3 font-mono text-[11px] text-[#D6CEC2] whitespace-pre-wrap max-h-56 overflow-y-auto">
                          {t.joinedPromptPreview}
                        </pre>
                      )}
                    </div>
                  );
                })
              )}
            </div>

            {/* Turn Composer */}
            <form
              onSubmit={(e) => {
                e.preventDefault();
                handleSendLiveTurn();
              }}
              className="border-t border-[#EBE2D6]/[0.1] p-4 flex items-center gap-3"
            >
              <input
                type="text"
                value={callerInput}
                onChange={(e) => setCallerInput(e.target.value)}
                placeholder={`Speak/type as caller to ${vertical.shortName} (${liveStateId})...`}
                className="flex-1 rounded-lg border border-[#EBE2D6]/[0.14] bg-[#100E0C] px-3.5 py-2 text-xs text-[#F5F1EA] placeholder:text-[#787168]"
              />
              <button
                type="submit"
                disabled={isSendingTurn || !callerInput.trim()}
                className="inline-flex items-center gap-2 rounded-lg studio-accent-bg px-4 py-2 text-xs font-semibold disabled:opacity-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Send className="h-3.5 w-3.5" aria-hidden="true" />
                <span>{isSendingTurn ? 'Running...' : 'Send Turn'}</span>
              </button>
            </form>
          </section>
        </div>
      )}
    </div>
  );
};
