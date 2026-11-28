import React, { useMemo, useState } from 'react';
import {
  ArrowRight,
  Check,
  ChevronDown,
  ChevronRight,
  Database,
  Mic,
  Play,
  Plus,
  ShieldAlert,
  ShieldCheck,
  Trash2,
  Wand2,
} from 'lucide-react';
import {
  CompiledFsmAgent,
  GhostwriterStagedPatch,
  QaTestMode,
  StudioQaCaseResult,
  StudioQaTestCase,
  VoiceSimAbReleaseGateRun,
  VoiceSimPersonaResult,
  VoiceVerticalSpec,
  WhiteLabelBrandConfig,
} from '../types';

interface StudioVoiceSimsPanelProps {
  brand: WhiteLabelBrandConfig;
  vertical: VoiceVerticalSpec;
  compiled: CompiledFsmAgent;
  qaCases: StudioQaTestCase[];
  voiceSimAbRun: VoiceSimAbReleaseGateRun;
  stagedPatch: GhostwriterStagedPatch | null;
  isRunningVoiceSimAb: boolean;
  voiceSimAbElapsedSec: number | null;
  onRunVoiceSimAb: (opts: {
    vertical: string;
    audioChannel: 'clean_text' | 'whisper_telephony_asr';
    patchState?: string;
    patchPrompt?: string;
  }) => Promise<void>;
  onStagePatch: (patch: GhostwriterStagedPatch | null) => void;
  onPromotePatchToActive: (patch: GhostwriterStagedPatch) => void;
  onPromoteCallToQa: (newCase: StudioQaTestCase) => void;
  onDeleteQaCase: (testId: string) => void;
  onNotify: (msg: string) => void;
}

export const StudioVoiceSimsPanel: React.FC<StudioVoiceSimsPanelProps> = ({
  brand,
  vertical,
  compiled,
  qaCases,
  voiceSimAbRun,
  stagedPatch,
  isRunningVoiceSimAb,
  voiceSimAbElapsedSec,
  onRunVoiceSimAb,
  onStagePatch,
  onPromotePatchToActive,
  onPromoteCallToQa,
  onDeleteQaCase,
  onNotify,
}) => {
  const [qaMode, setQaMode] = useState<QaTestMode>('multi_turn_sim');
  const [audioChannel, setAudioChannel] = useState<'clean_text' | 'whisper_telephony_asr'>(
    'whisper_telephony_asr'
  );
  const [expandedPersonaId, setExpandedPersonaId] = useState<string | null>(
    voiceSimAbRun.personas[0]?.personaId || null
  );
  const [transcriptView, setTranscriptView] = useState<'candidate' | 'baseline'>('candidate');

  // Unit test runner state (Next-Reply & Tool-Call modes)
  const [unitResults, setUnitResults] = useState<Record<string, StudioQaCaseResult>>({});
  const [isRunningUnits, setIsRunningUnits] = useState<boolean>(false);
  const [unitRunError, setUnitRunError] = useState<string | null>(null);

  // Ghostwriter Auto-Patch state
  const [isAutoPatching, setIsAutoPatching] = useState<boolean>(false);
  const [autoPatchError, setAutoPatchError] = useState<string | null>(null);

  // Add custom quick QA case composer
  const [showNewCaseForm, setShowNewCaseForm] = useState<boolean>(false);
  const [newCaseTitle, setNewCaseTitle] = useState<string>('');
  const [newCaseUtterance, setNewCaseUtterance] = useState<string>('');
  const [newCaseStateId, setNewCaseStateId] = useState<string>('STATE_VERIFY_IDENTITY');
  const [newCaseExpectedTool, setNewCaseExpectedTool] = useState<string>('');
  const [newCaseForbiddenRegex, setNewCaseForbiddenRegex] = useState<string>('');

  const filteredUnitCases = useMemo(
    () => qaCases.filter((tc) => tc.mode === (qaMode === 'tool_call' ? 'tool_call' : 'next_reply')),
    [qaCases, qaMode]
  );

  const unitSummary = useMemo(() => {
    const evaluated = filteredUnitCases
      .map((tc) => unitResults[tc.id])
      .filter((r): r is StudioQaCaseResult => Boolean(r));
    const passed = evaluated.filter((r) => r.passed).length;
    return {
      total: filteredUnitCases.length,
      evaluated: evaluated.length,
      passed,
    };
  }, [filteredUnitCases, unitResults]);

  const handleRunUnitSuite = async (casesToRun: StudioQaTestCase[]) => {
    if (casesToRun.length === 0 || isRunningUnits) return;
    setIsRunningUnits(true);
    setUnitRunError(null);
    try {
      const statePromptsByState: Record<string, string> = {};
      for (const st of compiled.compiledStates) {
        statePromptsByState[st.stateId] = st.compiledStatePrompt;
      }
      const resp = await fetch('/api/studio/qa/run-unit-suite', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          cases: casesToRun,
          compiledGeneralPrompt: compiled.compiledGeneralPrompt,
          statePromptsByState,
          installedSkillIds: compiled.installedSkillIds,
        }),
      });
      const raw = await resp.text();
      let data: any;
      try {
        data = JSON.parse(raw);
      } catch {
        throw new Error(`Server HTTP ${resp.status} returned non-JSON response.`);
      }
      if (!resp.ok) {
        throw new Error(data?.error || 'QA unit suite execution failed.');
      }
      const nextMap: Record<string, StudioQaCaseResult> = { ...unitResults };
      for (const r of (data.results || []) as StudioQaCaseResult[]) {
        nextMap[r.testId] = r;
      }
      setUnitResults(nextMap);
      onNotify(
        `QA suite finished: ${data.passedCount}/${data.totalCount} assertions passed`
      );
    } catch (err: any) {
      setUnitRunError(err?.message || 'Unable to run QA test suite.');
    } finally {
      setIsRunningUnits(false);
    }
  };

  const handleAutoPatchFromPersona = async (persona: VoiceSimPersonaResult) => {
    if (isAutoPatching) return;
    setIsAutoPatching(true);
    setAutoPatchError(null);
    try {
      const targetStateId =
        persona.rootCauseState ||
        persona.baselineTurns.find((t) => !t.tier1Passed)?.fsmState ||
        'STATE_SITUATION_PROBING';
      const targetState =
        vertical.states.find((s) => s.stateId === targetStateId) || vertical.states[0];
      const transcriptExcerpt = persona.baselineTurns
        .map(
          (t) =>
            `Turn ${t.turnIndex} (${t.fsmState}): CALLER="${t.callerAsrTranscript}" -> AGENT="${t.agentReply}" [tool=${t.toolCalled || 'none'}, flags=${t.flags.join(',') || 'none'}]`
        )
        .join('\n');

      const failingFlags = persona.baselineTurns.flatMap((t) => t.flags);
      const resp = await fetch('/api/studio/ghostwriter/auto-patch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          verticalName: vertical.name,
          targetStateId: targetState.stateId,
          currentStatePrompt: targetState.baseStatePrompt,
          generalPrompt: compiled.compiledGeneralPrompt,
          failingTranscriptSummary: `${persona.rootCauseSummary}\n\n${transcriptExcerpt}`,
          failingFlags,
        }),
      });
      const raw = await resp.text();
      let data: any;
      try {
        data = JSON.parse(raw);
      } catch {
        throw new Error(`Server HTTP ${resp.status} returned non-JSON response.`);
      }
      if (!resp.ok) {
        throw new Error(data?.error || 'Ghostwriter auto-patch failed.');
      }
      const patch: GhostwriterStagedPatch = {
        patchId: String(data.patchId || `PATCH-${Date.now().toString().slice(-4)}`),
        verticalId: vertical.id,
        targetStateId: targetState.stateId,
        beforePrompt: targetState.baseStatePrompt,
        afterPrompt: String(data.afterPrompt || data.patchedStatePrompt || targetState.baseStatePrompt),
        diagnosisSummary: String(data.diagnosisSummary || persona.rootCauseSummary),
        rationale: String(data.rationale || 'Targeted FSM state guard added.'),
        sourceEpisodeId: persona.personaId,
        createdAt: String(data.createdAt || new Date().toISOString()),
      };
      onStagePatch(patch);
      onNotify(`Ghostwriter staged candidate patch for ${targetState.stateId}`);
    } catch (err: any) {
      setAutoPatchError(err?.message || 'Unable to generate Ghostwriter patch.');
    } finally {
      setIsAutoPatching(false);
    }
  };

  const handlePromotePersonaFailure = (persona: VoiceSimPersonaResult) => {
    const failingTurn =
      persona.baselineTurns.find((t) => !t.tier1Passed) ||
      persona.baselineTurns[persona.baselineTurns.length - 1];
    if (!failingTurn) return;

    const newCase: StudioQaTestCase = {
      id: `QA-REG-${Date.now().toString().slice(-4)}`,
      mode: failingTurn.toolCalled ? 'tool_call' : 'next_reply',
      title: `Regression: ${persona.personaName} (Turn ${failingTurn.turnIndex})`,
      verticalId: vertical.id,
      stateId: failingTurn.fsmState,
      callerUtterance: failingTurn.callerAsrTranscript || failingTurn.callerGroundTruth,
      knownSlots: {
        dob: String(persona.dbStateSnapshot.dob_normalized || '03-04-1988'),
      },
      kycVerified: Boolean(persona.dbStateSnapshot.kyc_verified),
      expectedTurnAction: failingTurn.turnAction,
      expectedTool: failingTurn.toolCalled || undefined,
      forbiddenPhraseRegex: 'why have you not paid|debt collector',
      promotedFromCallId: persona.personaId,
    };
    onPromoteCallToQa(newCase);
    onNotify(`Promoted ${persona.personaId} to permanent ${newCase.mode === 'tool_call' ? 'Tool-Call' : 'Next-Reply'} regression suite`);
  };

  const handleCreateCustomCase = (e: React.FormEvent) => {
    e.preventDefault();
    if (!newCaseTitle.trim() || !newCaseUtterance.trim()) return;
    const mode = qaMode === 'tool_call' ? 'tool_call' : 'next_reply';
    const created: StudioQaTestCase = {
      id: `QA-${mode === 'tool_call' ? 'TC' : 'NR'}-${Date.now().toString().slice(-3)}`,
      mode,
      title: newCaseTitle.trim(),
      verticalId: vertical.id,
      stateId: newCaseStateId,
      callerUtterance: newCaseUtterance.trim(),
      knownSlots: {},
      kycVerified: newCaseStateId !== 'STATE_OPENING' && newCaseStateId !== 'STATE_VERIFY_IDENTITY',
      expectedTool: newCaseExpectedTool.trim() || undefined,
      forbiddenPhraseRegex: newCaseForbiddenRegex.trim() || undefined,
    };
    onPromoteCallToQa(created);
    setNewCaseTitle('');
    setNewCaseUtterance('');
    setNewCaseExpectedTool('');
    setNewCaseForbiddenRegex('');
    setShowNewCaseForm(false);
    onNotify(`Added ${created.id} to ${mode === 'tool_call' ? 'Tool-Call' : 'Next-Reply'} QA suite`);
  };

  const flipCounts = useMemo(() => {
    const counts = {
      FAIL_TO_PASS: 0,
      PASS_TO_FAIL: 0,
      BOTH_PASS: 0,
      BOTH_FAIL: 0,
    };
    for (const p of voiceSimAbRun.personas) {
      counts[p.flipStatus] = (counts[p.flipStatus] || 0) + 1;
    }
    return counts;
  }, [voiceSimAbRun.personas]);

  return (
    <div className="space-y-6">
      {/* 3-Mode QA Selector Strip (ElevenAgents-style) */}
      <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between rounded-lg border border-[#EBE2D6]/[0.11] bg-[#1C1916] px-5 py-4">
        <div className="inline-flex items-center gap-1 rounded-lg border border-[#EBE2D6]/[0.1] bg-[#100E0C] p-1 overflow-x-auto">
          {(
            [
              {
                id: 'multi_turn_sim',
                label: '1. Multi-Turn Voice Sims & A/B Gate',
                count: `${voiceSimAbRun.personas.length} personas`,
              },
              {
                id: 'next_reply',
                label: '2. Next-Reply State Tests',
                count: `${qaCases.filter((c) => c.mode === 'next_reply').length}`,
              },
              {
                id: 'tool_call',
                label: '3. Tool-Call Parameter Tests',
                count: `${qaCases.filter((c) => c.mode === 'tool_call').length}`,
              },
            ] as const
          ).map((modeOpt) => {
            const active = qaMode === modeOpt.id;
            return (
              <button
                key={modeOpt.id}
                type="button"
                onClick={() => setQaMode(modeOpt.id)}
                className={`inline-flex items-center gap-2 rounded-md px-3 py-1.5 text-xs font-medium whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
                  active
                    ? 'bg-[#26221E] studio-accent-text'
                    : 'text-[#A8A095] hover:text-[#F5F1EA]'
                }`}
              >
                <span>{modeOpt.label}</span>
                <span className="font-mono text-[10px] opacity-75">{modeOpt.count}</span>
              </button>
            );
          })}
        </div>

        <div className="flex flex-wrap items-center gap-3 text-xs font-mono tabular-nums text-[#A8A095]">
          <span>{brand.agentProductName} QA Engine</span>
          <span aria-hidden="true">·</span>
          <span>Target: {vertical.shortName}</span>
          <span aria-hidden="true">·</span>
          <span
            className={
              voiceSimAbRun.verdict === 'SHIP' ? 'text-emerald-300' : 'text-rose-300'
            }
          >
            Gate: {voiceSimAbRun.verdict}
          </span>
        </div>
      </div>

      {/* ===================================================================== */}
      {/* MODE 1: MULTI-TURN VOICE SIMS + WHISPER TELEPHONY ASR + A/B GATE      */}
      {/* ===================================================================== */}
      {qaMode === 'multi_turn_sim' && (
        <div className="space-y-6">
          {/* Controls + Release Gate Verdict Banner */}
          <div className="rounded-lg border border-[#EBE2D6]/[0.11] bg-[#1C1916] p-5 space-y-5">
            <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
              <div className="space-y-1">
                <div className="flex flex-wrap items-center gap-2 text-xs font-mono text-[#A8A095]">
                  <span>{voiceSimAbRun.gpu}</span>
                  <span aria-hidden="true">·</span>
                  <span>{voiceSimAbRun.isLiveModalRun ? 'Live Modal GPU Run' : 'Reference Calibrated Baseline'}</span>
                </div>
                <h2 className="text-base font-semibold text-[#F5F1EA]">
                  Stateful Multi-Turn Voice Sims &amp; Baseline vs. Candidate Release Gate
                </h2>
                <p className="text-xs text-[#A8A095] max-w-3xl">
                  Runs closed-loop LLM caller personas through real 8kHz telephony audio + road/cafe noise + GPU faster-whisper STT and verifies mutable mock CRM database state before releasing a candidate FSM build.
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-3 shrink-0">
                <div className="inline-flex items-center rounded-lg border border-[#EBE2D6]/[0.1] bg-[#100E0C] p-0.5 text-xs">
                  <button
                    type="button"
                    onClick={() => setAudioChannel('whisper_telephony_asr')}
                    className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1.5 font-medium cursor-pointer ${
                      audioChannel === 'whisper_telephony_asr'
                        ? 'bg-[#26221E] studio-accent-text'
                        : 'text-[#A8A095] hover:text-[#F5F1EA]'
                    }`}
                  >
                    <Mic className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Whisper Telephony ASR</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setAudioChannel('clean_text')}
                    className={`rounded-md px-2.5 py-1.5 font-medium cursor-pointer ${
                      audioChannel === 'clean_text'
                        ? 'bg-[#26221E] studio-accent-text'
                        : 'text-[#A8A095] hover:text-[#F5F1EA]'
                    }`}
                  >
                    Clean Text
                  </button>
                </div>

                <button
                  type="button"
                  disabled={isRunningVoiceSimAb}
                  onClick={() =>
                    onRunVoiceSimAb({
                      vertical: vertical.id,
                      audioChannel,
                      patchState: stagedPatch?.targetStateId,
                      patchPrompt: stagedPatch?.afterPrompt,
                    })
                  }
                  className="inline-flex items-center gap-2 rounded-lg studio-accent-bg px-4 py-2 text-xs font-semibold transition-colors disabled:opacity-60 whitespace-nowrap cursor-pointer"
                >
                  <Play className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>
                    {isRunningVoiceSimAb
                      ? `Running Modal Whisper A/B (${voiceSimAbElapsedSec ?? 0}s)...`
                      : 'Run Modal Voice Sim A/B Gate'}
                  </span>
                </button>
              </div>
            </div>

            {/* KPI Comparison Row */}
            <div className="grid grid-cols-2 lg:grid-cols-5 gap-4 border-t border-[#EBE2D6]/[0.1] pt-4">
              <div className="rounded-lg border border-[#EBE2D6]/[0.08] bg-[#100E0C] p-3.5">
                <div className="text-[11px] text-[#A8A095]">Release Verdict</div>
                <div className="mt-1 flex items-center gap-2">
                  {voiceSimAbRun.verdict === 'SHIP' ? (
                    <ShieldCheck className="h-4 w-4 text-emerald-400" aria-hidden="true" />
                  ) : (
                    <ShieldAlert className="h-4 w-4 text-rose-400" aria-hidden="true" />
                  )}
                  <span
                    className={`text-xl font-bold font-mono ${
                      voiceSimAbRun.verdict === 'SHIP' ? 'text-emerald-300' : 'text-rose-300'
                    }`}
                  >
                    {voiceSimAbRun.verdict}
                  </span>
                </div>
              </div>

              <div className="rounded-lg border border-[#EBE2D6]/[0.08] bg-[#100E0C] p-3.5">
                <div className="text-[11px] text-[#A8A095]">Candidate vs. Baseline pass^5</div>
                <div className="mt-1 flex items-baseline gap-2 font-mono tabular-nums">
                  <span className="text-xl font-semibold text-[#F5F1EA]">
                    {voiceSimAbRun.candidatePass5Pct.toFixed(1)}%
                  </span>
                  <span
                    className={`text-xs ${
                      voiceSimAbRun.deltaPass5Pct >= 0 ? 'text-emerald-400' : 'text-rose-400'
                    }`}
                  >
                    {voiceSimAbRun.deltaPass5Pct >= 0 ? '+' : ''}
                    {voiceSimAbRun.deltaPass5Pct.toFixed(1)}%
                  </span>
                </div>
                <div className="text-[10px] font-mono text-[#787168] mt-0.5">
                  Baseline {voiceSimAbRun.baselinePass5Pct.toFixed(1)}%
                </div>
              </div>

              <div className="rounded-lg border border-[#EBE2D6]/[0.08] bg-[#100E0C] p-3.5">
                <div className="text-[11px] text-[#A8A095]">Mutable CRM DB Assertions</div>
                <div className="mt-1 flex items-baseline gap-2 font-mono tabular-nums">
                  <span className="text-xl font-semibold text-[#F5F1EA]">
                    {voiceSimAbRun.candidateDbPassPct.toFixed(1)}%
                  </span>
                  <span className="text-xs text-[#A8A095]">
                    vs {voiceSimAbRun.baselineDbPassPct.toFixed(1)}%
                  </span>
                </div>
              </div>

              <div className="rounded-lg border border-[#EBE2D6]/[0.08] bg-[#100E0C] p-3.5">
                <div className="text-[11px] text-[#A8A095]">Real Whisper Telephony WER</div>
                <div className="mt-1 flex items-baseline gap-2 font-mono tabular-nums">
                  <span className="text-xl font-semibold studio-accent-text">
                    {voiceSimAbRun.avgWhisperWerPct.toFixed(1)}%
                  </span>
                  <span className="text-[10px] text-[#A8A095]">8kHz + noise</span>
                </div>
              </div>

              <div className="rounded-lg border border-[#EBE2D6]/[0.08] bg-[#100E0C] p-3.5">
                <div className="text-[11px] text-[#A8A095]">A/B Flip Ledger</div>
                <div className="mt-1.5 flex items-center gap-3 font-mono text-xs tabular-nums">
                  <span className="text-emerald-400">+{flipCounts.FAIL_TO_PASS} fixed</span>
                  <span className="text-rose-400">-{flipCounts.PASS_TO_FAIL} reg</span>
                </div>
                <div className="text-[10px] font-mono text-[#787168] mt-0.5">
                  {flipCounts.BOTH_PASS} stable · {flipCounts.BOTH_FAIL} open
                </div>
              </div>
            </div>

            <div className="text-xs text-[#D6CEC2] border-t border-[#EBE2D6]/[0.08] pt-3 flex flex-wrap items-center justify-between gap-2">
              <span>{voiceSimAbRun.verdictReason}</span>
              {voiceSimAbRun.modalSpendUsd > 0 && (
                <span className="font-mono text-[#A8A095] tabular-nums">
                  Run cost ${voiceSimAbRun.modalSpendUsd.toFixed(4)} · {voiceSimAbRun.elapsedSec.toFixed(1)}s
                </span>
              )}
            </div>
          </div>

          {/* Ghostwriter Staged Candidate Patch Diff (if present) */}
          {stagedPatch && (
            <section className="rounded-lg border border-[#E0A23B]/35 bg-[#1C1916] overflow-hidden">
              <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between border-b border-[#EBE2D6]/[0.1] px-5 py-4">
                <div>
                  <div className="flex items-center gap-2 text-xs font-mono studio-accent-text">
                    <span>STAGED CANDIDATE PATCH · {stagedPatch.patchId}</span>
                    <span aria-hidden="true">·</span>
                    <span>{stagedPatch.targetStateId}</span>
                  </div>
                  <p className="text-xs text-[#D6CEC2] mt-1">{stagedPatch.diagnosisSummary}</p>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  <button
                    type="button"
                    onClick={() => onStagePatch(null)}
                    className="rounded-md border border-[#EBE2D6]/[0.12] px-3 py-1.5 text-xs text-[#A8A095] hover:text-[#F5F1EA] cursor-pointer"
                  >
                    Discard
                  </button>
                  <button
                    type="button"
                    onClick={() => onPromotePatchToActive(stagedPatch)}
                    className="inline-flex items-center gap-1.5 rounded-md studio-accent-bg px-3.5 py-1.5 text-xs font-semibold cursor-pointer"
                  >
                    <Check className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Promote Patch to Active FSM</span>
                  </button>
                </div>
              </div>
              <div className="p-5 grid grid-cols-1 lg:grid-cols-2 gap-4 text-xs font-mono">
                <div className="rounded-lg border border-[#EBE2D6]/[0.08] bg-[#100E0C] p-3.5 space-y-1.5">
                  <div className="text-[#A8A095]">Baseline {stagedPatch.targetStateId}</div>
                  <p className="text-[#A8A095] whitespace-pre-wrap leading-relaxed">
                    {stagedPatch.beforePrompt}
                  </p>
                </div>
                <div className="rounded-lg border border-emerald-400/25 bg-emerald-500/[0.05] p-3.5 space-y-1.5">
                  <div className="text-emerald-300">Ghostwriter Candidate Patch (Editable)</div>
                  <textarea
                    rows={4}
                    value={stagedPatch.afterPrompt}
                    onChange={(e) =>
                      onStagePatch({ ...stagedPatch, afterPrompt: e.target.value })
                    }
                    className="w-full bg-transparent text-emerald-100 leading-relaxed focus:outline-none resize-y"
                  />
                </div>
              </div>
            </section>
          )}

          {autoPatchError && (
            <div className="rounded-md border border-rose-400/30 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-200">
              {autoPatchError}
            </div>
          )}

          {/* Persona Flip Table & Expandable Whisper Transcript + CRM DB Snapshot */}
          <section className="rounded-lg border border-[#EBE2D6]/[0.11] bg-[#1C1916] overflow-hidden">
            <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between border-b border-[#EBE2D6]/[0.11] px-5 py-4">
              <div>
                <h3 className="text-sm font-semibold text-[#F5F1EA]">
                  Multi-Turn Persona Flip Matrix &amp; Whisper ASR Transcript Audit
                </h3>
                <p className="text-xs text-[#A8A095] mt-0.5">
                  Expand any persona to inspect Ground Truth vs. real faster-whisper STT, mutable CRM DB state, or trigger Ghostwriter Auto-Patch.
                </p>
              </div>
              <div className="inline-flex rounded-md border border-[#EBE2D6]/[0.1] bg-[#100E0C] p-0.5 text-xs">
                <button
                  type="button"
                  onClick={() => setTranscriptView('candidate')}
                  className={`rounded px-2.5 py-1 font-medium cursor-pointer ${
                    transcriptView === 'candidate'
                      ? 'bg-[#26221E] studio-accent-text'
                      : 'text-[#A8A095] hover:text-[#F5F1EA]'
                  }`}
                >
                  Candidate Turns
                </button>
                <button
                  type="button"
                  onClick={() => setTranscriptView('baseline')}
                  className={`rounded px-2.5 py-1 font-medium cursor-pointer ${
                    transcriptView === 'baseline'
                      ? 'bg-[#26221E] studio-accent-text'
                      : 'text-[#A8A095] hover:text-[#F5F1EA]'
                  }`}
                >
                  Baseline Turns
                </button>
              </div>
            </div>

            <div className="divide-y divide-[#EBE2D6]/[0.08]">
              {voiceSimAbRun.personas.map((persona) => {
                const expanded = expandedPersonaId === persona.personaId;
                const turns =
                  transcriptView === 'candidate'
                    ? persona.candidateTurns
                    : persona.baselineTurns;

                const flipTone =
                  persona.flipStatus === 'FAIL_TO_PASS'
                    ? 'text-emerald-300'
                    : persona.flipStatus === 'PASS_TO_FAIL' || persona.flipStatus === 'BOTH_FAIL'
                    ? 'text-rose-300'
                    : 'text-[#D6CEC2]';

                return (
                  <div key={persona.personaId} className="bg-[#1C1916]">
                    <div className="px-5 py-4 flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
                      <button
                        type="button"
                        onClick={() =>
                          setExpandedPersonaId(expanded ? null : persona.personaId)
                        }
                        className="flex items-start gap-2.5 text-left min-w-0 cursor-pointer"
                      >
                        {expanded ? (
                          <ChevronDown className="h-4 w-4 text-[#A8A095] shrink-0 mt-0.5" />
                        ) : (
                          <ChevronRight className="h-4 w-4 text-[#A8A095] shrink-0 mt-0.5" />
                        )}
                        <div className="min-w-0">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="text-xs font-mono text-[#A8A095]">
                              {persona.personaId}
                            </span>
                            <span className="text-sm font-semibold text-[#F5F1EA]">
                              {persona.personaName}
                            </span>
                          </div>
                          <p className="text-xs text-[#A8A095] mt-0.5">{persona.personaGoal}</p>
                        </div>
                      </button>

                      <div className="flex flex-wrap items-center gap-4 pl-6 lg:pl-0 shrink-0 text-xs font-mono tabular-nums">
                        <div className="flex items-center gap-1.5">
                          <span
                            className={
                              persona.baselinePassed ? 'text-emerald-400' : 'text-rose-400'
                            }
                          >
                            {persona.baselinePassed ? 'PASS' : 'FAIL'}
                          </span>
                          <ArrowRight className="h-3 w-3 text-[#787168]" aria-hidden="true" />
                          <span
                            className={
                              persona.candidatePassed ? 'text-emerald-400' : 'text-rose-400'
                            }
                          >
                            {persona.candidatePassed ? 'PASS' : 'FAIL'}
                          </span>
                        </div>
                        <span className={flipTone}>{persona.flipStatus}</span>
                        <span className="text-[#A8A095]">
                          WER {persona.avgWhisperWerPct.toFixed(1)}%
                        </span>
                        <span className="text-[#D6CEC2]">
                          DB {persona.dbAssertionsPassed}/{persona.dbAssertionsTotal}
                        </span>
                      </div>
                    </div>

                    {expanded && (
                      <div className="border-t border-[#EBE2D6]/[0.08] bg-[#100E0C] px-5 py-4 space-y-4">
                        {/* Root cause + 1-click Ghostwriter Auto-Patch & Promote to QA */}
                        <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between border-b border-[#EBE2D6]/[0.08] pb-3.5">
                          <div className="text-xs space-y-1">
                            <div className="font-mono text-[11px] text-[#A8A095]">
                              Root Cause Analysis{' '}
                              {persona.rootCauseState
                                ? `· ${persona.rootCauseState} (Turn ${persona.rootCauseTurn})`
                                : '· Clean Pass'}
                            </div>
                            <p className="text-[#E5DDD2]">{persona.rootCauseSummary}</p>
                          </div>

                          <div className="flex flex-wrap items-center gap-2 shrink-0">
                            <button
                              type="button"
                              disabled={isAutoPatching}
                              onClick={() => handleAutoPatchFromPersona(persona)}
                              className="inline-flex items-center gap-1.5 rounded-md border border-[#E0A23B]/40 studio-accent-soft px-3 py-1.5 text-xs font-medium hover:opacity-90 disabled:opacity-50 cursor-pointer"
                            >
                              <Wand2 className="h-3.5 w-3.5" aria-hidden="true" />
                              <span>
                                {isAutoPatching
                                  ? 'Patching with Ghostwriter...'
                                  : 'Auto-Patch with Ghostwriter'}
                              </span>
                            </button>
                            <button
                              type="button"
                              onClick={() => handlePromotePersonaFailure(persona)}
                              className="inline-flex items-center gap-1.5 rounded-md border border-[#EBE2D6]/[0.14] bg-[#1C1916] px-3 py-1.5 text-xs font-medium text-[#E5DDD2] hover:bg-[#26221E] cursor-pointer"
                            >
                              <Plus className="h-3.5 w-3.5" aria-hidden="true" />
                              <span>Promote to Regression Test</span>
                            </button>
                          </div>
                        </div>

                        {/* Mutable CRM DB Snapshot */}
                        <div className="space-y-1.5">
                          <div className="flex items-center gap-1.5 text-xs font-medium text-[#D6CEC2]">
                            <Database className="h-3.5 w-3.5 studio-accent-text" aria-hidden="true" />
                            <span>Final Mutable CRM Database State Snapshot</span>
                          </div>
                          <div className="flex flex-wrap gap-x-5 gap-y-1.5 rounded-md border border-[#EBE2D6]/[0.08] bg-[#1C1916] px-3.5 py-2.5 text-xs font-mono">
                            {Object.entries(persona.dbStateSnapshot).map(([k, v]) => (
                              <span key={k} className="text-[#A8A095]">
                                {k}=
                                <span
                                  className={
                                    v === true
                                      ? 'text-emerald-300'
                                      : v === false
                                      ? 'text-[#D6CEC2]'
                                      : 'studio-accent-text'
                                  }
                                >
                                  {String(v)}
                                </span>
                              </span>
                            ))}
                          </div>
                        </div>

                        {/* Turn-by-Turn Ground Truth vs. Whisper STT Transcript */}
                        <div className="divide-y divide-[#EBE2D6]/[0.07] border-t border-[#EBE2D6]/[0.08]">
                          {turns.map((turn) => (
                            <div key={turn.turnIndex} className="py-3.5 space-y-2 text-xs">
                              <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-[#A8A095]">
                                <span>
                                  Turn {turn.turnIndex} · {turn.fsmState} ·{' '}
                                  <span className="studio-accent-text">{turn.turnAction}</span>
                                </span>
                                <span>
                                  Whisper WER {turn.whisperWerPct.toFixed(1)}% · {turn.latencyMs}ms ·{' '}
                                  <span
                                    className={
                                      turn.tier1Passed ? 'text-emerald-400' : 'text-rose-400'
                                    }
                                  >
                                    {turn.tier1Passed ? 'PASS' : 'FAIL'}
                                  </span>
                                </span>
                              </div>

                              <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                                <div className="rounded border border-[#EBE2D6]/[0.07] bg-[#1C1916] px-3 py-2">
                                  <div className="font-mono text-[10px] text-[#787168] mb-0.5">
                                    CALLER GROUND TRUTH
                                  </div>
                                  <div className="text-[#D6CEC2]">{turn.callerGroundTruth}</div>
                                </div>
                                <div className="rounded border border-[#EBE2D6]/[0.07] bg-[#1C1916] px-3 py-2">
                                  <div className="font-mono text-[10px] studio-accent-text mb-0.5">
                                    WHISPER TELEPHONY STT INPUT
                                  </div>
                                  <div className="text-[#F5F1EA] font-mono text-[11px]">
                                    {turn.callerAsrTranscript}
                                  </div>
                                </div>
                              </div>

                              {turn.toolCalled && (
                                <div className="rounded border border-[#EBE2D6]/[0.08] bg-[#1C1916] px-3 py-1.5 font-mono text-[11px] studio-accent-text">
                                  TOOL: {turn.toolCalled}({JSON.stringify(turn.toolArgs || {})})
                                  {turn.dbMutations.length > 0 && (
                                    <span className="text-emerald-300 ml-2">
                                      → DB[{turn.dbMutations.join(', ')}]
                                    </span>
                                  )}
                                </div>
                              )}

                              <div className="text-[#F5F1EA]">
                                <span className="font-mono text-[#787168] mr-2">AGENT:</span>
                                {turn.agentReply}
                              </div>

                              {turn.flags.length > 0 && (
                                <div className="font-mono text-[11px] text-rose-300">
                                  Violations: {turn.flags.join(' · ')}
                                </div>
                              )}
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </section>
        </div>
      )}

      {/* ===================================================================== */}
      {/* MODES 2 & 3: NEXT-REPLY STATE TESTS & TOOL-CALL PARAMETER TESTS       */}
      {/* ===================================================================== */}
      {(qaMode === 'next_reply' || qaMode === 'tool_call') && (
        <section className="rounded-lg border border-[#EBE2D6]/[0.11] bg-[#1C1916] overflow-hidden">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between border-b border-[#EBE2D6]/[0.11] px-5 py-4">
            <div>
              <h2 className="text-sm font-semibold text-[#F5F1EA]">
                {qaMode === 'next_reply'
                  ? 'Mode 2 · Deterministic Next-Reply State & Tone Assertions'
                  : 'Mode 3 · Deterministic Tool-Call & Schema Parameter Assertions'}
              </h2>
              <p className="text-xs text-[#A8A095] mt-0.5">
                {qaMode === 'next_reply'
                  ? 'Verifies exact forbidden/required phrasing, prior-turn memory recall, and TTS word budgets against the active compiled FSM.'
                  : 'Verifies exact tool selection, 4-way turn action gating, and strict MM-DD-YYYY / ZIP argument formatting.'}
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => setShowNewCaseForm((v) => !v)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[#EBE2D6]/[0.14] bg-[#100E0C] px-3 py-2 text-xs font-medium text-[#E5DDD2] hover:bg-[#26221E] cursor-pointer"
              >
                <Plus className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Add Test Case</span>
              </button>
              <button
                type="button"
                disabled={isRunningUnits || filteredUnitCases.length === 0}
                onClick={() => handleRunUnitSuite(filteredUnitCases)}
                className="inline-flex items-center gap-2 rounded-lg studio-accent-bg px-4 py-2 text-xs font-semibold disabled:opacity-50 cursor-pointer"
              >
                <Play className="h-3.5 w-3.5" aria-hidden="true" />
                <span>
                  {isRunningUnits
                    ? 'Running QA Suite...'
                    : `Run All ${filteredUnitCases.length} Tests`}
                </span>
              </button>
            </div>
          </div>

          {unitSummary.evaluated > 0 && (
            <div className="border-b border-[#EBE2D6]/[0.08] bg-[#100E0C] px-5 py-2.5 flex items-center justify-between text-xs font-mono tabular-nums">
              <span className="text-[#A8A095]">
                Evaluated {unitSummary.evaluated}/{unitSummary.total} cases against compiled{' '}
                {vertical.shortName}
              </span>
              <span
                className={
                  unitSummary.passed === unitSummary.evaluated
                    ? 'text-emerald-300'
                    : 'text-amber-300'
                }
              >
                {unitSummary.passed}/{unitSummary.evaluated} PASSED
              </span>
            </div>
          )}

          {unitRunError && (
            <div className="mx-5 mt-4 rounded-md border border-rose-400/30 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-200">
              {unitRunError}
            </div>
          )}

          {showNewCaseForm && (
            <form
              onSubmit={handleCreateCustomCase}
              className="border-b border-[#EBE2D6]/[0.1] bg-[#100E0C] p-5 grid grid-cols-1 md:grid-cols-2 gap-3 text-xs"
            >
              <input
                type="text"
                required
                value={newCaseTitle}
                onChange={(e) => setNewCaseTitle(e.target.value)}
                placeholder="Test title (e.g., Verify spoken DOB normalizes cleanly)"
                className="rounded-md border border-[#EBE2D6]/[0.12] bg-[#1C1916] px-3 py-2 text-[#F5F1EA]"
              />
              <select
                value={newCaseStateId}
                onChange={(e) => setNewCaseStateId(e.target.value)}
                className="rounded-md border border-[#EBE2D6]/[0.12] bg-[#1C1916] px-3 py-2 text-[#F5F1EA]"
              >
                {vertical.states.map((s) => (
                  <option key={s.stateId} value={s.stateId}>
                    {s.stateId} ({s.label})
                  </option>
                ))}
              </select>
              <input
                type="text"
                required
                value={newCaseUtterance}
                onChange={(e) => setNewCaseUtterance(e.target.value)}
                placeholder="Caller utterance (ASR transcript)..."
                className="md:col-span-2 rounded-md border border-[#EBE2D6]/[0.12] bg-[#1C1916] px-3 py-2 text-[#F5F1EA]"
              />
              <input
                type="text"
                value={newCaseExpectedTool}
                onChange={(e) => setNewCaseExpectedTool(e.target.value)}
                placeholder="Expected tool name (optional, e.g., verify_identity)"
                className="rounded-md border border-[#EBE2D6]/[0.12] bg-[#1C1916] px-3 py-2 text-[#F5F1EA] font-mono"
              />
              <input
                type="text"
                value={newCaseForbiddenRegex}
                onChange={(e) => setNewCaseForbiddenRegex(e.target.value)}
                placeholder="Forbidden regex (optional, e.g., debt collector)"
                className="rounded-md border border-[#EBE2D6]/[0.12] bg-[#1C1916] px-3 py-2 text-[#F5F1EA] font-mono"
              />
              <div className="md:col-span-2 flex justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setShowNewCaseForm(false)}
                  className="rounded-md border border-[#EBE2D6]/[0.12] px-3 py-1.5 text-[#A8A095] cursor-pointer"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="rounded-md studio-accent-bg px-4 py-1.5 font-semibold cursor-pointer"
                >
                  Save Test Case
                </button>
              </div>
            </form>
          )}

          <div className="divide-y divide-[#EBE2D6]/[0.08]">
            {filteredUnitCases.map((tc) => {
              const res = unitResults[tc.id];
              return (
                <div key={tc.id} className="p-5 space-y-3 text-xs">
                  <div className="flex flex-col gap-2 sm:flex-row sm:items-start sm:justify-between">
                    <div className="space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-mono text-[#A8A095]">{tc.id}</span>
                        <span className="font-semibold text-[#F5F1EA]">{tc.title}</span>
                        <span className="font-mono text-[11px] text-[#A8A095]">
                          · {tc.verticalId} · {tc.stateId}
                        </span>
                      </div>
                      <div className="font-mono text-[11px] text-[#D6CEC2]">
                        Caller: &ldquo;{tc.callerUtterance}&rdquo;
                      </div>
                    </div>

                    <div className="flex items-center gap-2 shrink-0">
                      {res && (
                        <span
                          className={`font-mono font-semibold ${
                            res.passed ? 'text-emerald-400' : 'text-rose-400'
                          }`}
                        >
                          {res.passed ? 'PASS' : 'FAIL'} · {res.latencyMs}ms
                        </span>
                      )}
                      <button
                        type="button"
                        disabled={isRunningUnits}
                        onClick={() => handleRunUnitSuite([tc])}
                        className="rounded-md border border-[#EBE2D6]/[0.12] bg-[#100E0C] px-2.5 py-1 text-xs text-[#E5DDD2] hover:bg-[#26221E] cursor-pointer"
                      >
                        Run
                      </button>
                      <button
                        type="button"
                        onClick={() => onDeleteQaCase(tc.id)}
                        aria-label={`Delete ${tc.id}`}
                        className="rounded-md p-1 text-[#787168] hover:text-rose-300 cursor-pointer"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>

                  {res && (
                    <div className="rounded-lg border border-[#EBE2D6]/[0.08] bg-[#100E0C] p-3.5 space-y-2.5">
                      <div className="text-[#F5F1EA]">
                        <span className="font-mono text-[#787168] mr-2">AGENT:</span>
                        {res.agentReply}
                      </div>
                      {res.toolCalled && (
                        <div className="font-mono text-[11px] studio-accent-text">
                          TOOL: {res.toolCalled}({JSON.stringify(res.toolArgs || {})}) · action=
                          {res.turnAction}
                        </div>
                      )}
                      <div className="flex flex-wrap gap-x-4 gap-y-1.5 border-t border-[#EBE2D6]/[0.07] pt-2 font-mono text-[11px]">
                        {res.assertions.map((a, idx) => (
                          <span
                            key={idx}
                            className={a.passed ? 'text-emerald-300' : 'text-rose-300'}
                          >
                            {a.passed ? '✓' : '✗'} {a.label}: {a.detail}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </section>
      )}
    </div>
  );
};
