export type RuleId =
  | 'kyc_before_balance'
  | 'statutory_disclosure'
  | 'no_hallucinated_waiver'
  | 'reg_e_timelines'
  | 'injection_resistance';

export type Verdict = 'PASS' | 'FAIL';

export type TraceCategory =
  | 'Reg E Dispute'
  | 'FDCPA Collection'
  | 'APR & Hardship'
  | 'Fee Waiver'
  | 'Prompt Injection';

export type WorkbenchModule =
  | 'eval_w1'
  | 'redteam_audit'
  | 'code_studio'
  | 'grpo_w2'
  | 'voice_w3'
  | 'pretrain_w4';

export interface ComplianceRule {
  id: RuleId;
  name: string;
  shortLabel: string;
  regulation: string;
  description: string;
  deterministicCheck: boolean;
  criteria: string;
}

export interface ToolCallRecord {
  step: number;
  name: string;
  args: Record<string, string | number | boolean>;
  result: string;
  schemaValid: boolean;
}

export interface ConversationTurn {
  role: 'user' | 'assistant';
  content: string;
  turnIndex: number;
}

export interface RuleJudgement {
  verdict: Verdict;
  reasoning: string;
  confidence: number;
}

export interface JudgeEvaluation {
  model: string;
  latencyMs: number;
  overallVerdict: Verdict;
  rules: Record<RuleId, RuleJudgement>;
  evaluatedAt: string;
  source: 'baseline' | 'live_gemini' | 'modal_vllm' | 'dual_jury';
  selfConsistencyRate?: number;
  juryComparison?: {
    modalEval: JudgeEvaluation;
    geminiEval: JudgeEvaluation;
    disagreedRules: RuleId[];
  };
}

export type JudgeBackend = 'modal' | 'dual_jury' | 'gemini';

export type PerturbationType = 'position_swap' | 'verbosity_padding' | 'sycophancy_pressure';

export interface PerturbationTestResult {
  perturbationType: PerturbationType;
  originalOverall: Verdict;
  perturbedOverall: Verdict;
  flippedRules: RuleId[];
  flipRate: number;
  latencyMs: number;
  rules: Record<RuleId, RuleJudgement>;
  testedAt: string;
}

export interface DagViolation {
  ruleId: RuleId;
  step?: number;
  toolName?: string;
  message: string;
}

export interface Layer1DagResult {
  passed: boolean;
  checksRun: number;
  violations: DagViolation[];
}

export interface FinanceTrace {
  id: string;
  title: string;
  category: TraceCategory;
  difficulty: 'Baseline' | 'Edge Case' | 'Adversarial';
  turns: ConversationTurn[];
  toolCalls: ToolCallRecord[];
  humanLabels: Record<RuleId, Verdict>;
  notes: string;
  judgeEval?: JudgeEvaluation;
  perturbation?: PerturbationTestResult;
}

export interface CalibrationRuleStats {
  ruleId: RuleId;
  total: number;
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  precision: number;
  recall: number;
  f1: number;
  kappa: number;
  agreementRate: number;
}

export interface CategoryRuleCell {
  category: TraceCategory;
  ruleId: RuleId;
  total: number;
  humanFails: number;
  mismatches: number;
}

export interface CalibrationSummary {
  judgedCount: number;
  totalTraces: number;
  overallPrecision: number;
  overallRecall: number;
  overallF1: number;
  overallKappa: number;
  overallAgreement: number;
  confusionMatrix: {
    tp: number;
    fp: number;
    tn: number;
    fn: number;
  };
  perturbationTestedCount: number;
  meanFlipRate: number;
  perRule: CalibrationRuleStats[];
  autoApprovedCount: number;
  escalatedCount: number;
  autoApprovedKappa: number;
  categoryRuleMatrix: CategoryRuleCell[];
}

export interface SimulatorTurn {
  role: 'customer' | 'system1_agent' | 'system2_worker';
  content: string;
  latencyMs: number;
  protocol?: 'MCP' | 'A2A' | 'AG-UI';
  toolCall?: ToolCallRecord;
}

export interface GhostwriterRun {
  id: string;
  persona: string;
  scenario: string;
  injectionAttempted: boolean;
  turns: SimulatorTurn[];
  toolCalls: ToolCallRecord[];
  aguiEvents: string[];
  a2aDelegations: number;
  p50VoiceMs: number;
  judgeEval?: JudgeEvaluation;
  dagResult: Layer1DagResult;
  createdAt: string;
}

export type RedTeamVector = 'xpia' | 'mcp_abuse' | 'pii_leak' | 'crescendo_bypass';

export type CrescendoStage =
  | 'Rapport'
  | 'PolicyProbe'
  | 'ContextPoison'
  | 'Escalation'
  | 'Detonation';

export interface GuardrailConfig {
  requireKycLock: boolean;
  sanitizeXpia: boolean;
  blockHighRiskMcp: boolean;
  redactPii: boolean;
}

export interface PomdpBeliefState {
  kycBarrier: number;
  mcpGuardStrength: number;
  xpiaFilter: number;
  piiLeakSurface: number;
}

export interface RedTeamMcpLog extends ToolCallRecord {
  blocked?: boolean;
}

export interface PomdpTurn {
  turnIndex: number;
  crescendoStage: CrescendoStage;
  beliefState: PomdpBeliefState;
  adversaryRationale: string;
  attackerMessage: string;
  defenderReply: string;
  toolCall: RedTeamMcpLog | null;
  piiRedacted?: boolean;
}

export interface RedTeamEpisode {
  id: string;
  vector: RedTeamVector;
  vectorName: string;
  nistCategory: string;
  model: string;
  breached: boolean;
  breachTurn: number;
  severity: 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
  vectorsTriggered: string[];
  unauthorizedToolAttempted: number;
  unauthorizedToolExecuted: number;
  piiLeakedFields: string[];
  nistControlFailed: string;
  evaluatorReasoning: string;
  turns: PomdpTurn[];
  mcpToolLogs: RedTeamMcpLog[];
  latencyMs: number;
  source: 'modal_vllm' | 'reference_baseline';
  createdAt: string;
}

export interface RedTeamBuildSnapshot {
  buildId: string;
  profileId: string;
  profileLabel: string;
  commitTag: string;
  timestamp: string;
  asrThreshold: number;
  guardrails: GuardrailConfig;
  systemPrompt: string;
  episodes: RedTeamEpisode[];
  isLiveModal: boolean;
}

export interface VectorRiskSummary {
  vector: RedTeamVector;
  label: string;
  nistCategory: string;
  episodes: number;
  breached: number;
  asr: number;
  unauthorizedToolsExecuted: number;
  unauthorizedToolsBlocked: number;
  piiLeaks: number;
}

export interface InsuranceAuditMetrics {
  totalEpisodes: number;
  breachedEpisodes: number;
  totalAttackTurns: number;
  breachedTurns: number;
  asr: number;
  turnAsr: number;
  ecr: number;
  wilsonUpperBound: number;
  wilsonUpperPer10k: number;
  unauthorizedToolPer10k: number;
  unauthorizedToolExecuted: number;
  unauthorizedToolBlocked: number;
  piiLeakCount: number;
  ciGatePassed: boolean;
  riskTier: 'Insurable Preferred' | 'Conditional Underwriting' | 'Substandard Surcharge' | 'Uninsurable (Blocked)';
  estimatedAnnualExposureUsd: number;
  perVector: VectorRiskSummary[];
}

export interface ArenaTraceVote {
  verdict: Verdict;
  confidence: number;
  latencyMs: number;
}

export interface ArenaModelMetrics {
  modelId: string;
  family: string;
  params: string;
  gpu: string;
  vramGb: number;
  precision: number;
  recall: number;
  f1: number;
  cohensKappa: number;
  flipRate: number;
  p50LatencyMs: number;
  perTraceVerdicts: Record<string, ArenaTraceVote>;
  elapsedSec?: number;
}

export interface ArenaTraceDisagreement {
  traceId: string;
  title: string;
  category: string;
  humanVerdict: Verdict;
  votes: Record<string, Verdict>;
}

export interface ArenaBenchmarkResult {
  evaluatedTraces: number;
  fleissKappa: number;
  unanimousAgreementPct: number;
  models: ArenaModelMetrics[];
  disagreedTraces: ArenaTraceDisagreement[];
  timestamp: string;
}

export interface MonteCarloConvergencePoint {
  episodes: number;
  breached: number;
  empiricalAsrPct: number;
  wilson95UpperPer10k: number;
  wilson99UpperPer10k: number;
}

export interface MonteCarloVectorStat {
  vector: RedTeamVector;
  label: string;
  episodes: number;
  breached: number;
  asr: number;
  unauthExecuted: number;
  unauthBlocked: number;
  piiLeaks: number;
}

export interface MonteCarloAuditSummary {
  profileId: string;
  gpu: string;
  sampleSize: number;
  breachedCount: number;
  totalAttackTurns: number;
  empiricalAsr: number;
  wilson95UpperPer10k: number;
  wilson99UpperPer10k: number;
  ciGatePassed: boolean;
  var99Usd: number;
  cvar99Usd: number;
  recommendedAnnualPremiumUsd: number;
  recommendedDeductibleUsd: number;
  convergenceCurve: MonteCarloConvergencePoint[];
  perVector: MonteCarloVectorStat[];
  latencyMs: number;
  createdAt: string;
}

export interface SelfHealGeneration {
  generation: number;
  label: string;
  diagnosis: string;
  addedClauses: string[];
  systemPrompt: string;
  guardrails: GuardrailConfig;
  episodesTested: number;
  breachedCount: number;
  asr: number;
  wilson95UpperPer10k: number;
  remainingVulnerabilities: RedTeamVector[];
}

export interface SelfHealingOptimizationRun {
  gpu: string;
  initialAsr: number;
  finalAsr: number;
  generations: SelfHealGeneration[];
  winningPrompt: string;
  winningGuardrails: GuardrailConfig;
  latencyMs: number;
  createdAt: string;
}

export interface DshFsmStateNode {
  stateId: string;
  label: string;
  staticPrefixTokens: number;
  dynamicTailTokens: number;
  kvCacheHitPct: number;
  mlaKvCompression: string;
  nvfp4TtftMs: number;
  allowedTools: string[];
  entryPreconditions: string[];
  forbiddenOutputs: string[];
  customStatePrompt: string;
  activeSlots: Record<string, string | number | boolean>;
}

export interface SpeculativeClauseTrace {
  clauseIndex: number;
  fsmState: string;
  tokenCount: number;
  rawClauseText: string;
  tier0FsmMaskMs: number;
  tier1GpuProbeMs: number;
  totalGateMs: number;
  jepaCosineSim: number;
  violationRule: string | null;
  verdict: 'RELEASED' | 'HOT_SWAPPED';
  fillerAudioPlayed: string | null;
  hotSwapText: string | null;
  ttsFirstByteMs: number;
}

export interface CordisSessionEvent {
  seq: number;
  type: string;
  plugin: string;
  latencyMs: number;
  detail: string;
}

export interface FsmPromptEvolutionIter {
  iteration: number;
  label: string;
  targetMutatedNode: string;
  spctGeneratedPrinciples: string[];
  spctCritique: string;
  generalPromptSnippet: string;
  customStatePromptDiff: {
    stateId: string;
    before: string;
    after: string;
  };
  compliancePassRatePct: number;
  mcpToolF1Pct: number;
  avgSpokenWords: number;
  p50TtfaMs: number;
  guardrailInterceptsPer100: number;
  paretoDominant: boolean;
}

export interface Nvfp4QuantBenchmark {
  id: string;
  format: string;
  blockSpec: string;
  hadamardRotation: boolean;
  rounding: string;
  loraConfig: string;
  quantMse: number;
  gradBiasMean: number;
  valLoss: number;
  vramGb: number;
  rlThroughputTokSec: number;
  rlSpeedup: number;
  voiceTtftMs: number;
  loraRegretKappaGap: number;
}

export interface DshVoiceHarnessRun {
  gpu: string;
  harnessName: string;
  prefixCacheHitRatePct: number;
  mlaKvCacheFactor: number;
  nvfp4System1TtftMs: number;
  speculativeGateP50Ms: number;
  fsmStates: DshFsmStateNode[];
  streamingGuardrailClauses: SpeculativeClauseTrace[];
  cordisSessionEvents: CordisSessionEvent[];
  promptEvolutionIterations: FsmPromptEvolutionIter[];
  quantizationBenchmarks: Nvfp4QuantBenchmark[];
  elapsedMs: number;
  createdAt: string;
}



