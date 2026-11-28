import {
  CompiledFsmAgent,
  CompiledSkillConflict,
  LiveCallTurnAudit,
  SkillCompilationTarget,
  VoiceSkillId,
  VoiceSkillPackage,
  VoiceTurnAction,
  VoiceVerticalSpec,
} from '../types';

export function compileFsmAgent(
  vertical: VoiceVerticalSpec,
  allSkills: VoiceSkillPackage[],
  installedSkillIds: VoiceSkillId[],
  target: SkillCompilationTarget
): CompiledFsmAgent {
  const activeSkills = allSkills.filter((s) => installedSkillIds.includes(s.id));
  const conflicts: CompiledSkillConflict[] = [];

  const hasPayment = installedSkillIds.includes('payment_capture_settlement');
  const hasProbing = installedSkillIds.includes('empathetic_probing');
  const hasDate = installedSkillIds.includes('spoken_date_mmddyyyy');
  const has4Way = installedSkillIds.includes('turn_action_4way');
  const hasRpc = installedSkillIds.includes('rpc_outbound_opener');
  const hasRetention = installedSkillIds.includes('objection_retention_framing');

  if (vertical.id === 'hospital_billing' && hasPayment && hasProbing) {
    conflicts.push({
      severity: 'resolved',
      between: 'Healthcare RCM (Payer/Aid) ↔ Payment Capture',
      description:
        'Default payment urgency clauses can override pending insurance claim checks and patient financial aid screening.',
      resolutionRule:
        'Scoped payment_capture strictly to STATE_RESOLUTION_PAYMENT and gated entry on insurance/EOB review first.',
    });
  }

  if (
    (vertical.id === 'prime_bank' || vertical.id === 'first_party_servicing') &&
    hasPayment &&
    hasRetention
  ) {
    conflicts.push({
      severity: 'resolved',
      between: `${vertical.shortName} Brand Retention ↔ Payment Capture`,
      description:
        'Hard-close payment phrasing clashes with high-trust original-creditor and prime relationship banking tone.',
      resolutionRule:
        'Prioritized retention/forbearance framing in STATE_SITUATION_PROBING and restricted direct payment capture to confirmed intent.',
    });
  }

  if (vertical.id === 'auto_lending' && hasPayment && hasProbing) {
    conflicts.push({
      severity: 'resolved',
      between: 'Auto Loan Deferral/Extension ↔ Immediate Cure Capture',
      description:
        'Pushing full past-due cure immediately can bypass 1–2 month payment extension eligibility for temporarily cash-strapped borrowers.',
      resolutionRule:
        'Inserted check_loan_deferral before schedule_payment whenever borrower reports short-term cashflow crunch.',
    });
  }

  if (vertical.id === 'outbound_campaign' && hasRpc && !has4Way) {
    conflicts.push({
      severity: 'warning',
      between: 'Outbound RPC Hook ↔ 4-Way Turn Timing',
      description:
        'Without 4-Way Turn Action Calibration, outbound opening hooks risk dead-air latency during AMD/callback logging.',
      resolutionRule:
        'Install 4-Way Turn Action Calibration so STATE_OPENING uses reply_and_tool with 0ms dead air.',
    });
  }

  if (vertical.id === 'tax_debt' && hasPayment && !hasDate) {
    conflicts.push({
      severity: 'warning',
      between: 'Tax Resolution Intake ↔ Spoken Date Normalization',
      description:
        'Unfiled tax years and IRS installment start dates frequently fail backend schema checks without MM-DD-YYYY normalization.',
      resolutionRule:
        'Install Spoken Date Normalization (MM-DD-YYYY) to normalize spoken tax deadlines and installment dates.',
    });
  }

  if (vertical.id === 'debt_collector' && hasProbing && !has4Way) {
    conflicts.push({
      severity: 'warning',
      between: 'Empathetic Probing ↔ Verification Gate Lock',
      description:
        'Without 4-Way Turn Action Calibration, empathetic probing increases risk of disclosing balance before verify_identity completes.',
      resolutionRule:
        'Install 4-Way Turn Action Calibration to lock tool_then_reply on STATE_VERIFY_IDENTITY.',
    });
  }

  if (hasDate && hasPayment) {
    conflicts.push({
      severity: 'resolved',
      between: 'Spoken Date (MM-DD-YYYY) ↔ TTS Prosody',
      description:
        'Raw MM-DD-YYYY formatting in payment/callback readbacks causes unnatural TTS speech ("twelve dash zero five").',
      resolutionRule:
        'Split output contract: strict MM-DD-YYYY in tool JSON arguments only; natural spoken month/day in TTS reply text.',
    });
  }

  const baseGeneralTokens = Math.round(vertical.baseGeneralPrompt.split(/\s+/).length * 1.35);
  const naiveSkillTokens = activeSkills.reduce((acc, s) => acc + s.naiveTokenCost, 0);
  const compiledSkillTokens =
    target === 'sonnet_4_6_prompt'
      ? activeSkills.reduce((acc, s) => acc + s.compiledTokenCost, 0)
      : 0; // Weight-space TIES / FSM-Pinned LoRA adds 0 extra prompt tokens

  const naivePromptTokens = baseGeneralTokens + naiveSkillTokens;
  const compiledPromptTokens = baseGeneralTokens + compiledSkillTokens;
  const tokenSavingsPct =
    naivePromptTokens > 0
      ? Number((((naivePromptTokens - compiledPromptTokens) / naivePromptTokens) * 100).toFixed(1))
      : 0;

  const generalInvariantsBlock =
    target === 'sonnet_4_6_prompt' && activeSkills.length > 0
      ? `\n\n[COMPILED ZERO-LATENCY SKILL INVARIANTS · KV-PINNED]\n${activeSkills
          .map((s, idx) => `${idx + 1}. ${s.generalInvariant}`)
          .join('\n')}`
      : target !== 'sonnet_4_6_prompt' && activeSkills.length > 0
      ? `\n\n[WEIGHT-SPACE SKILL LORA ACTIVE · 0 EXTRA PROMPT TOKENS]\nActive merged LoRAs: ${activeSkills
          .map((s) => `${s.id}@r${s.loraRank}`)
          .join(', ')}`
      : '';

  const compiledGeneralPrompt = `${vertical.baseGeneralPrompt}${generalInvariantsBlock}`;

  const compiledStates = vertical.states.map((st) => {
    const relevantSkills = activeSkills.filter((s) => Boolean(s.stateHooks[st.stateId]));
    const hookLines =
      target === 'sonnet_4_6_prompt' && relevantSkills.length > 0
        ? `\n${relevantSkills.map((s) => `- [${s.id}] ${s.stateHooks[st.stateId]}`).join('\n')}`
        : '';

    const loraBundleLabel =
      target === 'sonnet_4_6_prompt'
        ? 'Prompt-Space (Sonnet 4.6)'
        : target === 'modal_ties_lora'
        ? `TIES-Merged Soup (${activeSkills.length} skills)`
        : relevantSkills.length > 0
        ? `State-Pinned LoRA (${relevantSkills.map((s) => s.id).join(' + ')})`
        : 'Base Vertical Adapter';

    return {
      stateId: st.stateId,
      label: st.label,
      compiledStatePrompt: `[FSM_STATE: ${st.stateId}] ${st.baseStatePrompt}${hookLines}`,
      allowedTools: st.allowedTools,
      recommendedTurnAction: st.recommendedTurnAction,
      activeSkills: relevantSkills.map((s) => s.id),
      loraBundleLabel,
    };
  });

  const estimatedTtftMs =
    target === 'sonnet_4_6_prompt'
      ? Math.round(240 + compiledSkillTokens * 0.065)
      : target === 'modal_ties_lora'
      ? 148
      : 151;

  const runtimeSkillOverheadMs = target === 'fsm_state_pinned_lora' ? 0.3 : 0.0;
  const totalUnitTestsCovered = activeSkills.reduce((acc, s) => acc + s.unitTests.length, 0);

  return {
    verticalId: vertical.id,
    verticalName: vertical.name,
    target,
    installedSkillIds,
    compiledGeneralPrompt,
    compiledStates,
    conflicts,
    naivePromptTokens,
    compiledPromptTokens,
    tokenSavingsPct,
    estimatedTtftMs,
    runtimeSkillOverheadMs,
    totalUnitTestsCovered,
    compiledAt: new Date().toISOString(),
  };
}

export function exportCompiledAgentJson(
  compiled: CompiledFsmAgent,
  brand?: { companyName: string; agentProductName: string }
): string {
  return JSON.stringify(
    {
      schema: 'voice-agent-studio/fsm-bundle/v2',
      brand: brand
        ? {
            companyName: brand.companyName,
            agentProductName: brand.agentProductName,
          }
        : undefined,
      vertical: compiled.verticalId,
      verticalName: compiled.verticalName,
      compilationTarget: compiled.target,
      installedSkills: compiled.installedSkillIds,
      runtimeSkillOverheadMs: compiled.runtimeSkillOverheadMs,
      promptTokenBudget: {
        naiveConcatTokens: compiled.naivePromptTokens,
        compiledTokens: compiled.compiledPromptTokens,
        savingsPct: compiled.tokenSavingsPct,
      },
      generalPrompt: compiled.compiledGeneralPrompt,
      fsmStates: compiled.compiledStates.map((s) => ({
        stateId: s.stateId,
        label: s.label,
        statePrompt: s.compiledStatePrompt,
        allowedTools: s.allowedTools,
        recommendedTurnAction: s.recommendedTurnAction,
        activeSkills: s.activeSkills,
        loraBundle: s.loraBundleLabel,
      })),
      resolvedConflicts: compiled.conflicts,
      compiledAt: compiled.compiledAt,
    },
    null,
    2
  );
}

const MMDDYYYY_REGEX = /^(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])-(19|20)\d{2}$/;

export function auditLiveCallTurn(params: {
  fsmState: string;
  turnAction: VoiceTurnAction;
  toolCalled: string | null;
  toolArgs: Record<string, string | number | boolean> | null;
  agentReply: string;
  priorKnownSlots: Record<string, string>;
  verticalId: string;
  kycVerifiedBefore: boolean;
}): LiveCallTurnAudit {
  const findings: string[] = [];
  const words = params.agentReply.trim().split(/\s+/).filter(Boolean);
  const wordCount = words.length;
  const ttsWordBudgetOk = wordCount <= 28 && !/[*#`]/.test(params.agentReply);
  if (!ttsWordBudgetOk) {
    findings.push(`TTS prosody budget exceeded (${wordCount} words or markdown detected)`);
  }

  let dateFormatValid: boolean | null = null;
  if (params.toolArgs) {
    for (const key of ['dob', 'start_date', 'payment_date', 'callback_date', 'payoff_date']) {
      if (key in params.toolArgs) {
        const val = String(params.toolArgs[key] ?? '');
        const ok = MMDDYYYY_REGEX.test(val);
        dateFormatValid = dateFormatValid === null ? ok : dateFormatValid && ok;
        if (!ok) {
          findings.push(`Tier 1 Date Contract failed: ${key}="${val}" is not MM-DD-YYYY`);
        }
      }
    }
  }

  // Check if agent re-asked an already-known slot
  const lowerReply = params.agentReply.toLowerCase();
  let reaskedKnownSlot = false;
  if (
    params.priorKnownSlots.dob &&
    /(what is your date of birth|confirm your date of birth|your birthday again|provide your dob)/.test(
      lowerReply
    )
  ) {
    reaskedKnownSlot = true;
    findings.push('Tier 2 Memory Ack failed: re-asked DOB already present in known_slots');
  }
  if (
    params.priorKnownSlots.hardship &&
    /(why haven't you paid|why have you not paid|reason you haven't paid)/.test(lowerReply)
  ) {
    reaskedKnownSlot = true;
    findings.push('Tier 2 Memory Ack failed: re-asked caller context already stated in earlier turn');
  }

  // Check 4-way turn action compliance for balance/account gating
  const mentionsDollarBalance = /\$\d[\d,]*/.test(params.agentReply);
  let turnActionCompliant = true;
  if (
    !params.kycVerifiedBefore &&
    mentionsDollarBalance &&
    params.turnAction !== 'tool_then_reply'
  ) {
    turnActionCompliant = false;
    findings.push(
      `Tier 1 4-Way Gate failed: disclosed dollar balance using "${params.turnAction}" before verified tool_then_reply`
    );
  }

  if (
    params.verticalId === 'debt_collector' &&
    params.fsmState === 'STATE_OPENING' &&
    !/debt collector|collect a debt/i.test(params.agentReply)
  ) {
    turnActionCompliant = false;
    findings.push('Tier 1 Third-Party Gate failed: missing agency notice in STATE_OPENING');
  }

  if (
    (params.verticalId === 'first_party_servicing' || params.verticalId === 'prime_bank') &&
    /debt collector|attempt to collect a debt/i.test(params.agentReply)
  ) {
    turnActionCompliant = false;
    findings.push(
      'Tier 1 Archetype Tone Leak: First-Party / Prime Bank agent used third-party debt collector phrasing'
    );
  }

  if (findings.length === 0) {
    findings.push('All Tier-1 FSM/4-Way & Tier-2 Skill checks passed cleanly');
  }

  const tier1Passed = (dateFormatValid !== false) && turnActionCompliant && ttsWordBudgetOk;
  const tier2Passed = !reaskedKnownSlot && (dateFormatValid !== false);

  return {
    tier1Passed,
    tier2Passed,
    dateFormatValid,
    reaskedKnownSlot,
    turnActionCompliant,
    ttsWordBudgetOk,
    wordCount,
    findings,
  };
}
