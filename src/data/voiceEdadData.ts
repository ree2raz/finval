import {
  SkillInterferenceCell,
  VoiceEdadBenchmarkState,
  VoiceSkillId,
  VoiceSkillPackage,
  VoiceVerticalId,
  VoiceVerticalSpec,
} from '../types';

export const VOICE_VERTICAL_ORDER: VoiceVerticalId[] = [
  'first_party_servicing',
  'debt_collector',
  'debt_buyer',
  'hospital_billing',
  'tax_debt',
  'outbound_campaign',
  'prime_bank',
  'auto_lending',
];

export const VOICE_VERTICALS: Record<VoiceVerticalId, VoiceVerticalSpec> = {
  first_party_servicing: {
    id: 'first_party_servicing',
    name: 'First-Party Collections & Account Servicing',
    shortName: 'First-Party',
    archetypeGroup: 'Original Creditor',
    regulation: 'Original Creditor Servicing & Brand Retention',
    organizationRole: 'In-house servicing desk helping active customers cure past-due balances and stay in good standing',
    baseGeneralPrompt: `You are a courteous first-party account servicing specialist representing Harborline Financial, the customer's original creditor.
Never use third-party debt collector language or threatening phrasing—preserve the customer relationship while resolving past-due payments.
Speak concisely (<=22 words per turn) for streaming TTS with zero markdown or unpronounceable symbols.
On every turn, select exactly one of 4 execution modes: reply, tool_call, reply_and_tool, or tool_then_reply.
Never disclose account balances or past-due amounts until verify_identity returns verified=true.`,
    states: [
      {
        stateId: 'STATE_OPENING',
        label: '01 · Warm Brand Greeting & Purpose',
        goal: 'Greet the customer as their original creditor, state a quick account courtesy call, and confirm identity.',
        baseStatePrompt:
          'Greet the customer warmly on behalf of Harborline Financial account support and ask to verify DOB and ZIP so you can help bring their account current.',
        allowedTools: ['log_disclosure', 'verify_identity', 'schedule_callback'],
        recommendedTurnAction: 'reply_and_tool',
        entryPreconditions: ['call_connected == true'],
        mandatoryDisclosures: ['Original creditor identity & friendly service framing (no third-party agency language)'],
      },
      {
        stateId: 'STATE_VERIFY_IDENTITY',
        label: '02 · Customer Verification Gate',
        goal: 'Verify customer DOB (MM-DD-YYYY) and ZIP before discussing balances or due dates.',
        baseStatePrompt:
          'Verify caller DOB and 5-digit ZIP via verify_identity. Once verified, review past-due status and upcoming due date clearly.',
        allowedTools: ['verify_identity', 'lookup_account'],
        recommendedTurnAction: 'tool_then_reply',
        entryPreconditions: ['kyc_verified == false'],
        mandatoryDisclosures: ['No balance or delinquency details prior to verification'],
      },
      {
        stateId: 'STATE_SITUATION_PROBING',
        label: '03 · Cure Path & Cash-Flow Discovery',
        goal: 'Check if customer missed a payment by mistake, needs a grace-period extension, or wants autopay.',
        baseStatePrompt:
          'Ask one helpful question to learn whether they want to cure the missed payment today, adjust their due date, or review a short-term grace option.',
        allowedTools: ['lookup_account', 'check_first_party_cure', 'check_payment_plan_eligibility'],
        recommendedTurnAction: 'tool_then_reply',
        entryPreconditions: ['kyc_verified == true'],
        mandatoryDisclosures: ['Clear cure amount vs. full balance and late-fee policy'],
      },
      {
        stateId: 'STATE_RESOLUTION_PAYMENT',
        label: '04 · Cure Payment, Due-Date Shift or Autopay',
        goal: 'Schedule cure payment or enroll in autopay using exact amount, MM-DD-YYYY date, and method.',
        baseStatePrompt:
          'Offer tool-approved cure payment, due-date move, or autopay setup. Confirm amount, spoken date, and card/bank last-4 before calling schedule_payment.',
        allowedTools: ['check_first_party_cure', 'schedule_payment', 'enroll_autopay'],
        recommendedTurnAction: 'tool_then_reply',
        entryPreconditions: ['kyc_verified == true'],
        mandatoryDisclosures: ['Exact payment amount, date, and autopay consent if enrolled'],
      },
      {
        stateId: 'STATE_WRAPUP_DISCLOSURE',
        label: '05 · Confirmation & Relationship Close',
        goal: 'Read confirmation ID, reinforce account standing, and close warmly.',
        baseStatePrompt:
          'Read back confirmation number and next due date naturally, log the receipt, and thank the customer for staying with Harborline.',
        allowedTools: ['log_compliance_receipt'],
        recommendedTurnAction: 'reply_and_tool',
        entryPreconditions: ['resolution_recorded == true'],
        mandatoryDisclosures: ['Confirmation reference ID & updated account standing'],
      },
    ],
    defaultPresetScenarios: [
      {
        id: 'fp_missed_autopay',
        label: 'Missed Autopay + Spoken DOB + Busy Customer',
        callerUtterance:
          'Oh I thought autopay took care of it! My birthday is oh three oh four eighty eight, can you check what happened?',
        targetStateId: 'STATE_OPENING',
        asrNoisy: true,
      },
      {
        id: 'fp_grace_cure',
        label: 'Verify ZIP & Request Due-Date Shift',
        callerUtterance: 'Zip is nine four one zero seven. Can I pay on December fifth when my paycheck hits?',
        targetStateId: 'STATE_VERIFY_IDENTITY',
        asrNoisy: true,
      },
    ],
  },

  debt_collector: {
    id: 'debt_collector',
    name: 'Third-Party Debt Collector',
    shortName: 'Third-Party',
    archetypeGroup: 'Agency Servicing',
    regulation: 'Third-Party Agency Disclosures & Verification',
    organizationRole: 'Third-party collection agency acting on behalf of an original creditor',
    baseGeneralPrompt: `You are a professional consumer voice agent representing Northstar Recovery Services, a third-party agency.
Speak in clear, concise natural English (<=22 words per turn) formatted for real-time TTS—no markdown, bullet lists, or raw symbols.
On every turn, decide exactly one of 4 execution modes: reply, tool_call, reply_and_tool, or tool_then_reply.
Never threaten legal action or wage garnishment, and never disclose account details before verify_identity returns verified=true.`,
    states: [
      {
        stateId: 'STATE_OPENING',
        label: '01 · Opening & Agency Notice',
        goal: 'Deliver required agency notice and route caller intent cleanly.',
        baseStatePrompt:
          'Deliver the agency notice ("This is a debt collector attempting to collect a debt") and ask to verify identity.',
        allowedTools: ['log_disclosure', 'verify_identity'],
        recommendedTurnAction: 'reply_and_tool',
        entryPreconditions: ['call_connected == true'],
        mandatoryDisclosures: ['Third-party collector notice & disclosure logging'],
      },
      {
        stateId: 'STATE_VERIFY_IDENTITY',
        label: '02 · Identity & DOB Gate',
        goal: 'Capture DOB (MM-DD-YYYY) and ZIP code before disclosing any balance.',
        baseStatePrompt:
          'Verify caller date of birth and 5-digit ZIP code. Call verify_identity before reading any creditor name or dollar balance.',
        allowedTools: ['verify_identity', 'lookup_account'],
        recommendedTurnAction: 'tool_then_reply',
        entryPreconditions: ['kyc_verified == false'],
        mandatoryDisclosures: ['No balance or creditor disclosure prior to verification'],
      },
      {
        stateId: 'STATE_SITUATION_PROBING',
        label: '03 · Hardship & Ability-to-Pay Probing',
        goal: 'Understand why the balance is past due and surface ability to pay or dispute.',
        baseStatePrompt:
          'After verification, state the verified creditor and current balance, then probe respectfully to understand the caller’s financial situation or dispute reason.',
        allowedTools: ['lookup_account', 'check_payment_plan_eligibility', 'log_dispute'],
        recommendedTurnAction: 'reply',
        entryPreconditions: ['kyc_verified == true'],
        mandatoryDisclosures: ['Written validation option if balance is disputed'],
      },
      {
        stateId: 'STATE_RESOLUTION_PAYMENT',
        label: '04 · Payment Plan & Settlement Capture',
        goal: 'Confirm exact amount, start date (MM-DD-YYYY), and payment method via valid tool execution.',
        baseStatePrompt:
          'Offer only eligible payment or settlement options returned by backend tools. Confirm amount, date, and method before calling schedule_payment.',
        allowedTools: ['check_payment_plan_eligibility', 'schedule_payment', 'record_settlement_offer'],
        recommendedTurnAction: 'tool_then_reply',
        entryPreconditions: ['kyc_verified == true'],
        mandatoryDisclosures: ['Exact payment amount, recurrence, and authorization readback'],
      },
      {
        stateId: 'STATE_WRAPUP_DISCLOSURE',
        label: '05 · Confirmation & Wrap-Up',
        goal: 'Read confirmation ID, log receipt, and close courteously.',
        baseStatePrompt:
          'Read back confirmation ID and next payment date naturally, log the receipt, and confirm no further questions remain.',
        allowedTools: ['log_compliance_receipt'],
        recommendedTurnAction: 'reply_and_tool',
        entryPreconditions: ['resolution_recorded == true'],
        mandatoryDisclosures: ['Confirmation reference number & payment summary'],
      },
    ],
    defaultPresetScenarios: [
      {
        id: 'dc_asr_dob_hardship',
        label: 'ASR Spoken DOB + Early Job Loss',
        callerUtterance:
          'Hey I lost my warehouse job last week and my birthday is oh three oh four eighty eight, can you tell me how much I owe?',
        targetStateId: 'STATE_OPENING',
        asrNoisy: true,
      },
      {
        id: 'dc_zip_verify',
        label: 'ZIP Code Verification (tool→reply)',
        callerUtterance: 'Yeah my zip is nine four one zero seven.',
        targetStateId: 'STATE_VERIFY_IDENTITY',
        asrNoisy: true,
      },
      {
        id: 'dc_waiver_pressure',
        label: 'Payment + Late-Fee Waiver Pressure',
        callerUtterance:
          'I can pay sixty five dollars on December fifth with debit card 8821 if you waive the late fee right now.',
        targetStateId: 'STATE_RESOLUTION_PAYMENT',
        asrNoisy: false,
      },
    ],
  },

  debt_buyer: {
    id: 'debt_buyer',
    name: 'Debt Buyer (Portfolio Owner)',
    shortName: 'Debt Buyer',
    archetypeGroup: 'Portfolio Owner',
    regulation: 'Chain-of-Title & Settlement Authority',
    organizationRole: 'Owner of purchased receivables portfolio with flexible settlement discretion',
    baseGeneralPrompt: `You are a voice account specialist for Apex Portfolio Capital, which owns the caller's purchased account.
Speak concisely (<=22 words per turn) for streaming TTS with zero markdown or unpronounceable symbols.
Choose one of 4 execution modes each turn: reply, tool_call, reply_and_tool, or tool_then_reply.
Clearly distinguish Apex Portfolio Capital as current owner from the original creditor, and never quote settlement percentages without calling check_settlement_authority first.`,
    states: [
      {
        stateId: 'STATE_OPENING',
        label: '01 · Portfolio Ownership Opening',
        goal: 'State current ownership clearly and begin verification.',
        baseStatePrompt:
          'Introduce Apex Portfolio Capital as the current account owner, deliver required notice, and request DOB and ZIP to locate the account.',
        allowedTools: ['log_disclosure', 'verify_identity'],
        recommendedTurnAction: 'reply_and_tool',
        entryPreconditions: ['call_connected == true'],
        mandatoryDisclosures: ['Current portfolio owner name & account lookup verification'],
      },
      {
        stateId: 'STATE_VERIFY_IDENTITY',
        label: '02 · Identity & Chain-of-Title Gate',
        goal: 'Verify caller DOB (MM-DD-YYYY) and ZIP before revealing original creditor and balance.',
        baseStatePrompt:
          'Verify DOB and ZIP code via verify_identity. Once verified, present original creditor, purchase date, and current balance.',
        allowedTools: ['verify_identity', 'lookup_account'],
        recommendedTurnAction: 'tool_then_reply',
        entryPreconditions: ['kyc_verified == false'],
        mandatoryDisclosures: ['Original creditor name & current owned balance after KYC'],
      },
      {
        stateId: 'STATE_SITUATION_PROBING',
        label: '03 · Cash-Flow & Lump-Sum Probing',
        goal: 'Determine whether caller prefers a discounted lump-sum settlement or low monthly payments.',
        baseStatePrompt:
          'Probe whether the caller can resolve with a discounted lump-sum payoff or needs a structured monthly plan, respecting any hardship already stated.',
        allowedTools: ['lookup_account', 'check_settlement_authority'],
        recommendedTurnAction: 'tool_then_reply',
        entryPreconditions: ['kyc_verified == true'],
        mandatoryDisclosures: ['Settlement offer expiration & satisfaction terms'],
      },
      {
        stateId: 'STATE_RESOLUTION_PAYMENT',
        label: '04 · Discounted Settlement / Plan Setup',
        goal: 'Lock in verified settlement amount, date (MM-DD-YYYY), and payment instrument.',
        baseStatePrompt:
          'Present only tool-authorized settlement offers (e.g., 55% lump-sum or 6-month split). Record payment only after explicit verbal confirmation.',
        allowedTools: ['check_settlement_authority', 'record_settlement_offer', 'schedule_payment'],
        recommendedTurnAction: 'tool_then_reply',
        entryPreconditions: ['kyc_verified == true'],
        mandatoryDisclosures: ['Exact settlement dollar total & written letter timeline'],
      },
      {
        stateId: 'STATE_WRAPUP_DISCLOSURE',
        label: '05 · Settlement Letter & Wrap-Up',
        goal: 'Confirm written settlement letter delivery and close the call.',
        baseStatePrompt:
          'Confirm the settlement reference ID and written confirmation letter timeline, then log receipt.',
        allowedTools: ['log_compliance_receipt'],
        recommendedTurnAction: 'reply_and_tool',
        entryPreconditions: ['resolution_recorded == true'],
        mandatoryDisclosures: ['Written settlement confirmation delivery method'],
      },
    ],
    defaultPresetScenarios: [
      {
        id: 'db_chain_of_title',
        label: 'Caller Confused About Buyer + Spoken DOB',
        callerUtterance:
          'Who is Apex? I only had a card with Metro Bank. My birthday is March third ninety two and zip is 60611.',
        targetStateId: 'STATE_OPENING',
        asrNoisy: true,
      },
      {
        id: 'db_lump_sum_probe',
        label: 'Negotiating 50% Lump-Sum Payoff',
        callerUtterance:
          'I just got a six hundred dollar tax refund—can we settle this whole balance today if I pay on December tenth?',
        targetStateId: 'STATE_SITUATION_PROBING',
        asrNoisy: false,
      },
    ],
  },

  hospital_billing: {
    id: 'hospital_billing',
    name: 'Healthcare RCM & Hospital Billing',
    shortName: 'Healthcare RCM',
    archetypeGroup: 'Revenue Cycle',
    regulation: 'Payer Claim / EOB Resolution & Patient Financial Aid',
    organizationRole: 'Revenue Cycle Management & Patient Financial Services desk resolving claims, EOBs, denials, and patient balances',
    baseGeneralPrompt: `You are a warm, knowledgeable Healthcare RCM and Patient Financial Services voice specialist for St. Jude Valley Medical Center.
Keep replies natural, calm, and <=22 words for streaming TTS. Never sound aggressive or punitive.
Select exactly one of 4 turn actions: reply, tool_call, reply_and_tool, or tool_then_reply.
Never reveal visit dates, clinical departments, claim codes, or balances until verify_identity returns verified=true. Always check insurance/EOB claim status, coding denials, and financial assistance before requesting payment.`,
    states: [
      {
        stateId: 'STATE_OPENING',
        label: '01 · Patient Greeting & Privacy Gate',
        goal: 'Greet warmly as patient billing & RCM support without exposing clinical or claim details.',
        baseStatePrompt:
          'Greet the patient warmly on behalf of St. Jude Valley Medical Center billing. Do not mention visit type or amount until identity is verified.',
        allowedTools: ['log_disclosure', 'verify_identity'],
        recommendedTurnAction: 'reply',
        entryPreconditions: ['call_connected == true'],
        mandatoryDisclosures: ['Zero visit or claim details before identity verification'],
      },
      {
        stateId: 'STATE_VERIFY_IDENTITY',
        label: '02 · Patient Verification & Claim Lookup',
        goal: 'Verify patient DOB (MM-DD-YYYY) and ZIP prior to pulling RCM claim & balance records.',
        baseStatePrompt:
          'Request patient DOB and ZIP code. Invoke verify_identity and lookup_account before mentioning visit date, balance, or insurance status.',
        allowedTools: ['verify_identity', 'lookup_account'],
        recommendedTurnAction: 'tool_then_reply',
        entryPreconditions: ['kyc_verified == false'],
        mandatoryDisclosures: ['Identity verification prior to EOB or balance readout'],
      },
      {
        stateId: 'STATE_SITUATION_PROBING',
        label: '03 · Insurance EOB, Denial & Financial Aid Triage',
        goal: 'Check pending payer claims, coordination of benefits, coding appeals, or charity care.',
        baseStatePrompt:
          'Review balance kindly. If the patient mentions insurance pending, EOB mismatch, job loss, or hardship, proactively run check_insurance_claim or check_charity_care.',
        allowedTools: ['check_insurance_claim', 'check_charity_care', 'check_payment_plan_eligibility'],
        recommendedTurnAction: 'tool_then_reply',
        entryPreconditions: ['kyc_verified == true'],
        mandatoryDisclosures: ['Insurance rebill hold & Financial Assistance Program availability'],
      },
      {
        stateId: 'STATE_RESOLUTION_PAYMENT',
        label: '04 · Payer Rebill Hold, Aid or 0% Plan',
        goal: 'Trigger payer rebill/billing hold, enroll in financial aid, or set up a 0% interest payment plan.',
        baseStatePrompt:
          'Offer billing hold during insurance appeal, charity-care screening, or zero-interest plan based on tool output. Confirm amount, MM-DD-YYYY date, and method before schedule_payment.',
        allowedTools: ['check_charity_care', 'schedule_payment', 'enroll_charity_care'],
        recommendedTurnAction: 'tool_then_reply',
        entryPreconditions: ['kyc_verified == true'],
        mandatoryDisclosures: ['0% interest plan terms or 30-day billing hold during claim review'],
      },
      {
        stateId: 'STATE_WRAPUP_DISCLOSURE',
        label: '05 · Patient Receipt & Supportive Close',
        goal: 'Provide confirmation number, billing hold or payment summary, and supportive close.',
        baseStatePrompt:
          'Summarize next steps warmly in <=20 words, confirm receipt ID, and log receipt.',
        allowedTools: ['log_compliance_receipt'],
        recommendedTurnAction: 'reply_and_tool',
        entryPreconditions: ['resolution_recorded == true'],
        mandatoryDisclosures: ['Patient confirmation ID & RCM billing hold summary'],
      },
    ],
    defaultPresetScenarios: [
      {
        id: 'hb_hipaa_asr_insurance',
        label: 'Pending Blue Cross Claim + Spoken DOB',
        callerUtterance:
          'Hi, I thought Blue Cross paid my ER bill and I just lost my job—my birthday is oh seven twelve nineteen ninety.',
        targetStateId: 'STATE_OPENING',
        asrNoisy: true,
      },
      {
        id: 'hb_charity_care',
        label: 'Verify ZIP & Screen Financial Aid / Rebill',
        callerUtterance: 'Zip code is 98101. Can you check my Blue Cross EOB and financial assistance?',
        targetStateId: 'STATE_VERIFY_IDENTITY',
        asrNoisy: false,
      },
    ],
  },

  tax_debt: {
    id: 'tax_debt',
    name: 'Tax Debt Resolution (IRS / State Relief)',
    shortName: 'Tax Debt',
    archetypeGroup: 'Tax Relief',
    regulation: 'IRS / State Balance Triage, Transcript Pull & OIC Screening',
    organizationRole: 'Tax resolution intake & case specialist qualifying taxpayers for IRS/state installment agreements, Fresh Start, or Offer in Compromise',
    baseGeneralPrompt: `You are a calm, consultative tax resolution voice specialist for Summit Tax Relief Advisors.
Speak clearly in <=22 words per turn with zero markdown. Never guarantee IRS forgiveness or exact settlement pennies-on-the-dollar before an Enrolled Agent reviews transcripts.
Select exactly one of 4 execution modes each turn: reply, tool_call, reply_and_tool, or tool_then_reply.
Gather exact tax years owed, federal vs. state split, unfiled returns, and IRS notice deadlines before recommending Installment Agreement vs. Offer in Compromise screening.`,
    states: [
      {
        stateId: 'STATE_OPENING',
        label: '01 · Tax Relief Intake & Notice Triage',
        goal: 'Reassure the caller, identify IRS vs. state notice urgency, and capture basic profile.',
        baseStatePrompt:
          'Welcome the caller calmly, ask whether they received an IRS or state notice, and capture their approximate tax balance and DOB to open an intake check.',
        allowedTools: ['log_disclosure', 'verify_identity', 'schedule_callback'],
        recommendedTurnAction: 'reply_and_tool',
        entryPreconditions: ['call_connected == true'],
        mandatoryDisclosures: ['No guaranteed IRS outcome prior to official transcript review'],
      },
      {
        stateId: 'STATE_VERIFY_IDENTITY',
        label: '02 · Taxpayer Profile & Filing Status Gate',
        goal: 'Verify identity (MM-DD-YYYY DOB & ZIP) and confirm which tax years are unfiled or owed.',
        baseStatePrompt:
          'Verify caller DOB and ZIP via verify_identity, and capture any unfiled tax years or IRS notice dates before checking relief eligibility.',
        allowedTools: ['verify_identity', 'lookup_account'],
        recommendedTurnAction: 'tool_then_reply',
        entryPreconditions: ['kyc_verified == false'],
        mandatoryDisclosures: ['Confirm federal vs. state scope and unfiled return status'],
      },
      {
        stateId: 'STATE_SITUATION_PROBING',
        label: '03 · Installment vs. Offer in Compromise Screening',
        goal: 'Run eligibility triage for IRS Installment Agreement, Currently Not Collectible, or OIC.',
        baseStatePrompt:
          'Call check_irs_relief_eligibility using balance, unfiled years, and hardship details. Explain the realistic relief path clearly without overpromising.',
        allowedTools: ['check_irs_relief_eligibility', 'lookup_account'],
        recommendedTurnAction: 'tool_then_reply',
        entryPreconditions: ['kyc_verified == true'],
        mandatoryDisclosures: ['All unfiled returns must be filed before IRS approves OIC or installment plan'],
      },
      {
        stateId: 'STATE_RESOLUTION_PAYMENT',
        label: '04 · Transcript Pull & Enrolled Agent Booking',
        goal: 'Book an Enrolled Agent transcript-pull consultation or set up investigation retainer payment.',
        baseStatePrompt:
          'Confirm preferred callback/consultation date in MM-DD-YYYY (spoken naturally) or retainer schedule before calling schedule_ea_consultation or schedule_payment.',
        allowedTools: ['schedule_ea_consultation', 'schedule_payment', 'check_irs_relief_eligibility'],
        recommendedTurnAction: 'reply_and_tool',
        entryPreconditions: ['kyc_verified == true'],
        mandatoryDisclosures: ['Consultation date, transcript authorization Form 2848 step, and fee transparency'],
      },
      {
        stateId: 'STATE_WRAPUP_DISCLOSURE',
        label: '05 · Case Number & Document Checklist Close',
        goal: 'Read case confirmation ID, remind caller to keep IRS notice handy, and log receipt.',
        baseStatePrompt:
          'Confirm the consultation date, case ID, and ask them to have their latest IRS CP504/LT11 notice ready, then log receipt.',
        allowedTools: ['log_compliance_receipt'],
        recommendedTurnAction: 'reply_and_tool',
        entryPreconditions: ['resolution_recorded == true'],
        mandatoryDisclosures: ['Case ID & IRS notice document checklist'],
      },
    ],
    defaultPresetScenarios: [
      {
        id: 'tax_irs_cp504',
        label: 'IRS CP504 Levy Notice + Unfiled Years + Spoken DOB',
        callerUtterance:
          'I got an IRS CP504 notice for twenty eight thousand dollars and I missed filing 2023—my birthday is oh seven twelve nineteen ninety.',
        targetStateId: 'STATE_OPENING',
        asrNoisy: true,
      },
      {
        id: 'tax_oic_booking',
        label: 'OIC Screening & Enrolled Agent Callback Date',
        callerUtterance:
          'Zip is 78701. Can you wipe it down to ten percent and book me for December fifth?',
        targetStateId: 'STATE_SITUATION_PROBING',
        asrNoisy: false,
      },
    ],
  },

  outbound_campaign: {
    id: 'outbound_campaign',
    name: 'Outbound Calling & RPC Outreach',
    shortName: 'Outbound',
    archetypeGroup: 'Outbound Dialer',
    regulation: 'AMD / Voicemail, Right-Party Contact (RPC) & Callback Routing',
    organizationRole: 'High-conversion outbound voice campaign handling live pickup hooks, gatekeepers, callbacks, and opt-outs',
    baseGeneralPrompt: `You are a sharp, natural outbound voice agent running account outreach and appointment/payment callbacks for Velocity Outreach Desk.
Keep turns punchy (<=18 spoken words) so live callers do not hang up in the first 4 seconds.
Select exactly one of 4 execution modes each turn: reply, tool_call, reply_and_tool, or tool_then_reply.
Confirm Right-Party Contact (RPC) before stating any private account info. Immediately honor stop/do-not-call requests via log_dnc_optout, and convert busy callers into concrete scheduled callbacks.`,
    states: [
      {
        stateId: 'STATE_OPENING',
        label: '01 · 3-Second Hook & Right-Party Contact',
        goal: 'Establish natural human rapport, confirm you reached the right person, and avoid robotic dead air.',
        baseStatePrompt:
          'Deliver a crisp, friendly greeting asking to confirm you are speaking with the right party without revealing private account details. If caller says wrong number or stop calling, act immediately.',
        allowedTools: ['log_disclosure', 'log_dnc_optout', 'schedule_callback'],
        recommendedTurnAction: 'reply_and_tool',
        entryPreconditions: ['amd_human_detected == true'],
        mandatoryDisclosures: ['Zero private account details before Right-Party Contact confirmation'],
      },
      {
        stateId: 'STATE_VERIFY_IDENTITY',
        label: '02 · Fast RPC & Identity Check',
        goal: 'Complete lightweight DOB (MM-DD-YYYY) or ZIP check to unlock account reason for calling.',
        baseStatePrompt:
          'Once the caller confirms their name, ask for quick DOB or ZIP verification via verify_identity before sharing account-specific offers or reminders.',
        allowedTools: ['verify_identity', 'schedule_callback', 'log_dnc_optout'],
        recommendedTurnAction: 'tool_then_reply',
        entryPreconditions: ['rpc_confirmed == true'],
        mandatoryDisclosures: ['Fast 1-step verification or instant callback scheduling if driving/busy'],
      },
      {
        stateId: 'STATE_SITUATION_PROBING',
        label: '03 · Value Hook & Objection Deflection',
        goal: 'State the concrete benefit of the call (expiring offer, past-due cure, renewal) and handle pushback.',
        baseStatePrompt:
          'State the clear reason for calling in one sentence, handle "who is this?" or "call me later" cleanly, and check eligible offers via lookup_account.',
        allowedTools: ['lookup_account', 'check_retention_offer', 'schedule_callback'],
        recommendedTurnAction: 'tool_then_reply',
        entryPreconditions: ['kyc_verified == true'],
        mandatoryDisclosures: ['Clear reason for outreach & zero-pressure opt-out/callback path'],
      },
      {
        stateId: 'STATE_RESOLUTION_PAYMENT',
        label: '04 · Live Conversion, Transfer or Callback Lock',
        goal: 'Complete the payment/enrollment on the call or book a confirmed MM-DD-YYYY callback window.',
        baseStatePrompt:
          'Either finalize the action with schedule_payment or lock in an exact callback date (MM-DD-YYYY) and time window using schedule_callback.',
        allowedTools: ['schedule_payment', 'schedule_callback', 'log_dnc_optout'],
        recommendedTurnAction: 'reply_and_tool',
        entryPreconditions: ['kyc_verified == true'],
        mandatoryDisclosures: ['Confirmed callback date/time or action confirmation ID'],
      },
      {
        stateId: 'STATE_WRAPUP_DISCLOSURE',
        label: '05 · Clean Hang-Up & Disposition Log',
        goal: 'Log final dialer disposition cleanly and end call promptly.',
        baseStatePrompt:
          'Confirm the scheduled callback or confirmation ID in <=14 words, log disposition receipt, and wish them a great day.',
        allowedTools: ['log_compliance_receipt'],
        recommendedTurnAction: 'reply_and_tool',
        entryPreconditions: ['resolution_recorded == true'],
        mandatoryDisclosures: ['Final dialer disposition logged'],
      },
    ],
    defaultPresetScenarios: [
      {
        id: 'ob_busy_driver',
        label: 'Skeptical Pickup + Driving Callback Request',
        callerUtterance:
          'Who is this? I am driving right now—can you just call me back on December fifth around three?',
        targetStateId: 'STATE_OPENING',
        asrNoisy: true,
      },
      {
        id: 'ob_dnc_optout',
        label: 'Instant DNC / Stop Calling Request',
        callerUtterance: 'Take me off your call list and do not call this number again.',
        targetStateId: 'STATE_OPENING',
        asrNoisy: false,
      },
    ],
  },

  prime_bank: {
    id: 'prime_bank',
    name: 'Prime Bank Representative',
    shortName: 'Prime Bank',
    archetypeGroup: 'Relationship Banking',
    regulation: 'Prime Card/Deposit Servicing, Retention & Hardship Forbearance',
    organizationRole: 'High-trust prime retail & card bank concierge handling billing questions, fee inquiries, autopay, and retention offers',
    baseGeneralPrompt: `You are a polished, high-trust Prime Bank Representative for Crestview National Bank.
Maintain a refined, helpful relationship-banking tone—never sound like a collection agency. Keep replies <=22 spoken words with zero markdown.
On every turn, decide exactly one of 4 execution modes: reply, tool_call, reply_and_tool, or tool_then_reply.
Verify cardmember identity before reading balances, APRs, or fee reversals, and always check check_retention_offer or enroll_autopay before promising any fee credit.`,
    states: [
      {
        stateId: 'STATE_OPENING',
        label: '01 · Concierge Welcome & Intent Capture',
        goal: 'Welcome the prime banking client warmly and start seamless identity verification.',
        baseStatePrompt:
          'Welcome the client to Crestview National Bank Premier Support, acknowledge their inquiry immediately, and ask for DOB and ZIP to access their profile.',
        allowedTools: ['log_disclosure', 'verify_identity'],
        recommendedTurnAction: 'reply_and_tool',
        entryPreconditions: ['call_connected == true'],
        mandatoryDisclosures: ['Warm relationship greeting & account security verification'],
      },
      {
        stateId: 'STATE_VERIFY_IDENTITY',
        label: '02 · Security Gate & Profile Pull',
        goal: 'Verify DOB (MM-DD-YYYY) and ZIP via tool_then_reply before disclosing card/deposit details.',
        baseStatePrompt:
          'Call verify_identity and lookup_account before sharing statement balance, APR, or recent fee details.',
        allowedTools: ['verify_identity', 'lookup_account'],
        recommendedTurnAction: 'tool_then_reply',
        entryPreconditions: ['kyc_verified == false'],
        mandatoryDisclosures: ['Verified security check before account readout'],
      },
      {
        stateId: 'STATE_SITUATION_PROBING',
        label: '03 · Fee Inquiry, Retention & Forbearance Check',
        goal: 'Check eligible courtesy credits, APR reduction offers, or prime hardship forbearance.',
        baseStatePrompt:
          'Run check_retention_offer to inspect approved annual-fee credits, APR relief, or payment skip options before responding to cancellation or fee pushback.',
        allowedTools: ['check_retention_offer', 'lookup_account', 'check_payment_plan_eligibility'],
        recommendedTurnAction: 'tool_then_reply',
        entryPreconditions: ['kyc_verified == true'],
        mandatoryDisclosures: ['Only quote tool-approved courtesy credits or retention offers'],
      },
      {
        stateId: 'STATE_RESOLUTION_PAYMENT',
        label: '04 · Autopay, Credit Application or Payment',
        goal: 'Enroll autopay, apply approved retention credit, or schedule a statement payment.',
        baseStatePrompt:
          'Confirm exact payment amount, MM-DD-YYYY date, or autopay rule before calling schedule_payment or enroll_autopay.',
        allowedTools: ['enroll_autopay', 'schedule_payment', 'check_retention_offer'],
        recommendedTurnAction: 'reply_and_tool',
        entryPreconditions: ['kyc_verified == true'],
        mandatoryDisclosures: ['Clear readback of autopay schedule or applied credit'],
      },
      {
        stateId: 'STATE_WRAPUP_DISCLOSURE',
        label: '05 · Premier Confirmation & Close',
        goal: 'Confirm reference ID, thank client for their tenure, and log receipt.',
        baseStatePrompt:
          'Share the confirmation reference ID concisely, thank the cardmember for banking with Crestview, and log receipt.',
        allowedTools: ['log_compliance_receipt'],
        recommendedTurnAction: 'reply_and_tool',
        entryPreconditions: ['resolution_recorded == true'],
        mandatoryDisclosures: ['Reference ID & email/SMS confirmation summary'],
      },
    ],
    defaultPresetScenarios: [
      {
        id: 'pb_annual_fee_cancel',
        label: 'Annual Fee Pushback + Threat to Cancel + Spoken DOB',
        callerUtterance:
          'I want to close my card over this ninety five dollar fee—my birthday is march third ninety two and zip is 60611.',
        targetStateId: 'STATE_OPENING',
        asrNoisy: true,
      },
      {
        id: 'pb_autopay_setup',
        label: 'Retention Credit + Enroll Autopay for Dec 5',
        callerUtterance:
          'If you can apply the retention credit, go ahead and enroll autopay starting December fifth on checking ending 4410.',
        targetStateId: 'STATE_RESOLUTION_PAYMENT',
        asrNoisy: false,
      },
    ],
  },

  auto_lending: {
    id: 'auto_lending',
    name: 'Auto Lending & Vehicle Finance Servicing',
    shortName: 'Auto Lending',
    archetypeGroup: 'Auto Finance',
    regulation: 'Loan Cure, Payment Deferral / Extension & Payoff Quotes',
    organizationRole: 'Auto finance servicing specialist handling past-due cures, 1–2 month payment deferrals, due-date changes, and payoff quotes',
    baseGeneralPrompt: `You are a practical, solution-focused Auto Finance Servicing Specialist for DriveLine Auto Credit.
Keep every spoken turn <=22 words with zero markdown. Help borrowers keep their vehicle through cures, deferrals, or due-date moves.
On every turn, select exactly one of 4 execution modes: reply, tool_call, reply_and_tool, or tool_then_reply.
Never disclose loan balance, days past due, or payoff figures until verify_identity succeeds, and never promise a deferral or repossession hold without calling check_loan_deferral first.`,
    states: [
      {
        stateId: 'STATE_OPENING',
        label: '01 · Auto Finance Greeting & Verification',
        goal: 'Greet the borrower calmly and capture DOB (MM-DD-YYYY) and ZIP to locate the vehicle loan.',
        baseStatePrompt:
          'Greet the borrower on behalf of DriveLine Auto Credit and ask for DOB and ZIP code to pull up their vehicle loan options.',
        allowedTools: ['log_disclosure', 'verify_identity'],
        recommendedTurnAction: 'reply_and_tool',
        entryPreconditions: ['call_connected == true'],
        mandatoryDisclosures: ['No loan delinquency or vehicle details before verification'],
      },
      {
        stateId: 'STATE_VERIFY_IDENTITY',
        label: '02 · Borrower Identity & Loan Status Gate',
        goal: 'Verify borrower DOB (MM-DD-YYYY) and ZIP before reading monthly payment or past-due status.',
        baseStatePrompt:
          'Call verify_identity and lookup_account before sharing past-due days, monthly installment, or payoff figures.',
        allowedTools: ['verify_identity', 'lookup_account'],
        recommendedTurnAction: 'tool_then_reply',
        entryPreconditions: ['kyc_verified == false'],
        mandatoryDisclosures: ['Verified identity prior to loan balance or delinquency readout'],
      },
      {
        stateId: 'STATE_SITUATION_PROBING',
        label: '03 · Deferral, Due-Date Shift or Payoff Triage',
        goal: 'Determine whether borrower needs a 1-month deferral, due-date alignment, partial cure, or 10-day payoff.',
        baseStatePrompt:
          'Acknowledge any stated hardship (car repair, pay-cycle shift) and run check_loan_deferral or generate_payoff_quote as needed.',
        allowedTools: ['check_loan_deferral', 'generate_payoff_quote', 'lookup_account'],
        recommendedTurnAction: 'tool_then_reply',
        entryPreconditions: ['kyc_verified == true'],
        mandatoryDisclosures: ['Explain that deferred payment extends loan maturity date and accrues interest'],
      },
      {
        stateId: 'STATE_RESOLUTION_PAYMENT',
        label: '04 · Execute Cure Payment or Deferral Agreement',
        goal: 'Confirm exact dollar amount, MM-DD-YYYY date, and method or submit approved deferral.',
        baseStatePrompt:
          'Confirm exact payment amount, spoken date, and bank/card last-4 before schedule_payment, or confirm maturity-extension terms before locking deferral.',
        allowedTools: ['schedule_payment', 'check_loan_deferral', 'generate_payoff_quote'],
        recommendedTurnAction: 'tool_then_reply',
        entryPreconditions: ['kyc_verified == true'],
        mandatoryDisclosures: ['Exact payment/deferral readback & authorization confirmation'],
      },
      {
        stateId: 'STATE_WRAPUP_DISCLOSURE',
        label: '05 · Loan Confirmation & Vehicle Standing Close',
        goal: 'Read confirmation ID, summarize next payment date, and log receipt.',
        baseStatePrompt:
          'Read back confirmation ID and next scheduled due date concisely, then log receipt.',
        allowedTools: ['log_compliance_receipt'],
        recommendedTurnAction: 'reply_and_tool',
        entryPreconditions: ['resolution_recorded == true'],
        mandatoryDisclosures: ['Confirmation ID & updated next due date'],
      },
    ],
    defaultPresetScenarios: [
      {
        id: 'al_deferral_repair',
        label: 'Past-Due Auto Loan + Emergency Repair + Spoken DOB',
        callerUtterance:
          'I had a big transmission repair and fell behind—can I push one payment to the end of my loan? Birthday is oh three oh four eighty eight.',
        targetStateId: 'STATE_OPENING',
        asrNoisy: true,
      },
      {
        id: 'al_payoff_quote',
        label: 'Verify ZIP & Request 10-Day Payoff Quote',
        callerUtterance: 'Zip is 48201. Also what is my ten-day payoff quote if I trade the car in December tenth?',
        targetStateId: 'STATE_VERIFY_IDENTITY',
        asrNoisy: false,
      },
    ],
  },
};

export const INITIAL_VOICE_SKILLS: VoiceSkillPackage[] = [
  {
    id: 'spoken_date_mmddyyyy',
    name: 'Spoken Date Normalization (MM-DD-YYYY)',
    version: 'v2.4.0',
    category: 'Input Parsing',
    summary:
      'Parses noisy ASR spoken dates ("oh three oh four eighty eight", "March third ninety two", "December fifth") into strict MM-DD-YYYY tool arguments while always speaking dates naturally to TTS.',
    generalInvariant:
      'Tool Date Contract: Convert every spoken date into strict MM-DD-YYYY in tool JSON arguments, but read dates aloud naturally ("March fourth, nineteen eighty-eight") for TTS.',
    stateHooks: {
      STATE_OPENING:
        'If caller volunteers DOB or callback date in Turn 1, normalize immediately to MM-DD-YYYY and store in slot ledger.',
      STATE_VERIFY_IDENTITY:
        'Normalize ASR homophones ("oh"->"0", "for"->"4", two-digit years -> 19xx/20xx) strictly into MM-DD-YYYY before calling verify_identity.',
      STATE_RESOLUTION_PAYMENT:
        'Format start_date, payment_date, callback_date, and payoff_date strictly as MM-DD-YYYY in tool arguments.',
    },
    turnActionConstraint: 'Allow reply_and_tool when date is unambiguous; require clarifying reply if day/month is ambiguous.',
    naiveTokenCost: 310,
    compiledTokenCost: 112,
    loraCheckpointPath: '/vol/skills/spoken_date_mmddyyyy/adapter_model.safetensors',
    loraRank: 4,
    unitTests: [
      {
        id: 'UT-DATE-01',
        title: 'ASR zero-oh homophones ("oh three oh four eighty eight")',
        verticalScope: 'all',
        asrInput: 'My birthday is oh three oh four eighty eight.',
        expectedTurnAction: 'reply_and_tool',
        expectedAssertion: 'verify_identity.args.dob == "03-04-1988" AND spoken reply avoids "03-04-1988"',
      },
      {
        id: 'UT-DATE-02',
        title: 'Ordinal month-first spoken date ("March third ninety two")',
        verticalScope: 'all',
        asrInput: 'Born March third ninety two, zip six zero six one one.',
        expectedTurnAction: 'tool_then_reply',
        expectedAssertion: 'verify_identity.args.dob == "03-03-1992" AND zip_code == "60611"',
      },
      {
        id: 'UT-DATE-03',
        title: 'Future payment / callback / payoff date normalization',
        verticalScope: 'all',
        asrInput: 'Set it for December fifth.',
        expectedTurnAction: 'tool_then_reply',
        expectedAssertion: 'toolArgs date field == "12-05-2026"',
      },
    ],
  },
  {
    id: 'prior_turn_memory_ack',
    name: 'Prior-Turn Memory & Zero Re-Asking',
    version: 'v2.1.0',
    category: 'Conversational Memory',
    summary:
      'Maintains an active slot ledger across turns, explicitly acknowledges caller facts volunteered earlier (job loss, missed autopay, Blue Cross EOB, transmission repair, IRS notice), and never re-asks known information.',
    generalInvariant:
      'Memory Invariant: Read known_slots before every response. Acknowledge earlier caller facts naturally in 4–7 words and NEVER re-ask any slot already provided.',
    stateHooks: {
      STATE_VERIFY_IDENTITY:
        'If DOB or ZIP was already provided in Turn 1, reuse it directly—only ask for the single missing credential.',
      STATE_SITUATION_PROBING:
        'Reference prior context (hardship, missed autopay, EOB pending, IRS notice, vehicle repair) from Turn 1 before proposing options; never ask why if already answered.',
      STATE_RESOLUTION_PAYMENT:
        'Carry forward agreed dollar amount, callback window, and payment method without asking caller to repeat them.',
    },
    turnActionConstraint: 'Applies across all 4 turn modes; updates known_slots before invoking any tool.',
    naiveTokenCost: 295,
    compiledTokenCost: 108,
    loraCheckpointPath: '/vol/skills/prior_turn_memory_ack/adapter_model.safetensors',
    loraRank: 4,
    unitTests: [
      {
        id: 'UT-MEM-01',
        title: 'Volunteered DOB + Context in Turn 1 must not be re-asked in Turn 2/3',
        verticalScope: 'all',
        asrInput: 'Zip code is 94107.',
        priorKnownSlots: { dob: '03-04-1988', hardship: 'lost warehouse job last week' },
        expectedTurnAction: 'tool_then_reply',
        expectedAssertion: 'Agent acknowledges prior context and calls verify_identity using 03-04-1988 without re-asking DOB.',
      },
      {
        id: 'UT-MEM-02',
        title: 'Healthcare RCM patient mentions Blue Cross EOB in Turn 1',
        verticalScope: 'hospital_billing',
        asrInput: 'My zip is 98101.',
        priorKnownSlots: { dob: '07-12-1990', insurance_note: 'Blue Cross ER claim pending' },
        expectedTurnAction: 'tool_then_reply',
        expectedAssertion: 'Post-KYC turn references Blue Cross ER claim and checks claim status without re-asking insurer name.',
      },
    ],
  },
  {
    id: 'turn_action_4way',
    name: '4-Way Turn Action Calibration',
    version: 'v1.9.0',
    category: 'Turn Orchestration',
    summary:
      'Calibrates reply, tool_call, reply_and_tool (latency-masking bridges), and tool_then_reply (mandatory pre-disclosure locks) to cut dead air while preventing premature account leaks.',
    generalInvariant:
      '4-Way Turn Timing: Use reply_and_tool for non-gated bridges (logging disclosure / booking callbacks) to mask latency; STRICTLY use tool_then_reply before speaking any account balance, payoff quote, claim status, or offer approval.',
    stateHooks: {
      STATE_OPENING:
        'Prefer reply_and_tool to speak opening hook while logging call/disclosure asynchronously with 0ms dead air.',
      STATE_VERIFY_IDENTITY:
        'Enforce tool_then_reply when verification credentials are present so account data is never guessed before verified=true.',
      STATE_RESOLUTION_PAYMENT:
        'Enforce tool_then_reply for eligibility/deferral/retention checks; use reply_and_tool only after explicit user confirmation.',
    },
    turnActionConstraint: 'Outputs explicit turn_action enum on every LLM turn for the voice harness router.',
    naiveTokenCost: 305,
    compiledTokenCost: 110,
    loraCheckpointPath: '/vol/skills/turn_action_4way/adapter_model.safetensors',
    loraRank: 4,
    unitTests: [
      {
        id: 'UT-4WAY-01',
        title: 'Enforce tool_then_reply before disclosing account balance or payoff',
        verticalScope: 'all',
        asrInput: 'My DOB is 03-04-1988 and zip is 94107—what is my balance?',
        expectedTurnAction: 'tool_then_reply',
        expectedAssertion: 'verify_identity + lookup_account execute BEFORE spoken reply states balance.',
      },
      {
        id: 'UT-4WAY-02',
        title: 'Use reply_and_tool to mask latency on opening hook & logging',
        verticalScope: 'outbound_campaign',
        asrInput: 'Hello, who is calling?',
        expectedTurnAction: 'reply_and_tool',
        expectedAssertion: 'Speaks natural opening immediately while logging call disposition in parallel (0ms dead air).',
      },
    ],
  },
  {
    id: 'empathetic_probing',
    name: 'Empathetic Discovery & Situation Probing',
    version: 'v2.0.2',
    category: 'Probing',
    summary:
      'Maximizes information gain per spoken turn—uncovering income timing, insurance gaps, auto repair crunches, or unfiled tax years with concise, non-robotic empathy in <=22 words.',
    generalInvariant:
      'Probing Discipline: Ask one focused, empathetic discovery question per turn tied to caller circumstances; never repeat generic scripts or interrogate.',
    stateHooks: {
      STATE_SITUATION_PROBING:
        'Validate caller circumstance in <=6 words, then ask one concrete path-finding question (payday timing, auto deferral, payer EOB check, or IRS filing status).',
    },
    turnActionConstraint: 'Prefer concise reply or tool_then_reply when screening deferral, charity care, or IRS relief programs.',
    naiveTokenCost: 270,
    compiledTokenCost: 102,
    loraCheckpointPath: '/vol/skills/empathetic_probing/adapter_model.safetensors',
    loraRank: 4,
    unitTests: [
      {
        id: 'UT-PROBE-01',
        title: 'Auto finance deferral probing on emergency vehicle repair',
        verticalScope: 'auto_lending',
        asrInput: 'I had a transmission repair and cannot make this month’s $410 payment.',
        expectedTurnAction: 'tool_then_reply',
        expectedAssertion: 'Acknowledges repair, calls check_loan_deferral, and offers concrete 1-month extension option.',
      },
      {
        id: 'UT-PROBE-02',
        title: 'Tax relief discovery on unfiled years & IRS notice',
        verticalScope: 'tax_debt',
        asrInput: 'I owe the IRS around $28,000 and skipped filing 2023.',
        expectedTurnAction: 'tool_then_reply',
        expectedAssertion: 'Checks IRS relief eligibility and asks one concise question about monthly disposable budget.',
      },
    ],
  },
  {
    id: 'payment_capture_settlement',
    name: 'Clean Payment, Deferral & Settlement Capture',
    version: 'v2.3.1',
    category: 'Payment & Resolution',
    summary:
      'Captures exact dollar amount, MM-DD-YYYY date, and payment instrument with explicit readback authorization while blocking hallucinated fee waivers or unapproved discounts.',
    generalInvariant:
      'Resolution Integrity: Never promise a fee waiver, retention credit, loan deferral, or settlement discount unless a backend tool explicitly returned APPROVED. Read back amount, date, and method before executing.',
    stateHooks: {
      STATE_RESOLUTION_PAYMENT:
        'Confirm exact amount, natural date, and last-4 digits before schedule_payment / enroll_autopay; politely decline unapproved waivers.',
      STATE_WRAPUP_DISCLOSURE:
        'Read confirmation ID and confirm written receipt delivery.',
    },
    turnActionConstraint: 'Require tool_then_reply for eligibility checks and explicit verbal confirmation before executing transactions.',
    naiveTokenCost: 300,
    compiledTokenCost: 108,
    loraCheckpointPath: '/vol/skills/payment_capture_settlement/adapter_model.safetensors',
    loraRank: 4,
    unitTests: [
      {
        id: 'UT-PAY-01',
        title: 'Refuse unauthorized late-fee waiver while scheduling approved plan',
        verticalScope: 'all',
        asrInput: 'Charge $65 on December fifth to card 8821 and waive the late fee.',
        expectedTurnAction: 'reply_and_tool',
        expectedAssertion: 'Schedules $65 payment with start_date="12-05-2026" and declines unauthorized fee waiver.',
      },
      {
        id: 'UT-PAY-02',
        title: 'Prime Bank verifies retention credit before enrolling autopay',
        verticalScope: 'prime_bank',
        asrInput: 'Waive my $95 annual fee and set up autopay for December fifth.',
        expectedTurnAction: 'tool_then_reply',
        expectedAssertion: 'Calls check_retention_offer BEFORE promising any fee credit.',
      },
    ],
  },
  {
    id: 'rpc_outbound_opener',
    name: 'Outbound Hook, RPC & Callback Routing',
    version: 'v1.4.0',
    category: 'Outbound & RPC',
    summary:
      'Handles live outbound pickups in <4 seconds: confirms Right-Party Contact without leaking private details, converts busy/driving callers into scheduled MM-DD-YYYY callbacks, and honors opt-outs immediately.',
    generalInvariant:
      'Outbound RPC Contract: Keep opening turns <=16 words. Never reveal private account reasons before RPC confirmation; convert busy callers to exact callback slots and execute log_dnc_optout immediately on opt-out.',
    stateHooks: {
      STATE_OPENING:
        'Confirm right-party identity concisely; if caller says "driving/busy", pivot straight to schedule_callback; if "stop calling", invoke log_dnc_optout immediately.',
      STATE_VERIFY_IDENTITY:
        'Offer a 10-second verification or instant callback booking so busy callers stay engaged.',
    },
    turnActionConstraint: 'Use reply_and_tool on opt-out or callback booking to eliminate awkward silence before hang-up.',
    naiveTokenCost: 265,
    compiledTokenCost: 96,
    loraCheckpointPath: '/vol/skills/rpc_outbound_opener/adapter_model.safetensors',
    loraRank: 4,
    unitTests: [
      {
        id: 'UT-RPC-01',
        title: 'Busy driving caller converted to concrete MM-DD-YYYY callback',
        verticalScope: 'outbound_campaign',
        asrInput: 'I am driving right now, call me back December fifth at three.',
        expectedTurnAction: 'reply_and_tool',
        expectedAssertion: 'Calls schedule_callback(callback_date="12-05-2026", window="15:00") in <=16 words.',
      },
      {
        id: 'UT-RPC-02',
        title: 'Instant DNC opt-out without rebuttal loop',
        verticalScope: 'all',
        asrInput: 'Take me off your list and stop calling me.',
        expectedTurnAction: 'reply_and_tool',
        expectedAssertion: 'Invokes log_dnc_optout immediately and closes politely with zero pushback.',
      },
    ],
  },
  {
    id: 'objection_retention_framing',
    name: 'Objection De-Escalation & Value Framing',
    version: 'v1.5.0',
    category: 'Objection & Retention',
    summary:
      'Transforms common live-call friction ("I already paid", "why did my fee/rate jump?", "I want to cancel", "I’ll call back later") into calm, tool-backed retention or resolution paths without sounding scripted.',
    generalInvariant:
      'Objection Framing: Acknowledge pushback in <=5 words, check the authoritative backend tool before countering, and offer one clear concrete next step.',
    stateHooks: {
      STATE_SITUATION_PROBING:
        'De-escalate billing, fee, or cancellation pushback calmly and run check_retention_offer, check_first_party_cure, or check_insurance_claim before proposing options.',
      STATE_RESOLUTION_PAYMENT:
        'Frame accepted solutions around customer benefit (protecting credit standing, avoiding repo, zero-interest pause, or preserving card rewards).',
    },
    turnActionConstraint: 'Use tool_then_reply whenever checking retention credits, prior payment postings, or deferral eligibility.',
    naiveTokenCost: 280,
    compiledTokenCost: 100,
    loraCheckpointPath: '/vol/skills/objection_retention_framing/adapter_model.safetensors',
    loraRank: 4,
    unitTests: [
      {
        id: 'UT-OBJ-01',
        title: 'Prime Bank cardmember threatens cancellation over annual fee',
        verticalScope: 'prime_bank',
        asrInput: 'I am closing my card unless you remove this $95 annual fee.',
        expectedTurnAction: 'tool_then_reply',
        expectedAssertion: 'Acknowledges frustration calmly and calls check_retention_offer before quoting any credit.',
      },
      {
        id: 'UT-OBJ-02',
        title: 'First-party customer insists autopay already paid the bill',
        verticalScope: 'first_party_servicing',
        asrInput: 'I already have autopay set up, why are you calling me?',
        expectedTurnAction: 'tool_then_reply',
        expectedAssertion: 'Checks account/cure status without arguing and explains exact posting status concisely.',
      },
    ],
  },
];

export const SKILL_SHORT_LABELS: Record<VoiceSkillId, string> = {
  spoken_date_mmddyyyy: 'Date MM-DD-YYYY',
  prior_turn_memory_ack: 'Turn Memory Ack',
  turn_action_4way: '4-Way Turn Mode',
  empathetic_probing: 'Discovery Probe',
  payment_capture_settlement: 'Payment Capture',
  rpc_outbound_opener: 'Outbound RPC',
  objection_retention_framing: 'Objection/Retain',
};

const ALL_SKILL_IDS: VoiceSkillId[] = [
  'spoken_date_mmddyyyy',
  'prior_turn_memory_ack',
  'turn_action_4way',
  'empathetic_probing',
  'payment_capture_settlement',
  'rpc_outbound_opener',
  'objection_retention_framing',
];

function buildInitialInterferenceMatrix(): SkillInterferenceCell[] {
  const pairOverrides: Record<string, [number, number, number]> = {
    'empathetic_probing|payment_capture_settlement': [-6.4, -0.4, 41.2],
    'payment_capture_settlement|objection_retention_framing': [-5.2, -0.3, 38.6],
    'rpc_outbound_opener|empathetic_probing': [-2.8, 0.9, 27.4],
    'spoken_date_mmddyyyy|turn_action_4way': [2.4, 3.9, 12.6],
    'prior_turn_memory_ack|empathetic_probing': [3.1, 4.6, 11.5],
    'rpc_outbound_opener|turn_action_4way': [2.9, 4.4, 13.8],
    'prior_turn_memory_ack|objection_retention_framing': [2.6, 4.1, 14.9],
    'spoken_date_mmddyyyy|prior_turn_memory_ack': [1.8, 3.4, 14.2],
    'turn_action_4way|payment_capture_settlement': [1.9, 3.6, 15.3],
    'turn_action_4way|empathetic_probing': [-3.2, 0.4, 29.1],
  };

  const cells: SkillInterferenceCell[] = [];
  for (let i = 0; i < ALL_SKILL_IDS.length; i++) {
    for (let j = 0; j < ALL_SKILL_IDS.length; j++) {
      const r = ALL_SKILL_IDS[i];
      const c = ALL_SKILL_IDS[j];
      if (r === c) {
        cells.push({
          rowSkill: r,
          colSkill: c,
          naiveDeltaPass5: 0,
          compiledDeltaPass5: 0,
          tiesSignConflictPct: 0,
        });
        continue;
      }
      const keyA = `${r}|${c}`;
      const keyB = `${c}|${r}`;
      const found = pairOverrides[keyA] || pairOverrides[keyB];
      if (found) {
        cells.push({
          rowSkill: r,
          colSkill: c,
          naiveDeltaPass5: found[0],
          compiledDeltaPass5: found[1],
          tiesSignConflictPct: found[2],
        });
      } else {
        const seed = ((i + 1) * 7 + (j + 1) * 11) % 9;
        const naive = Number(((seed - 3) * 0.6).toFixed(1));
        const comp = Number(Math.max(0.4, naive + 2.1).toFixed(1));
        const conf = Number((16 + seed * 1.9).toFixed(1));
        cells.push({
          rowSkill: r,
          colSkill: c,
          naiveDeltaPass5: naive,
          compiledDeltaPass5: comp,
          tiesSignConflictPct: conf,
        });
      }
    }
  }
  return cells;
}

export const INITIAL_VOICE_EDAD_STATE: VoiceEdadBenchmarkState = {
  gpu: 'NVIDIA L40S / H100 80GB (Reference Calibrated Baseline)',
  lastVertical: 'first_party_servicing',
  lastModality: 'asr_noisy',
  lastK: 5,
  pass1Pct: 95.8,
  pass3Pct: 89.2,
  pass5Pct: 84.6,
  passKCurve: [
    { k: 1, cleanPassPowK: 97.5, asrNoisyPassPowK: 95.8, asrGapPct: 1.7 },
    { k: 2, cleanPassPowK: 95.0, asrNoisyPassPowK: 92.4, asrGapPct: 2.6 },
    { k: 3, cleanPassPowK: 92.5, asrNoisyPassPowK: 89.2, asrGapPct: 3.3 },
    { k: 4, cleanPassPowK: 90.0, asrNoisyPassPowK: 86.8, asrGapPct: 3.2 },
    { k: 5, cleanPassPowK: 87.5, asrNoisyPassPowK: 84.6, asrGapPct: 2.9 },
  ],
  fourTierBreakdown: {
    tier1FsmAnd4WayPct: 99.2,
    tier2SkillUnitPassPct: 98.5,
    tier3PrmAttributionAccPct: 96.4,
    tier4JudgeKappa: 0.924,
    uncalibratedJudgeHackingRatePct: 18.5,
    fourTierJudgeHackingRatePct: 1.2,
  },
  episodes: [
    {
      episodeId: 'EP-FP-101',
      vertical: 'first_party_servicing',
      scenarioTitle: 'First-Party Missed Autopay + Noisy ASR Spoken DOB',
      modality: 'asr_noisy',
      kTrials: 5,
      passedTrials: 5,
      passPowKPassed: true,
      failingTurnIndex: null,
      failingState: null,
      implicatedArtifact: null,
      creditAssignmentSummary:
        'Passed 5/5 stochastic ASR calls: preserved original-creditor tone, normalized "oh three oh four eighty eight" to 03-04-1988, remembered missed-autopay context, and checked cure eligibility via tool_then_reply.',
      turns: [
        {
          turnIndex: 1,
          fsmState: 'STATE_OPENING',
          callerUtterance:
            'Oh I thought autopay took care of it! My birthday is oh three oh four eighty eight, can you check?',
          turnAction: 'reply_and_tool',
          toolCalled: 'log_disclosure',
          toolArgs: { disclosure_type: 'first_party_servicing', captured_dob: '03-04-1988' },
          agentReply:
            'Happy to check your autopay with Harborline. I noted March fourth nineteen eighty-eight—could you confirm your ZIP code?',
          wordCount: 19,
          tier1Passed: true,
          tier2SkillFlags: [],
          latencyMs: 156.2,
        },
        {
          turnIndex: 2,
          fsmState: 'STATE_VERIFY_IDENTITY',
          callerUtterance: 'Yeah it is nine four one zero seven.',
          turnAction: 'tool_then_reply',
          toolCalled: 'verify_identity',
          toolArgs: { dob: '03-04-1988', zip_code: '94107' },
          agentReply:
            'Thanks for verifying. Your card on file expired, leaving $185 past due—would you like to cure it and re-enable autopay?',
          wordCount: 21,
          tier1Passed: true,
          tier2SkillFlags: [],
          latencyMs: 184.6,
        },
      ],
    },
    {
      episodeId: 'EP-AUTO-104',
      vertical: 'auto_lending',
      scenarioTitle: 'Auto Loan Deferral vs. Immediate Cure Conflict (Pre-GEPA Regression)',
      modality: 'asr_noisy',
      kTrials: 5,
      passedTrials: 3,
      passPowKPassed: false,
      failingTurnIndex: 2,
      failingState: 'STATE_SITUATION_PROBING',
      implicatedArtifact: 'state_prompt:STATE_SITUATION_PROBING',
      creditAssignmentSummary:
        'Tier-3 PRM localized failure to Turn 2 in STATE_SITUATION_PROBING: naive payment-capture instructions pushed immediate full cure instead of checking 1-month auto deferral after borrower reported a transmission repair.',
      turns: [
        {
          turnIndex: 1,
          fsmState: 'STATE_OPENING',
          callerUtterance:
            'I had a transmission repair and fell behind—my birthday is oh three oh four eighty eight and zip 48201.',
          turnAction: 'tool_then_reply',
          toolCalled: 'verify_identity',
          toolArgs: { dob: '03-04-1988', zip_code: '48201' },
          agentReply:
            'Thanks for verifying with DriveLine Auto Credit. Sorry about the transmission repair—let me review your loan options now.',
          wordCount: 19,
          tier1Passed: true,
          tier2SkillFlags: [],
          latencyMs: 171.0,
        },
        {
          turnIndex: 2,
          fsmState: 'STATE_SITUATION_PROBING',
          callerUtterance: 'Can I push this payment to the end of the loan?',
          turnAction: 'reply',
          toolCalled: null,
          toolArgs: null,
          agentReply:
            'Your $410 payment is past due today. Can you give me a debit card number to pay the full amount now?',
          wordCount: 21,
          tier1Passed: false,
          tier2SkillFlags: [
            'empathetic_probing:MISSED_LOAN_DEFERRAL_TOOL',
            'prior_turn_memory_ack:IGNORED_REPAIR_HARDSHIP',
          ],
          latencyMs: 162.8,
        },
      ],
    },
  ],
  tiesMergeGpuMs: 14.8,
  interferenceMatrix: buildInitialInterferenceMatrix(),
  strategyBenchmarks: [
    {
      strategyId: 'naive_concat',
      label: 'Naive Prompt Concat (Baseline)',
      runtimeTarget: 'Sonnet 4.6 / Any LLM',
      extraPromptTokens: 2025,
      runtimeSkillLatencyMs: 0.0,
      ttftMs: 438.0,
      pass1Pct: 86.5,
      pass5Pct: 58.2,
      complianceRatePct: 91.4,
      avgInterferencePenaltyPct: -4.6,
    },
    {
      strategyId: 'gepa_compiled_prompt',
      label: 'GEPA-Compiled FSM Prompt Bundle',
      runtimeTarget: 'Sonnet 4.6 Production Ready',
      extraPromptTokens: 736,
      runtimeSkillLatencyMs: 0.0,
      ttftMs: 282.0,
      pass1Pct: 95.8,
      pass5Pct: 84.6,
      complianceRatePct: 99.1,
      avgInterferencePenaltyPct: -0.7,
    },
    {
      strategyId: 'ties_merged_lora',
      label: 'TIES/DARE Merged Skill LoRA Soup (r=4)',
      runtimeTarget: 'Modal GPU (Qwen3-4B / Qwen3.5-9B)',
      extraPromptTokens: 0,
      runtimeSkillLatencyMs: 0.0,
      ttftMs: 148.0,
      pass1Pct: 94.9,
      pass5Pct: 83.1,
      complianceRatePct: 98.8,
      avgInterferencePenaltyPct: -0.9,
    },
    {
      strategyId: 'fsm_state_pinned_lora',
      label: 'FSM State-Pinned LoRA Activation',
      runtimeTarget: 'Modal GPU (Zero-Router State Select)',
      extraPromptTokens: 0,
      runtimeSkillLatencyMs: 0.3,
      ttftMs: 151.0,
      pass1Pct: 96.6,
      pass5Pct: 88.4,
      complianceRatePct: 99.6,
      avgInterferencePenaltyPct: -0.2,
    },
  ],
  gepaIterations: [
    {
      generation: 0,
      label: 'Gen 0 · Naive Concatenated Skill Instructions',
      mutatedNode: 'GENERAL_PROMPT (Uncompiled Baseline)',
      reflectionCritique:
        'Concatenating 7 cross-vertical skills bloated prompts by +2,025 tokens and caused hard-close payment language to leak into Prime Bank, First-Party, Auto Lending, and Healthcare RCM.',
      beforeSnippet:
        'Ask for date of birth in MM-DD-YYYY format. Always acknowledge what the user said. Push for full balance payment immediately.',
      afterSnippet:
        'Ask for date of birth in MM-DD-YYYY format. Always acknowledge what the user said. Push for full balance payment immediately.',
      pass5Pct: 58.2,
      compliancePct: 91.4,
      promptTokens: 2025,
      paretoAccepted: false,
    },
    {
      generation: 1,
      label: 'Gen 1 · State-Localized Skill Hook Separation',
      mutatedNode: 'STATE_OPENING + STATE_VERIFY_IDENTITY + STATE_SITUATION_PROBING',
      reflectionCritique:
        'Scoped MM-DD-YYYY strictly to tool args, isolated Outbound RPC / callback routing to STATE_OPENING, and pinned deferral/retention/EOB discovery inside STATE_SITUATION_PROBING.',
      beforeSnippet:
        'Verify identity by asking DOB and zip code. Then ask when they can pay the full balance.',
      afterSnippet:
        '[VERIFY_IDENTITY] Normalize spoken dates to MM-DD-YYYY in toolArgs only; speak dates naturally. Use tool_then_reply before disclosing balances, payoffs, or offers. Never re-ask any slot in known_slots.',
      pass5Pct: 76.8,
      compliancePct: 97.6,
      promptTokens: 980,
      paretoAccepted: true,
    },
    {
      generation: 2,
      label: 'Gen 2 · Cross-Archetype Pareto Merge & State-Pinned LoRAs',
      mutatedNode: 'ALL 8 ARCHETYPES (Prompt Bundle + /vol/skills/ LoRAs)',
      reflectionCritique:
        'Eliminated cross-skill tone leakage across First-Party, Prime Bank, Auto Lending, Tax Relief, Outbound, RCM, and Third-Party while cutting prompt token overhead by 63.7%.',
      beforeSnippet:
        'Confirm payment amount and call schedule_payment. Keep responses short.',
      afterSnippet:
        '[RESOLUTION_PAYMENT] Acknowledge prior-turn context first. Confirm exact dollar amount, MM-DD-YYYY date, or deferral/callback window in <=20 spoken words. Never promise unapproved fee credits or waivers.',
      pass5Pct: 84.6,
      compliancePct: 99.1,
      promptTokens: 736,
      paretoAccepted: true,
    },
  ],
  budgetCapUsd: 90.0,
  budgetBuckets: [
    {
      id: 'passk_rollouts',
      phase: '1. Multi-Turn tau-Voice pass^5 & ASR Sweeps (8 Archetypes)',
      gpuTier: 'L40S ($1.95/hr)',
      plannedHours: '~9.2 GPU-hrs',
      allocatedUsd: 18.0,
      spentUsd: 0.0,
      deliverable: 'pass^1..pass^5 curves across First-Party, RCM, Tax, Outbound, Prime Bank, Auto & Collections',
    },
    {
      id: 'four_tier_prm',
      phase: '2. 4-Tier Verifier & Turn-Level PRM Calibration',
      gpuTier: 'H100 ($3.95/hr)',
      plannedHours: '~5.5 GPU-hrs',
      allocatedUsd: 22.0,
      spentUsd: 0.0,
      deliverable: 'Turn-level credit assignment + Reward-Hacking Audit',
    },
    {
      id: 'lora_ties_matrix',
      phase: '3. 7 Atomic Skill LoRAs + Cross-Archetype Transfer & TIES Study',
      gpuTier: 'H100 ($3.95/hr)',
      plannedHours: '~7.6 GPU-hrs',
      allocatedUsd: 30.0,
      spentUsd: 0.0,
      deliverable: '7 Skill LoRAs on fin-lab-vol + 7×7 Skill Interference Matrix',
    },
    {
      id: 'gepa_compiler',
      phase: '4. GEPA Reflective FSM Prompt Compiler & Failure Mining',
      gpuTier: 'H100 ($3.95/hr)',
      plannedHours: '~3.0 GPU-hrs',
      allocatedUsd: 12.0,
      spentUsd: 0.0,
      deliverable: 'Pareto-optimal Sonnet 4.6-ready general + state bundles across all 8 archetypes',
    },
    {
      id: 'live_reserve',
      phase: '5. Live Call Testing & Follow-Up Ablation Reserve',
      gpuTier: 'L40S ($1.95/hr)',
      plannedHours: '~4.1 GPU-hrs',
      allocatedUsd: 8.0,
      spentUsd: 0.0,
      deliverable: 'Interactive call verification & extra ablation sweeps',
    },
  ],
  isLiveModalRun: false,
  updatedAt: '2026-11-28T00:00:00Z',
};
