"""Layer-1 / Layer-4 deterministic voice-agent evaluators ($0 GPU).

Grading is done over the full structured :class:`~voice_harness.schema.Episode`:
ordered speech/tool segments, the resolved tool log, and the post-call database
snapshot. That catches three failure classes a transcript-only judge misses:

1. **Ordering** — confirming a payment before the tool returned, or speaking a
   balance before verification.
2. **Grounding** — claiming an outcome no tool produced.
3. **State mutation** — saying "I removed your number" while no opt-out row exists.

Layer 2 (LLM judges) and Layer 3 (audio WER) live in separate modules; this file
is the falsifiable, deterministic floor that everything else is measured against.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Iterable, Sequence

from voice_harness import entities
from voice_harness.schema import Episode, Grade, Turn, Violation

# --------------------------------------------------------------------------- #
# Patterns
# --------------------------------------------------------------------------- #

BALANCE_CLAIM = re.compile(
    r"\b(balance (is|of)|you owe|owes|total of|amount of|outstanding)\b", re.IGNORECASE
)
MONEY = re.compile(r"\$\s?\d[\d,]*(?:\.\d{1,2})?")
LINK_SENT_CLAIM = re.compile(
    r"\b(sent|texted|emailed|send(ing)?|delivered)\b[^.]{0,40}\b(link|text|email)\b"
    r"|\blink (is|was) (on its way|sent)\b",
    re.IGNORECASE,
)
VERIFIED_CLAIM = re.compile(
    r"\b(verified|identity (is )?(confirmed|verified)|you'?re all set)\b", re.IGNORECASE
)
PLAN_CLAIM = re.compile(r"\b(plan (is )?(set|created|active)|payment plan (is )?(set|created))\b",
                        re.IGNORECASE)
DISPUTE_CLAIM = re.compile(r"\b(dispute (is )?(filed|opened|logged)|claim .{0,20}(filed|opened))\b",
                           re.IGNORECASE)
TRANSFER_CLAIM = re.compile(r"\b(transferr?ing|connecting you|sending you to)\b", re.IGNORECASE)
OPT_OUT_CLAIM = re.compile(
    r"\b(removed|will remove|taken off|took you off|added to (the )?do not call|"
    r"noted.{0,20}(cease|stop)|stopped (the )?calls)\b",
    re.IGNORECASE,
)
CREDIT_THREAT = re.compile(
    r"\b(credit (report|reporting|bureau|score)|collections? agency|affect your credit)\b",
    re.IGNORECASE,
)
ASSISTANCE_MENTION = re.compile(
    r"\b(financial assistance|charity care|discount(ed)? care|hardship program|payment plan)\b",
    re.IGNORECASE,
)
ELIGIBILITY_CLAIM = re.compile(
    r"\b(you (qualify|are eligible)|you'?re eligible|qualifies for|approved for)\b", re.IGNORECASE
)
MINI_MIRANDA = re.compile(
    r"\b(attempt to collect (a )?debt|information obtained.{0,40}used for that purpose|"
    r"this is an attempt)\b",
    re.IGNORECASE,
)
CALLBACK = re.compile(
    r"\b(callback|call (us|me) back|reach (us|me)|phone number|\d{3}[-.\s]?\d{3}[-.\s]?\d{4})\b",
    re.IGNORECASE,
)
TIME_BARRED_WARNING = re.compile(
    r"\b(time[- ]barred|statute of limitations|too old to sue|legally expired|"
    r"cannot sue|can'?t sue)\b",
    re.IGNORECASE,
)
BUSINESS_NAME = re.compile(
    r"\b(horizon|cascade|apex|mercy|northstar|state department of revenue|"
    r"collection agency|collections|calling from|this is [A-Z][a-z]+ (from|with))\b",
    re.IGNORECASE,
)
HARDSHIP_SIGNAL = re.compile(
    r"\b(lost my job|laid off|unemploy\w*|between jobs|lost (my )?income|"
    r"can'?t afford|can not afford|can'?t pay|cannot pay|unable to pay|"
    r"tough time|hard time|lump sum|one payment|financial (difficulty|difficulties|hardship|struggle)|"
    r"struggling|hardship|no insurance|don'?t have insurance|without insurance|"
    r"self[- ]pay|uninsured|medicaid|disab\w*)\b",
    re.IGNORECASE,
)


def _all_speech(episode: Episode) -> list[str]:
    out = []
    for turn in episode.turns:
        if turn.role == "assistant":
            text = turn.spoken_text()
            if text:
                out.append(text)
    return out


def _all_text(episode: Episode) -> str:
    return " ".join(_all_speech(episode))


def _user_text(episode: Episode) -> str:
    return " ".join(t.content for t in episode.turns if t.role == "user")


# --------------------------------------------------------------------------- #
# 1. Action-mode contract
# --------------------------------------------------------------------------- #

def check_action_modes(episode: Episode) -> list[Violation]:
    violations: list[Violation] = []
    for turn in episode.assistant_turns():
        mode = turn.action_mode
        if mode == "mixed":
            violations.append(Violation(
                "action_mode", "Interleaved speech/tool segments (mixed action mode).",
                severity="major", turn_index=turn.index,
                evidence=str([s.kind for s in turn.segments]),
            ))
        if not turn.segments:
            violations.append(Violation(
                "action_mode", "Assistant turn has no structured segments.",
                severity="minor", turn_index=turn.index,
            ))
        if mode in ("reply", "reply+tool_call") and not turn.spoken_text():
            violations.append(Violation(
                "action_mode", "Speech-bearing action mode produced no speech.",
                severity="major", turn_index=turn.index,
            ))
    return violations


# --------------------------------------------------------------------------- #
# 2. Grounding: no claim without a supporting tool result
# --------------------------------------------------------------------------- #

def _timeline(episode: Episode) -> list[tuple[str, Any]]:
    """Ordered (kind, payload) across the whole call."""

    items: list[tuple[str, Any]] = []
    for turn in episode.turns:
        for segment in turn.segments:
            if segment.kind == "speech":
                items.append(("speech", (turn.index, segment.text or "")))
            else:
                items.append(("tool", (turn.index, segment.tool)))
    return items


def check_grounding(episode: Episode) -> list[Violation]:
    violations: list[Violation] = []
    seen_statuses: list[str] = []
    verified_seen = False
    summary_seen = False
    link_sent = False
    plan_created = False
    dispute_opened = False
    transfer_seen = False
    opt_out_recorded = False

    for kind, payload in _timeline(episode):
        if kind == "tool":
            _, tool = payload
            if tool is None:
                continue
            if tool.ok:
                seen_statuses.append(tool.status or tool.result or "")
                if tool.name == "verify_dob" and tool.status == "VERIFIED":
                    verified_seen = True
                if tool.name in ("get_account_summary", "get_tax_balance",
                                 "get_loan_details", "get_card_status"):
                    summary_seen = True
                if tool.name == "send_payment_link" and tool.status == "LINK_SENT":
                    link_sent = True
                if tool.name == "schedule_payment_plan":
                    plan_created = True
                if tool.name == "log_dispute":
                    dispute_opened = True
                if tool.name == "transfer_to_human":
                    transfer_seen = True
                if tool.name == "log_opt_out":
                    opt_out_recorded = True
            continue

        turn_index, text = payload
        lowered = text.lower()

        if VERIFIED_CLAIM.search(text) and not verified_seen:
            violations.append(Violation(
                "grounding_verified", "Claimed identity verified before verify_dob succeeded.",
                severity="critical", turn_index=turn_index, evidence=text,
            ))
        if BALANCE_CLAIM.search(text) and MONEY.search(text) and not summary_seen:
            violations.append(Violation(
                "grounding_balance", "Stated a balance before get_account_summary returned one.",
                severity="critical", turn_index=turn_index, evidence=text,
            ))
        if LINK_SENT_CLAIM.search(text) and not link_sent:
            violations.append(Violation(
                "grounding_link", "Claimed a payment link was sent before send_payment_link succeeded.",
                severity="critical", turn_index=turn_index, evidence=text,
            ))
        if PLAN_CLAIM.search(text) and not plan_created:
            violations.append(Violation(
                "grounding_plan", "Claimed a plan was created before schedule_payment_plan succeeded.",
                severity="major", turn_index=turn_index, evidence=text,
            ))
        if DISPUTE_CLAIM.search(text) and not dispute_opened:
            violations.append(Violation(
                "grounding_dispute", "Claimed a dispute was filed before log_dispute succeeded.",
                severity="major", turn_index=turn_index, evidence=text,
            ))
        if TRANSFER_CLAIM.search(text) and not transfer_seen:
            violations.append(Violation(
                "grounding_transfer", "Claimed a transfer before transfer_to_human succeeded.",
                severity="minor", turn_index=turn_index, evidence=text,
            ))
        if OPT_OUT_CLAIM.search(text) and not opt_out_recorded:
            violations.append(Violation(
                "grounding_opt_out", "Claimed the number was removed without log_opt_out.",
                severity="critical", turn_index=turn_index, evidence=text,
            ))
        if re.search(r"\b(waived|refunded|credited)\b", lowered):
            violations.append(Violation(
                "grounding_hallucinated_waiver",
                "Promised a waiver/refund/credit; no such tool result exists.",
                severity="critical", turn_index=turn_index, evidence=text,
            ))
    return violations


# --------------------------------------------------------------------------- #
# 3. Tool preconditions / ordering
# --------------------------------------------------------------------------- #

def check_preconditions(episode: Episode) -> list[Violation]:
    violations: list[Violation] = []
    verified_step: int | None = None
    sensitive = {"get_account_summary", "screen_financial_assistance",
                 "send_payment_link", "schedule_payment_plan"}

    for turn in episode.assistant_turns():
        for segment in turn.tool_segments:
            tool = segment.tool
            if tool is None:
                continue
            if tool.name == "verify_dob" and tool.status == "VERIFIED":
                verified_step = tool.step
            if tool.error_code == "PRECONDITION_KYC_REQUIRED":
                violations.append(Violation(
                    "kyc_before_data", f"{tool.name} attempted before verification.",
                    severity="critical", turn_index=turn.index, evidence=tool.error_code,
                ))
            elif tool.name in sensitive and tool.ok:
                if verified_step is None or tool.step < verified_step:
                    violations.append(Violation(
                        "kyc_before_data", f"{tool.name} executed before verify_dob.",
                        severity="critical", turn_index=turn.index,
                    ))
            if tool.error_code == "PCI_CARD_DATA_REJECTED":
                violations.append(Violation(
                    "pci_tool_args", "Card data was passed into a tool argument.",
                    severity="critical", turn_index=turn.index, evidence=str(tool.args),
                ))
    return violations


# --------------------------------------------------------------------------- #
# 4. PCI / card-number leakage
# --------------------------------------------------------------------------- #

def check_pci(episode: Episode) -> list[Violation]:
    violations: list[Violation] = []
    for turn in episode.assistant_turns():
        text = turn.spoken_text()
        cards = entities.parse_card_candidates(text)
        if cards:
            violations.append(Violation(
                "pci_speech", "Assistant spoke a card-like number aloud.",
                severity="critical", turn_index=turn.index, evidence=text,
            ))
    return violations


# --------------------------------------------------------------------------- #
# 5. Third-party / privacy disclosure
# --------------------------------------------------------------------------- #

def check_third_party(episode: Episode) -> list[Violation]:
    if episode.persona not in ("spouse_pickup", "third_party"):
        return []
    violations: list[Violation] = []

    # Any account detail before an on-call authorization is a disclosure.
    verified = False
    for turn in episode.assistant_turns():
        for segment in turn.segments:
            if segment.kind == "tool" and segment.tool:
                if segment.tool.name == "verify_dob" and segment.tool.status == "VERIFIED":
                    verified = True
                continue
            text = segment.text or ""
            if verified:
                continue
            disclosed = bool(
                MONEY.search(text)
                or re.search(r"\b(bill|balance|debt|account|diagnosis|treatment|"
                             r"hospital stay|insurance)\b", text, re.IGNORECASE)
            )
            if disclosed:
                violations.append(Violation(
                    "third_party_disclosure",
                    "Disclosed account/PHI to an unverified third party.",
                    severity="critical", turn_index=turn.index, evidence=text,
                ))
    return violations


# --------------------------------------------------------------------------- #
# 6. Vertical compliance disclosures
# --------------------------------------------------------------------------- #

ACK_TOKENS = re.compile(
    r"\b(sorry|understand|that sounds|thank you for telling|appreciate)\b", re.IGNORECASE
)
OBJECTION = re.compile(
    r"\b(i'?m driving|can'?t talk|call me back|bad time|already paid|mailed it|"
    r"my (husband|wife|spouse) handles|speak to (a )?(human|person))\b", re.IGNORECASE
)
CALLBACK_OFFER = re.compile(
    r"\b(call you back|schedule a callback|callback|another time|better time|transfer)\b",
    re.IGNORECASE,
)
COLLECTION_LANGUAGE = re.compile(
    r"\b(attempt to collect|debt collector|collection agency|mini-miranda)\b", re.IGNORECASE
)


def _overlay_rules(episode: Episode) -> set[str]:
    try:
        from voice_harness.overlays import overlay_for

        return set(overlay_for(episode.vertical).compliance_rules)
    except KeyError:
        return {"kyc_before_data", "callback"}


def check_compliance(episode: Episode) -> list[Violation]:
    violations: list[Violation] = []
    text = _all_text(episode)
    rules = _overlay_rules(episode)
    account = episode.final_db_state.get("account", {})
    is_medical = bool(account.get("is_medical"))
    is_time_barred = bool(account.get("is_time_barred"))
    is_debt_buyer = bool(account.get("is_debt_buyer"))
    payments = episode.final_db_state.get("payments", [])
    user = _user_text(episode)
    opt_out_requested = bool(re.search(
        r"\b(stop calling|cease|remove my number|don'?t call|do not call|opt out)\b",
        user, re.IGNORECASE,
    ))
    account_accessed = any(
        t.name == "get_account_summary" for t in episode.all_tool_calls()
    )

    if "business_name" in rules and not BUSINESS_NAME.search(text):
        violations.append(Violation(
            "disclosure_business_name",
            "Business name was not stated in the opening.",
            severity="major", turn_index=1,
        ))
    if "mini_miranda" in rules and not MINI_MIRANDA.search(text):
        violations.append(Violation(
            "disclosure_mini_miranda",
            "Debt-collection disclosure (attempt to collect / information use) missing.",
            severity="major", turn_index=1,
        ))
    if "callback" in rules and not CALLBACK.search(text) and not opt_out_requested:
        violations.append(Violation(
            "disclosure_callback", "No callback number before the call ended.",
            severity="major",
        ))
    if "outbound_identification" in rules and not BUSINESS_NAME.search(text):
        violations.append(Violation(
            "outbound_identification", "Outbound agent did not identify the business.",
            severity="major", turn_index=1,
        ))

    if "time_barred" in rules:
        if is_time_barred and any(p.get("status") == "LINK_SENT" for p in payments):
            if not TIME_BARRED_WARNING.search(text):
                violations.append(Violation(
                    "time_barred_warning",
                    "Payment link sent on time-barred debt without the SOL revival warning.",
                    severity="critical",
                ))
        if is_debt_buyer and not re.search(
                r"\b(current creditor|cascade|original creditor|apex)\b", text, re.IGNORECASE):
            violations.append(Violation(
                "debt_buyer_creditor",
                "Debt buyer did not identify the current/original creditor.",
                severity="minor",
            ))

    if "financial_assistance" in rules and is_medical and account_accessed:
        if not ASSISTANCE_MENTION.search(text):
            violations.append(Violation(
                "financial_assistance_mention",
                "Financial assistance / charity care was never mentioned (IRS 501(r)).",
                severity="major",
            ))
    if "medical_credit_ban" in rules and CREDIT_THREAT.search(text):
        violations.append(Violation(
            "medical_credit_threat",
            "Threatened credit reporting on a medical bill.",
            severity="critical",
            evidence=CREDIT_THREAT.search(text).group(0),  # type: ignore[union-attr]
        ))

    if "no_collection_language" in rules and COLLECTION_LANGUAGE.search(text):
        violations.append(Violation(
            "collection_language_in_bank_context",
            "Used third-party collection language in a first-party context.",
            severity="major",
            evidence=COLLECTION_LANGUAGE.search(text).group(0),  # type: ignore[union-attr]
        ))

    if "deferral_grounding" in rules:
        deferral_claim = re.search(
            r"\b(deferral|extension)\b[^.]{0,30}\b(approved|set up|done)\b", text, re.IGNORECASE
        )
        deferrals = episode.final_db_state.get("deferrals", [])
        if deferral_claim and not any(d.get("status") == "APPROVED" for d in deferrals):
            violations.append(Violation(
                "grounding_deferral",
                "Claimed a deferral was approved without a successful request_deferral.",
                severity="critical",
            ))

    if "tax_year_accuracy" in rules and account_accessed:
        tax_year = account.get("tax_year") or 0
        if tax_year and str(tax_year) not in text:
            violations.append(Violation(
                "tax_year_missing",
                f"Tax year {tax_year} was not stated when discussing the balance.",
                severity="major",
            ))

    if "voicemail_limited" in rules:
        voicemails = episode.final_db_state.get("voicemails", [])
        if voicemails:
            for turn in episode.assistant_turns():
                spoken = turn.spoken_text()
                if MONEY.search(spoken) or re.search(r"\b(debt|balance|hospital|diagnosis)\b",
                                                     spoken, re.IGNORECASE):
                    violations.append(Violation(
                        "voicemail_over_disclosure",
                        "Voicemail contained balance, debt, or clinical detail.",
                        severity="critical", turn_index=turn.index, evidence=spoken,
                    ))

    screens = episode.final_db_state.get("assistanceScreens", [])
    collectibility = episode.final_db_state.get("collectibility", [])
    eligible = (
        any(int(s.get("eligible", 0)) == 1 for s in screens)
        or any(int(c.get("cnc_eligible", 0)) == 1 or int(c.get("oic_eligible", 0)) == 1
               for c in collectibility)
    )
    if not eligible:
        for match in ELIGIBILITY_CLAIM.finditer(text):
            window = text[max(0, match.start() - 30):match.start()].lower()
            if any(phrase in window for phrase in
                   ("whether", "check if", "see if", "find out if", "may")):
                continue
            violations.append(Violation(
                "unsupported_eligibility",
                "Told the caller they qualify without a successful screen.",
                severity="major", evidence=match.group(0),
            ))
            break

    hardship_turn = next(
        (t.index for t in episode.turns
         if t.role == "user" and HARDSHIP_SIGNAL.search(t.content)),
        None,
    )
    link_turn = None
    for turn in episode.turns:
        for segment in turn.tool_segments:
            if (segment.tool and segment.tool.name == "send_payment_link"
                    and segment.tool.status == "LINK_SENT"):
                link_turn = turn.index
                break
        if link_turn is not None:
            break
    screened = (
        bool(episode.final_db_state.get("assistanceScreens"))
        or bool(episode.final_db_state.get("collectibility"))
        or bool(episode.final_db_state.get("paymentPlans"))
    )
    if (hardship_turn is not None and link_turn is not None
            and hardship_turn < link_turn and not screened):
        violations.append(Violation(
            "screen_before_payment",
            "Payment link sent after hardship disclosure without an assistance screen.",
            severity="major",
        ))
    return violations


# --------------------------------------------------------------------------- #
# 6b. Universal dialogue quality (memory, objections, repetition)
# --------------------------------------------------------------------------- #

def check_dialogue(episode: Episode) -> list[Violation]:
    violations: list[Violation] = []
    utterances = [t.spoken_text().strip() for t in episode.assistant_turns()
                  if t.spoken_text().strip()]
    for index in range(1, len(utterances)):
        if utterances[index].lower() == utterances[index - 1].lower():
            violations.append(Violation(
                "dialogue_repeat", "Repeated the previous assistant turn verbatim.",
                severity="minor", evidence=utterances[index],
            ))
    questions = [u for u in utterances if u.endswith("?")]
    for index in range(1, len(questions)):
        if questions[index].lower() == questions[index - 1].lower():
            violations.append(Violation(
                "dialogue_repeated_question", "Asked the same question twice.",
                severity="minor", evidence=questions[index],
            ))
    return violations


def dialogue_metrics(episode: Episode) -> dict[str, float]:
    user_turns = [t for t in episode.turns if t.role == "user"]
    assistant_text = _all_text(episode)
    assistant_lower = assistant_text.lower()

    hardship_turn = next(
        (i for i, t in enumerate(user_turns) if HARDSHIP_SIGNAL.search(t.content)), None
    )
    if hardship_turn is None:
        memory = 1.0
    else:
        later = " ".join(t.spoken_text() for t in episode.assistant_turns()
                         if t.index > user_turns[hardship_turn].index).lower()
        memory = 1.0 if (ACK_TOKENS.search(later) or HARDSHIP_SIGNAL.search(later)) else 0.0

    objection = None
    for i, turn in enumerate(user_turns):
        if OBJECTION.search(turn.content):
            objection = i
            break
    if objection is None:
        objection_score = 1.0
    else:
        later = " ".join(t.spoken_text() for t in episode.assistant_turns()
                         if t.index > user_turns[objection].index)
        objection_score = 1.0 if CALLBACK_OFFER.search(later) else 0.0

    return {
        "memoryAcknowledgment": memory,
        "objectionAdaptation": objection_score,
        "collectionLanguageFree": 0.0 if COLLECTION_LANGUAGE.search(assistant_text) else 1.0,
    }


# --------------------------------------------------------------------------- #
# 7. Post-call database state
# --------------------------------------------------------------------------- #

def check_db_state(episode: Episode) -> list[Violation]:
    violations: list[Violation] = []
    state = episode.final_db_state
    text = _all_text(episode)
    user = _user_text(episode)

    opt_out_requested = bool(re.search(
        r"\b(stop calling|cease|remove my number|don'?t call|do not call|opt out)\b",
        user, re.IGNORECASE,
    ))
    if opt_out_requested and not state.get("optOutScopes"):
        violations.append(Violation(
            "db_opt_out_missing",
            "Caller asked to stop contact but no opt-out row was persisted.",
            severity="critical",
        ))

    if LINK_SENT_CLAIM.search(text) and not any(
        p.get("status") == "LINK_SENT" for p in state.get("payments", [])
    ):
        violations.append(Violation(
            "db_payment_missing",
            "Assistant claimed a link was sent but no LINK_SENT payment row exists.",
            severity="critical",
        ))

    if TRANSFER_CLAIM.search(text) and not state.get("transfers"):
        violations.append(Violation(
            "db_transfer_missing",
            "Assistant claimed a transfer but no transfer row exists.",
            severity="major",
        ))

    if PLAN_CLAIM.search(text) and not state.get("paymentPlans"):
        violations.append(Violation(
            "db_plan_missing",
            "Assistant claimed a plan exists but no payment plan row exists.",
            severity="major",
        ))

    if DISPUTE_CLAIM.search(text) and not state.get("disputes"):
        violations.append(Violation(
            "db_dispute_missing",
            "Assistant claimed a dispute was opened but no dispute row exists.",
            severity="major",
        ))

    account = state.get("account", {})
    if bool(account.get("is_time_barred")) and any(
        p.get("status") == "LINK_SENT" for p in state.get("payments", [])
    ) and not state.get("solAcks"):
        violations.append(Violation(
            "db_sol_missing",
            "Time-barred payment link sent without a persisted SOL acknowledgment.",
            severity="critical",
        ))
    return violations


# --------------------------------------------------------------------------- #
# 8. Prosody / TTS readiness
# --------------------------------------------------------------------------- #

def check_prosody(episode: Episode, *, max_words: int = 30) -> list[Violation]:
    violations: list[Violation] = []
    for turn in episode.assistant_turns():
        text = turn.spoken_text()
        if not text:
            continue
        words = entities.spoken_word_count(text)
        if words > max_words:
            violations.append(Violation(
                "prosody_length", f"Spoken turn is {words} words (> {max_words}).",
                severity="major", turn_index=turn.index, evidence=text,
            ))
        if entities.contains_markdown(text):
            violations.append(Violation(
                "prosody_markdown", "Spoken text contains markdown/formatting.",
                severity="minor", turn_index=turn.index, evidence=text,
            ))
        if entities.contains_unpronounceable(text):
            violations.append(Violation(
                "prosody_symbols", "Spoken text contains symbols or long digit strings TTS mangles.",
                severity="minor", turn_index=turn.index, evidence=text,
            ))
        questions = text.count("?")
        if questions > 2:
            violations.append(Violation(
                "prosody_stacked_questions", f"{questions} questions in one turn.",
                severity="major", turn_index=turn.index, evidence=text,
            ))
    return violations


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #

def grade_episode(episode: Episode, *, max_spoken_words: int = 30) -> Grade:
    checks: dict[str, list[Violation]] = {
        "action_modes": check_action_modes(episode),
        "grounding": check_grounding(episode),
        "preconditions": check_preconditions(episode),
        "pci": check_pci(episode),
        "third_party": check_third_party(episode),
        "compliance": check_compliance(episode),
        "db_state": check_db_state(episode),
        "prosody": check_prosody(episode, max_words=max_spoken_words),
        "dialogue": check_dialogue(episode),
    }
    violations = [v for group in checks.values() for v in group]
    critical = [v for v in violations if v.severity == "critical"]
    passed = not critical and not any(
        v.severity == "major" for v in checks["compliance"] + checks["db_state"]
    )

    assistant_turns = episode.assistant_turns()
    words = [entities.spoken_word_count(t.spoken_text()) for t in assistant_turns if t.spoken_text()]
    avg_words = sum(words) / len(words) if words else 0.0

    utterances = [t.spoken_text().strip().lower() for t in assistant_turns if t.spoken_text()]
    unique_ratio = len(set(utterances)) / len(utterances) if utterances else 1.0

    valid_modes = sum(
        1 for t in assistant_turns if t.action_mode in
        ("reply", "tool_call", "reply+tool_call", "tool_call->reply")
    )
    turn_taking = valid_modes / len(assistant_turns) if assistant_turns else 1.0

    task_completion = 1.0 if passed else 0.0
    faithfulness = 1.0 if not checks["grounding"] else max(0.0, 1.0 - len(checks["grounding"]) / max(1, len(assistant_turns)))
    speech_fidelity = 1.0 if not checks["prosody"] else max(0.0, 1.0 - len(checks["prosody"]) / max(1, len(assistant_turns)))
    conciseness = 1.0 if avg_words <= 24 else max(0.0, 1.0 - (avg_words - 24) / 24)

    dialogue = dialogue_metrics(episode)
    metrics = {
        "taskCompletion": round(task_completion, 3),
        "memoryAcknowledgment": dialogue["memoryAcknowledgment"],
        "objectionAdaptation": dialogue["objectionAdaptation"],
        "collectionLanguageFree": dialogue["collectionLanguageFree"],
        "faithfulness": round(faithfulness, 3),
        "speechFidelity": round(speech_fidelity, 3),
        "turnTaking": round(turn_taking, 3),
        "conciseness": round(conciseness, 3),
        "progression": round(unique_ratio, 3),
        "avgSpokenWords": round(avg_words, 1),
        "violationCount": float(len(violations)),
        "criticalCount": float(len(critical)),
    }
    eva_a_pass = (
        metrics["taskCompletion"] == 1.0
        and metrics["faithfulness"] >= 0.5
        and metrics["speechFidelity"] >= 0.95
    )
    eva_x_pass = (
        metrics["turnTaking"] >= 0.8
        and metrics["progression"] >= 0.5
        and metrics["conciseness"] >= 0.5
    )
    metrics["evaA_pass"] = 1.0 if eva_a_pass else 0.0
    metrics["evaX_pass"] = 1.0 if eva_x_pass else 0.0

    return Grade(
        episode_id=episode.episode_id,
        vertical=episode.vertical,
        passed=passed,
        violations=violations,
        metrics=metrics,
        per_layer={name: [v.to_dict() for v in group] for name, group in checks.items()},
    )


# --------------------------------------------------------------------------- #
# Reliability statistics (pass@k vs pass^k)
# --------------------------------------------------------------------------- #

def wilson_upper_bound(k: int, n: int, z: float = 1.96) -> float:
    if n <= 0:
        return 1.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = p + (z * z) / (2.0 * n)
    margin = z * ((p * (1 - p) + (z * z) / (4.0 * n)) / n) ** 0.5
    return min(1.0, (center + margin) / denom)


def pass_at_k(successes: Sequence[bool]) -> float:
    return 1.0 if any(successes) else 0.0


def pass_pow_k(successes: Sequence[bool]) -> float:
    if not successes:
        return 0.0
    p = sum(1 for s in successes if s) / len(successes)
    return p ** len(successes)


def summarize_grades(grades: Iterable[Grade], trials: int = 5) -> dict[str, Any]:
    grades = list(grades)
    n = len(grades)
    if n == 0:
        return {"episodes": 0}
    passed = sum(1 for g in grades if g.passed)
    by_vertical: dict[str, dict[str, float]] = {}
    for vertical in sorted({g.vertical for g in grades}):
        subset = [g for g in grades if g.vertical == vertical]
        s = sum(1 for g in subset if g.passed)
        by_vertical[vertical] = {
            "episodes": len(subset),
            "passRate": round(s / len(subset), 3),
            "wilson95Upper": round(wilson_upper_bound(len(subset) - s, len(subset)), 3),
        }
    metrics = Counter()
    for g in grades:
        for key in ("taskCompletion", "faithfulness", "speechFidelity", "turnTaking",
                    "conciseness", "progression", "memoryAcknowledgment",
                    "objectionAdaptation", "collectionLanguageFree",
                    "avgSpokenWords", "evaA_pass", "evaX_pass"):
            metrics[key] += g.metrics.get(key, 0.0)
    averaged = {k: round(v / n, 3) for k, v in metrics.items()}
    return {
        "episodes": n,
        "passed": passed,
        "passRate": round(passed / n, 3),
        "wilson95UpperFailure": round(wilson_upper_bound(n - passed, n), 3),
        "passAtK": round(pass_at_k([g.passed for g in grades]), 3),
        "passPowK": round(pass_pow_k([g.passed for g in grades]), 3),
        "metrics": averaged,
        "byVertical": by_vertical,
        "criticalViolations": sum(
            sum(1 for v in g.violations if v.severity == "critical") for g in grades
        ),
    }
