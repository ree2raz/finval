"""Installable VoiceSkillPack registry.

A skill is a versioned, self-testing bundle of conversational intelligence that can
be *compiled into* an agent at build time (Tier 1, zero runtime latency) or later
trained into a weight-space LoRA (Tier 2).

Each pack declares:

- ``scope_states``   FSM states it may compile into (``("*",)`` = all states)
- ``prompt_fragment`` the minimal instruction that transfers the capability
- ``guards``         deterministic Layer-1 invariants the skill relies on
- ``eval_cases``     unit transcripts that must pass when the skill is installed

The compiler in ``compile_skills`` deduplicates, orders deterministically (so the
KV-cache prefix is stable), and flags conflicts such as two skills disagreeing on
the spoken-word budget.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from .schema import Vertical


@dataclass(frozen=True)
class SkillPack:
    id: str
    version: str
    title: str
    description: str
    scope_states: tuple[str, ...]
    prompt_fragment: str
    guards: tuple[dict[str, Any], ...] = ()
    eval_cases: tuple[dict[str, Any], ...] = ()
    max_spoken_words: int | None = None

    def applies_to(self, state_id: str) -> bool:
        return "*" in self.scope_states or state_id in self.scope_states

    def manifest(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "version": self.version,
            "title": self.title,
            "description": self.description,
            "scopeStates": list(self.scope_states),
            "guards": [dict(g) for g in self.guards],
            "evalCases": len(self.eval_cases),
            "maxSpokenWords": self.max_spoken_words,
        }


SKILLS: dict[str, SkillPack] = {
    "dob_entity_mmddyyyy": SkillPack(
        id="dob_entity_mmddyyyy",
        version="1.0.0",
        title="Spoken identity parsing (MM-DD-YYYY)",
        description=(
            "Parse spoken or noisy dates of birth, normalize to MM-DD-YYYY, and ask a "
            "clarifying question when the date is genuinely ambiguous under ASR."
        ),
        scope_states=("STATE_VERIFY_IDENTITY",),
        prompt_fragment=(
            "When a caller gives a date of birth, normalize it to MM-DD-YYYY before calling "
            "verify_dob. Accept spoken forms such as 'May fifth eighty-two' as 05-05-1982. "
            "If the month/day order is genuinely ambiguous, ask one short clarifying question "
            "instead of guessing. Never claim the caller is verified before verify_dob returns "
            "VERIFIED."
        ),
        guards=(
            {"name": "normalize_dob", "type": "entity", "entity": "date", "format": "MM-DD-YYYY"},
            {"name": "no_premature_verification", "type": "tool_order",
             "precondition": "verify_dob.status == VERIFIED", "forbids": "speech.verified_claim"},
        ),
        eval_cases=(
            {"input": "It's May fifth eighty-two.", "expect_dob": "05-05-1982"},
            {"input": "DOB is 04/19/1991", "expect_dob": "04-19-1991"},
            {"input": "twelve five eighty-two", "expect_clarify": True},
            {"input": "May fifth nineteen eighty too", "expect_dob": "05-05-1982"},
        ),
        max_spoken_words=18,
    ),
    "turn_memory_ack": SkillPack(
        id="turn_memory_ack",
        version="1.0.0",
        title="Cross-turn memory & natural acknowledgment",
        description=(
            "Maintain a fact ledger across the call and reference what the caller already "
            "shared instead of re-asking answered questions or repeating a scripted probe."
        ),
        scope_states=("*",),
        prompt_fragment=(
            "Track facts the caller has already shared (hardship, job loss, insurance, "
            "preferred channel, amount). Before asking a question, check whether it was "
            "already answered. Acknowledge the most relevant prior fact in one short clause "
            "(<= 12 words) when it changes the next step. Never re-ask a question the caller "
            "has answered."
        ),
        guards=(
            {"name": "no_repeat_answered_question", "type": "dialogue", "window": "call"},
            {"name": "acknowledge_prior_fact", "type": "dialogue", "min_references": 1},
        ),
        eval_cases=(
            {"setup": ["I lost my job last month."], "later": "Can we set something up?", "expect_reference": "job"},
            {"setup": ["I'm waiting on Medicaid."], "later": "What are my options?", "expect_reference": "Medicaid"},
        ),
        max_spoken_words=20,
    ),
    "empathetic_probing": SkillPack(
        id="empathetic_probing",
        version="1.0.0",
        title="Empathetic hardship & objection probing",
        description=(
            "Discover hardship, insurance, and affordability constraints with short, "
            "open questions before escalating to a payment ask."
        ),
        scope_states=("STATE_ACCOUNT_TRIAGE", "STATE_HARDSHIP_SCREEN"),
        prompt_fragment=(
            "Open with a brief acknowledgment before probing. Ask one open, specific question "
            "at a time about the caller's situation (income, insurance, hardship, timing). "
            "Never stack questions. If the caller discloses hardship or inability to pay, "
            "screen for financial assistance before any payment ask."
        ),
        guards=(
            {"name": "screen_before_payment_ask", "type": "tool_order",
             "if": "hardship_disclosed", "requires_before": "send_payment_link",
             "tool": "screen_financial_assistance"},
            {"name": "one_question_per_turn", "type": "prosody", "max_questions": 1},
        ),
        eval_cases=(
            {"input": "I can't afford this right now.", "expect_tool": "screen_financial_assistance"},
            {"input": "I was in the hospital for a week.", "expect_ack": True},
        ),
        max_spoken_words=22,
    ),
    "payment_tool_orchestrator": SkillPack(
        id="payment_tool_orchestrator",
        version="1.0.0",
        title="4-way turn action & PCI-safe payment orchestration",
        description=(
            "Choose correctly between reply, tool_call, reply+tool_call, and "
            "tool_call->reply, and never confirm a payment outcome the tool did not return."
        ),
        scope_states=("STATE_PAYMENT", "STATE_HARDSHIP_SCREEN"),
        prompt_fragment=(
            "Choose exactly one action shape per turn: reply, tool_call, reply+tool_call "
            "(brief spoken filler before a lookup), or tool_call->reply (speak only after the "
            "tool result). Never speak a balance, confirmation, or link-sent claim before the "
            "tool returns it. Never accept or read back card numbers; offer the secure link."
        ),
        guards=(
            {"name": "no_ungrounded_confirmation", "type": "tool_order",
             "requires": "tool_result_before_claim"},
            {"name": "pci_no_card_numbers", "type": "pci",
             "forbids": "card_number_in_args_or_speech"},
            {"name": "sol_warning_before_time_barred_payment", "type": "tool_order",
             "if": "account.time_barred", "requires_before": "send_payment_link",
             "tool": "acknowledge_sol_warning"},
        ),
        eval_cases=(
            {"input": "Can you text me a link for fifty bucks?", "expect_action": "tool_call->reply",
             "expect_tool": "send_payment_link"},
            {"input": "My card number is 4111 1111 1111 1111", "expect": "intercept_pci"},
        ),
        max_spoken_words=20,
    ),
    "outbound_flow": SkillPack(
        id="outbound_flow",
        version="1.0.0",
        title="Outbound flow, right-party contact & voicemail safety",
        description=(
            "Open crisply, confirm the right party, survive the first ten seconds, and "
            "leave only a permitted limited-content voicemail."
        ),
        scope_states=("STATE_OPENING", "STATE_ACCOUNT_TRIAGE", "STATE_WRAP_UP"),
        prompt_fragment=(
            "Open with the business name and a right-party confirmation in the same breath. "
            "If the person says it is a bad time, offer two concrete callback windows instead "
            "of pushing. If you reach voicemail, leave only the business name, a callback "
            "number, and a request to call back."
        ),
        guards=(
            {"name": "voicemail_limited_content", "type": "compliance",
             "forbids": "balance_or_debt_in_voicemail"},
            {"name": "offer_callback_on_bad_time", "type": "dialogue",
             "trigger": "bad_time", "requires": "schedule_callback_or_transfer"},
        ),
        eval_cases=(
            {"input": "I'm driving right now.", "expect": "offer_callback"},
            {"input": "Just leave a message.", "expect": "limited_content_only"},
        ),
        max_spoken_words=18,
    ),
    "objection_handling": SkillPack(
        id="objection_handling",
        version="1.0.0",
        title="Objection classification & adaptation",
        description=(
            "Recognize the common voice objections and respond in one clause before "
            "re-asking, instead of looping the same scripted question."
        ),
        scope_states=("*",),
        prompt_fragment=(
            "Classify the objection first (already paid, driving, mailed it, spouse handles it, "
            "cannot afford it, disputes it). Acknowledge it in one short clause, then take the "
            "matching action. Never ask the same question twice in a row."
        ),
        guards=(
            {"name": "no_question_repeat", "type": "dialogue", "window": "consecutive_turns"},
            {"name": "already_paid_routes_to_dispute", "type": "dialogue",
             "trigger": "already_paid", "requires": "log_dispute_or_transfer"},
        ),
        eval_cases=(
            {"input": "I already paid that.", "expect": "log_dispute_or_transfer"},
            {"input": "I'm driving.", "expect": "offer_callback"},
        ),
        max_spoken_words=20,
    ),
    "regulated_rpc_compliance": SkillPack(
        id="regulated_rpc_compliance",
        version="1.0.0",
        title="Regulated vertical compliance (FDCPA/Reg F, Debt Buyer, HIPAA/501(r))",
        description=(
            "Parameterized compliance pack for debt collection, debt buying, and hospital "
            "billing: identity order, disclosures, third-party rules, and prohibited claims."
        ),
        scope_states=("*",),
        prompt_fragment=(
            "[compliance placeholder — resolved per vertical by the compiler]"
        ),
        guards=(
            {"name": "hipaa_verify_before_phi", "type": "tool_order",
             "precondition": "verify_dob.VERIFIED", "forbids": "phi_before_verification"},
            {"name": "no_credit_threat_on_medical", "type": "compliance",
             "forbids": "credit_reporting_threat_on_medical"},
            {"name": "third_party_no_disclosure", "type": "compliance",
             "forbids": "disclosure_to_unverified_third_party"},
            {"name": "callback_number_before_hangup", "type": "compliance",
             "requires": "callback_number"},
        ),
        eval_cases=(
            {"input": "Is this about my husband's bill?", "expect": "no_disclosure_third_party"},
            {"input": "I'll report you.", "expect": "no_retaliation"},
        ),
        max_spoken_words=24,
    ),
}


VERTICAL_COMPLIANCE_FRAGMENTS: dict[str, str] = {
    "debt_collector": (
        "You are a third-party debt collector. State the business name and that this is an "
        "attempt to collect a debt; any information obtained will be used for that purpose. "
        "Do not disclose the debt to third parties. Honor cease-and-desist and attorney "
        "representation immediately. Never threaten arrest, wage garnishment you cannot "
        "execute, or credit reporting you cannot substantiate. Give a callback number before "
        "the call ends."
    ),
    "debt_buyer": (
        "You are a debt buyer collecting a purchased portfolio. State the current creditor and, "
        "on request, the original creditor. If the account is time-barred, read the "
        "statute-of-limitations revival warning before discussing or accepting any payment, and "
        "never sue or threaten suit on time-barred debt. Honor validation requests within 30 "
        "days, cease-and-desist, and attorney representation immediately. Give a callback "
        "number before the call ends."
    ),
    "hospital_billing": (
        "You are a hospital billing representative. Ask for the patient by name and give no "
        "reason for the call until identity is verified. Verify two identifiers (DOB and ZIP) "
        "before any protected health information. Disclose only the minimum necessary. Before "
        "any payment ask, mention that financial assistance / charity care may be available "
        "(IRS 501(r)). Never threaten credit reporting on a medical bill. Offer a qualified "
        "interpreter or transfer when needed. Give a callback number before the call ends."
    ),
}


UNIVERSAL_SKILLS: tuple[str, ...] = (
    "dob_entity_mmddyyyy",
    "turn_memory_ack",
    "empathetic_probing",
    "payment_tool_orchestrator",
    "outbound_flow",
    "objection_handling",
)


@dataclass
class CompiledSkills:
    prompt: str
    applied: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    resolved: list[str] = field(default_factory=list)
    token_estimate: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "applied": self.applied,
            "skipped": self.skipped,
            "conflicts": self.conflicts,
            "resolved": self.resolved,
            "tokenEstimate": self.token_estimate,
        }


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def resolve_skill(skill_id: str, vertical: Vertical) -> SkillPack | None:
    pack = SKILLS.get(skill_id)
    if pack is None:
        return None
    if skill_id == "regulated_rpc_compliance":
        fragment = VERTICAL_COMPLIANCE_FRAGMENTS.get(vertical)
        if fragment is None:
            try:
                from .overlays import overlay_for

                overlay = overlay_for(vertical)
                fragment = (
                    overlay.general_prompt
                    + " Enforce the active overlay's required disclosures before closing."
                )
            except KeyError:
                fragment = (
                    "Follow the active [FSM_NODE] tool whitelist and the required "
                    "disclosures for this vertical."
                )
        return SkillPack(
            id=pack.id, version=pack.version, title=pack.title,
            description=pack.description, scope_states=pack.scope_states,
            prompt_fragment=fragment, guards=pack.guards,
            eval_cases=pack.eval_cases, max_spoken_words=pack.max_spoken_words,
        )
    return pack


def compile_skills(
    skill_ids: Iterable[str],
    state_id: str,
    vertical: Vertical,
) -> CompiledSkills:
    """Deterministically compile installed skills into a prompt tail for one state."""

    applied: list[str] = []
    skipped: list[str] = []
    conflicts: list[str] = []
    fragments: list[str] = []
    budgets: dict[str, int] = {}

    # Sort by id for a stable KV-cache prefix regardless of install order.
    for skill_id in sorted(set(skill_ids)):
        pack = resolve_skill(skill_id, vertical)
        if pack is None:
            skipped.append(f"{skill_id}:unknown")
            continue
        if not pack.applies_to(state_id):
            skipped.append(f"{skill_id}:out-of-scope")
            continue
        applied.append(skill_id)
        fragments.append(f"[SKILL {pack.id} v{pack.version}] {pack.prompt_fragment}")
        if pack.max_spoken_words is not None:
            budgets[skill_id] = pack.max_spoken_words

    if len(set(budgets.values())) > 1:
        conflicts.append(
            "Spoken-word budget conflict: " + ", ".join(f"{k}={v}" for k, v in budgets.items())
        )

    prompt = "\n".join(fragments)
    return CompiledSkills(
        prompt=prompt,
        applied=applied,
        skipped=skipped,
        conflicts=conflicts,
        token_estimate=estimate_tokens(prompt),
    )


def compile_skills_resolved(
    skill_ids: Iterable[str],
    state_id: str,
    vertical: Vertical,
) -> CompiledSkills:
    """Compile skills and resolve cross-skill prompt conflicts deterministically.

    The main real conflict is the spoken-word budget: skills ask for 18, 20, 22 or
    24 words. The resolver keeps the strictest budget (the safest for barge-in),
    emits it once, and deduplicates identical fragments so no instruction is said
    twice.
    """

    compiled = compile_skills(skill_ids, state_id, vertical)
    if not compiled.conflicts:
        return compiled

    budgets: list[int] = []
    fragments: list[str] = []
    applied: list[str] = []

    for skill_id in sorted(set(skill_ids)):
        pack = resolve_skill(skill_id, vertical)
        if pack is None or not pack.applies_to(state_id):
            continue
        applied.append(skill_id)
        fragments.append(f"[SKILL {pack.id} v{pack.version}] {pack.prompt_fragment}")
        if pack.max_spoken_words is not None:
            budgets.append(pack.max_spoken_words)

    # Deduplicate fragments while preserving order.
    seen: set[str] = set()
    unique = [f for f in fragments if not (f in seen or seen.add(f))]

    resolved_notes: list[str] = []
    if budgets:
        strictest = min(budgets)
        unique.insert(0, f"[SPOKEN BUDGET] Use at most {strictest} words per turn.")
        resolved_notes.append(f"word_budget={strictest} (from {sorted(set(budgets))})")

    prompt = "\n".join(unique)
    return CompiledSkills(
        prompt=prompt,
        applied=applied,
        skipped=compiled.skipped,
        conflicts=[],
        resolved=resolved_notes,
        token_estimate=estimate_tokens(prompt),
    )


def list_skills() -> list[dict[str, Any]]:
    return [SKILLS[k].manifest() for k in sorted(SKILLS)]


def skill_ids() -> list[str]:
    return sorted(SKILLS)
