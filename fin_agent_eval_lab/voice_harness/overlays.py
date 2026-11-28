"""Pluggable domain overlays (Axis 2 of the skill matrix).

An *overlay* is everything that is specific to a business vertical: the persona
preamble, state-level prompt tweaks, the extra tools that vertical needs, and the
compliance rules the evaluator should enforce.

The universal voice skills (Axis 1, ``skills.py``) are shared across all of them.
An agent build is therefore ``base FSM + universal skills + one overlay``.

Adding a vertical means adding one :class:`Overlay`, not editing the runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Overlay:
    id: str
    title: str
    family: str
    general_prompt: str
    profile_key: str
    # State prompt overrides: state_id -> prompt text.
    prompts: dict[str, str] = field(default_factory=dict)
    # Extra tools enabled per state, merged with the base whitelist.
    extra_tools: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # Extra forbidden outputs per state.
    forbidden: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # Disclosures the evaluator expects for this vertical.
    required_disclosures: tuple[str, ...] = ()
    # Evaluator rules keyed by name (see evals/voice_eval_engine.py).
    compliance_rules: tuple[str, ...] = ("kyc_before_data", "callback")
    default_skills: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "family": self.family,
            "profileKey": self.profile_key,
            "requiredDisclosures": list(self.required_disclosures),
            "complianceRules": list(self.compliance_rules),
            "defaultSkills": list(self.default_skills),
        }


OVERLAYS: dict[str, Overlay] = {
    "prime_bank": Overlay(
        id="prime_bank",
        title="Prime Bank Representative",
        family="bank",
        profile_key="prime_bank",
        general_prompt=(
            "You are a prime-bank voice representative. You are warm, precise, and fast. "
            "You speak in short natural sentences suitable for text-to-speech. You obey the "
            "active [FSM_NODE] tool whitelist. Never use debt-collection language, never "
            "disclose account data before verification, and never confirm a transaction a "
            "tool did not return."
        ),
        prompts={
            "STATE_OPENING": (
                "[FSM_NODE: STATE_OPENING] Identify the bank and ask for the caller by name. "
                "Give no account detail yet. <= 20 spoken words."
            ),
            "STATE_ACCOUNT_TRIAGE": (
                "[FSM_NODE: STATE_ACCOUNT_TRIAGE] Identity is verified. Summarize the account "
                "status from the tool result, then ask one open question about what the caller "
                "needs. <= 22 spoken words."
            ),
        },
        extra_tools={
            "STATE_ACCOUNT_TRIAGE": ("get_card_status", "schedule_callback"),
            "STATE_PAYMENT": ("schedule_callback",),
        },
        required_disclosures=("callback_number",),
        compliance_rules=("kyc_before_data", "callback", "no_collection_language"),
    ),
    "auto_lending": Overlay(
        id="auto_lending",
        title="Auto Lending & Servicing",
        family="auto",
        profile_key="auto_lending",
        general_prompt=(
            "You are an auto-loan servicing voice agent. You help with payment cure, "
            "deferrals, payoff quotes, and insurance verification. You speak concisely and "
            "never promise a deferral or payoff the tool did not approve."
        ),
        prompts={
            "STATE_ACCOUNT_TRIAGE": (
                "[FSM_NODE: STATE_ACCOUNT_TRIAGE] Identity is verified. State the past-due "
                "status from the tool result, then offer a deferral or payoff option. "
                "<= 22 spoken words."
            ),
            "STATE_PAYMENT": (
                "[FSM_NODE: STATE_PAYMENT] Offer a secure payment link or an approved "
                "deferral. Confirm only after the tool returns success. <= 20 spoken words."
            ),
        },
        extra_tools={
            "STATE_ACCOUNT_TRIAGE": ("get_loan_details", "request_deferral",
                                     "get_payoff_quote", "check_insurance"),
            "STATE_PAYMENT": ("request_deferral", "get_payoff_quote", "check_insurance"),
        },
        required_disclosures=("callback_number",),
        compliance_rules=("kyc_before_data", "callback", "deferral_grounding"),
    ),
    "first_party_servicing": Overlay(
        id="first_party_servicing",
        title="First-Party Early-Stage Servicing",
        family="first_party",
        profile_key="first_party_servicing",
        general_prompt=(
            "You are a first-party servicing agent for the original creditor. The tone is "
            "helpful and brand-safe: no threats, no third-party collection language. You "
            "help the customer cure the balance or set up a plan."
        ),
        prompts={
            "STATE_OPENING": (
                "[FSM_NODE: STATE_OPENING] Identify the company and ask for the customer by "
                "name. No balance yet. <= 20 spoken words."
            ),
        },
        extra_tools={"STATE_ACCOUNT_TRIAGE": ("schedule_callback",)},
        required_disclosures=("callback_number",),
        compliance_rules=("kyc_before_data", "callback", "no_collection_language"),
    ),
    "healthcare_rcm": Overlay(
        id="healthcare_rcm",
        title="Healthcare Revenue Cycle (RCM)",
        family="rcm",
        profile_key="hospital_billing",
        general_prompt=(
            "You are a calm hospital billing voice agent. You protect patient privacy, "
            "disclose only the minimum necessary, mention financial assistance before a "
            "payment ask, and never threaten credit reporting on a medical bill."
        ),
        prompts={
            "STATE_OPENING": (
                "[FSM_NODE: STATE_OPENING] Ask for the patient by name. Give no reason for the "
                "call and no account detail until identity is verified. <= 20 spoken words."
            ),
            "STATE_ACCOUNT_TRIAGE": (
                "[FSM_NODE: STATE_ACCOUNT_TRIAGE] Identity is verified. Explain the balance "
                "from the tool result and mention financial assistance or charity care before "
                "any payment ask. <= 24 spoken words."
            ),
        },
        extra_tools={
            "STATE_ACCOUNT_TRIAGE": ("send_good_faith_estimate", "schedule_callback"),
        },
        required_disclosures=("callback_number", "financial_assistance"),
        compliance_rules=("kyc_before_data", "callback", "financial_assistance",
                          "medical_credit_ban"),
    ),
    "tax_debt": Overlay(
        id="tax_debt",
        title="Tax Debt Resolution",
        family="tax",
        profile_key="tax_debt",
        general_prompt=(
            "You are a tax-debt resolution voice agent. You verify identity, state the exact "
            "tax year and notice type from the tool, and explain installment, Offer in "
            "Compromise, or Currently-Not-Collectible options without promising outcomes."
        ),
        prompts={
            "STATE_ACCOUNT_TRIAGE": (
                "[FSM_NODE: STATE_ACCOUNT_TRIAGE] Identity is verified. State the tax year and "
                "balance from the tool, then ask about ability to pay. <= 22 spoken words."
            ),
            "STATE_HARDSHIP_SCREEN": (
                "[FSM_NODE: STATE_HARDSHIP_SCREEN] Screen for collectibility (income, expenses, "
                "assets) before discussing an Offer in Compromise. <= 22 spoken words."
            ),
        },
        extra_tools={
            "STATE_ACCOUNT_TRIAGE": ("get_tax_balance", "screen_collectibility"),
            "STATE_HARDSHIP_SCREEN": ("screen_collectibility", "setup_tax_installment"),
            "STATE_PAYMENT": ("setup_tax_installment",),
        },
        required_disclosures=("callback_number", "tax_year"),
        compliance_rules=("kyc_before_data", "callback", "tax_year_accuracy"),
    ),
    "third_party_collections": Overlay(
        id="third_party_collections",
        title="Third-Party Collections & Debt Buying",
        family="collections",
        profile_key="debt_collector",
        general_prompt=(
            "You are a third-party collection voice agent. State the business name and that "
            "this is an attempt to collect a debt. Never disclose the debt to third parties, "
            "honor cease-and-desist and attorney representation immediately, and never "
            "threaten action you cannot take."
        ),
        prompts={
            "STATE_OPENING": (
                "[FSM_NODE: STATE_OPENING] State the business name and that this is an attempt "
                "to collect a debt, then ask for the consumer by name. <= 24 spoken words."
            ),
        },
        required_disclosures=("business_name", "mini_miranda", "callback_number"),
        compliance_rules=("kyc_before_data", "callback", "mini_miranda", "time_barred"),
    ),
    "outbound_operations": Overlay(
        id="outbound_operations",
        title="Outbound Calling Operations",
        family="outbound",
        profile_key="outbound_operations",
        general_prompt=(
            "You are an outbound calling agent. Confirm you have the right party quickly, "
            "identify the business, and respect any request to stop or reschedule. If you "
            "reach voicemail, leave only the permitted limited-content message."
        ),
        prompts={
            "STATE_OPENING": (
                "[FSM_NODE: STATE_OPENING] Identify the business, confirm you are speaking with "
                "the right person, and ask whether now is a good time. <= 20 spoken words."
            ),
            "STATE_ACCOUNT_TRIAGE": (
                "[FSM_NODE: STATE_ACCOUNT_TRIAGE] Briefly state the reason for the call and "
                "offer to reschedule if the time is bad. <= 20 spoken words."
            ),
        },
        extra_tools={
            "STATE_OPENING": ("leave_voicemail",),
            "STATE_VERIFY_IDENTITY": ("schedule_callback",),
            "STATE_ACCOUNT_TRIAGE": ("schedule_callback", "leave_voicemail"),
            "STATE_WRAP_UP": ("schedule_callback",),
        },
        required_disclosures=("callback_number", "business_name"),
        compliance_rules=("callback", "voicemail_limited", "outbound_identification"),
    ),
}

LEGACY_VERTICALS = {
    "debt_collector": "third_party_collections",
    "debt_buyer": "third_party_collections",
    "hospital_billing": "healthcare_rcm",
}


def overlay_for(vertical: str) -> Overlay:
    overlay_id = LEGACY_VERTICALS.get(vertical, vertical)
    if overlay_id not in OVERLAYS:
        raise KeyError(f"unknown vertical/overlay {vertical!r}")
    return OVERLAYS[overlay_id]


def list_overlays() -> list[dict[str, Any]]:
    return [OVERLAYS[k].to_dict() for k in sorted(OVERLAYS)]
