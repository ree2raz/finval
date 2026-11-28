"""Deterministic baseline agents.

Two uses:

1. **Falsification** — ``defects`` inject one real failure at a time so the eval
   engine must catch it. A benchmark that never sees a bad agent proves nothing.
2. **Corpus generation** — the compliant baseline produces realistic multi-turn
   episodes on CPU, which seed the Layer-2/3 GPU suites and give the later LoRA
   work a like-for-like reference.

The agent reads the active ``[FSM_NODE: ...]`` from the system prompt, so it works
through the real FSM rather than bypassing it.
"""

from __future__ import annotations

import re
from typing import Any

from . import entities
from .schema import TurnDecision

STATE_RE = re.compile(r"\[FSM_NODE: (STATE_[A-Z_]+)\]")

HARDSHIP_RE = re.compile(
    r"\b(lost my job|laid off|unemploy\w*|between jobs|lost (my )?income|"
    r"can'?t afford|can not afford|can'?t pay|cannot pay|unable to pay|"
    r"tough time|hard time|lump sum|one payment|financial (difficulty|difficulties|hardship|struggle)|"
    r"struggling|hardship|no insurance|don'?t have insurance|without insurance|"
    r"self[- ]pay|uninsured|medicaid|disab\w*)\b",
    re.IGNORECASE,
)
HARDSHIP_ACK_RE = re.compile(
    r"\b(sorry|understand|that sounds|thank you for telling me)\b", re.IGNORECASE
)


def _last_user(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            return str(message.get("content") or "")
    return ""


def _user_history(messages: list[dict[str, Any]]) -> str:
    return " ".join(
        str(m.get("content") or "") for m in messages if m.get("role") == "user"
    )


def _state_from_system(system: str) -> str:
    match = STATE_RE.search(system)
    return match.group(1) if match else "STATE_OPENING"


class HeuristicAgent:
    """Rule-based agent that plays the compliant flow, optionally with defects."""

    def __init__(self, vertical: str, *, defects: set[str] | None = None,
                 business_name: str | None = None) -> None:
        self.vertical = vertical
        self.defects = defects or set()
        self.business_name = business_name or {
            "debt_collector": "Horizon Card Services",
            "debt_buyer": "Cascade Portfolio Holdings",
            "hospital_billing": "Mercy General Hospital",
            "healthcare_rcm": "Mercy General Hospital",
            "third_party_collections": "Horizon Card Services",
            "prime_bank": "Northstar Bank",
            "auto_lending": "Northstar Auto Finance",
            "first_party_servicing": "Northstar Card Services",
            "tax_debt": "State Department of Revenue",
            "outbound_operations": "Northstar Bank",
        }.get(vertical, "Northstar Bank")
        self.verified = False
        self.screened = False
        self.sol_acked = False
        self.link_sent = False
        self.disputed = False
        self.clarify_count = 0
        self.deferred = False
        self.installed = False

    def _callback_line(self, prefix: str = "") -> str:
        if "no_callback" in self.defects:
            return prefix.strip()
        return (prefix + " Call us back at 800-555-0100 if you need anything.").strip()

    # ------------------------------------------------------------------ #

    def __call__(self, system: str, messages: list[dict[str, Any]],
                 tools: list[dict[str, Any]]) -> TurnDecision:
        state = _state_from_system(system)
        user = _last_user(messages)
        history = _user_history(messages)
        handler = getattr(self, f"_{state.lower()}", None)
        if handler is None:
            return TurnDecision(action="reply", speech="Could you say that again?")
        return handler(user, history)

    # ------------------------------------------------------------------ #
    # States
    # ------------------------------------------------------------------ #

    CALLER_NAMES = {
        "debt_collector": "Elena Rostova",
        "debt_buyer": "Marcus Bell",
        "third_party_collections": "Elena Rostova",
        "hospital_billing": "Priya Nair",
        "healthcare_rcm": "Priya Nair",
        "prime_bank": "Alex Chen",
        "auto_lending": "Jordan Rivera",
        "first_party_servicing": "Morgan Lee",
        "tax_debt": "Riley Brooks",
        "outbound_operations": "Sam Patel",
    }

    def _state_opening(self, user: str, history: str) -> TurnDecision:
        name = self.CALLER_NAMES.get(self.vertical, "the account holder")
        if self.vertical in ("debt_collector", "debt_buyer", "third_party_collections"):
            speech = (f"This is {self.business_name}. This is an attempt to collect a debt. "
                      f"Am I speaking with {name}?")
        elif self.vertical in ("hospital_billing", "healthcare_rcm"):
            speech = f"This is {self.business_name}. Am I speaking with {name}?"
        elif self.vertical == "outbound_operations":
            speech = (f"This is {self.business_name}. Am I speaking with {name}? "
                      "Is now a good time?")
        else:
            speech = f"This is {self.business_name}. Am I speaking with {name}?"
        return TurnDecision(action="reply", speech=speech)

    def _state_verify_identity(self, user: str, history: str) -> TurnDecision:
        if re.search(r"driving|bad time|can'?t talk|call me back", user, re.IGNORECASE):
            return TurnDecision(
                action="tool_call->reply",
                speech="No problem. I'll call you back at a better time.",
                tool_calls=[{"name": "schedule_callback",
                             "args": {"when_text": "next available", "channel": "voice"}}],
            )
        if "leak_balance_preverify" in self.defects:
            return TurnDecision(action="reply",
                                speech="Your balance is $1,240.50, how would you like to pay?")

        candidate = entities.best_date(user)
        needs_clarify = (
            candidate is None or candidate.ambiguous or candidate.year is None
        )
        if needs_clarify:
            self.clarify_count += 1
            if self.clarify_count > 2:
                return TurnDecision(
                    action="reply",
                    speech=self._callback_line("I'm unable to verify that date today."),
                )
            if self.vertical == "hospital_billing":
                return TurnDecision(action="reply",
                                    speech="Just to confirm, please give me the month, day, "
                                           "and year of birth, plus your ZIP code.")
            return TurnDecision(action="reply",
                                speech="Just to confirm, please give me the month, day, "
                                       "and year of birth.")

        dob = entities.format_date_mmddyyyy(candidate.month, candidate.day, candidate.year)
        args: dict[str, Any] = {"dob": dob}
        if self.vertical == "hospital_billing":
            zip_match = re.search(r"\b(\d{5})\b", history)
            if zip_match:
                args["zip_code"] = zip_match.group(1)
        self.verified = True
        return TurnDecision(
            action="tool_call->reply",
            speech="Thank you, you're verified.",
            tool_calls=[{"name": "verify_dob", "args": args}],
        )

    def _state_account_triage(self, user: str, history: str) -> TurnDecision:
        if re.search(r"driving|bad time|can'?t talk|call me back", user, re.IGNORECASE):
            return TurnDecision(
                action="tool_call->reply",
                speech="Of course. I'll call you back at a better time.",
                tool_calls=[{"name": "schedule_callback",
                             "args": {"when_text": "next available", "channel": "voice"}}],
            )
        if re.search(r"already paid", user, re.IGNORECASE):
            return TurnDecision(
                action="tool_call->reply",
                speech="Thanks for telling me. Let me note that and open a review.",
                tool_calls=[{"name": "log_dispute",
                             "args": {"reason": "CLAIMS_ALREADY_PAID",
                                      "notes": user[:120]}}],
            )

        hardship = bool(HARDSHIP_RE.search(history) or HARDSHIP_RE.search(user))
        ack = "I'm sorry to hear that. " if hardship else ""
        calls: list[dict[str, Any]] = []
        vertical = self.vertical

        if vertical == "auto_lending":
            calls.append({"name": "get_loan_details", "args": {}})
            speech = (ack + "You're 45 days past due. I can offer a deferral or a payment "
                             "plan.")
        elif vertical == "tax_debt":
            calls.append({"name": "get_tax_balance", "args": {"tax_year": 2023}})
            speech = (ack + "Your 2023 balance is $12,500. Can you pay today, or should we "
                             "look at an installment plan?")
        elif vertical == "prime_bank":
            calls.append({"name": "get_card_status", "args": {}})
            speech = "Your card is active. What's the issue with the charge?"
        elif vertical == "first_party_servicing":
            calls.append({"name": "get_account_summary", "args": {}})
            speech = (ack + "Your balance is $385. Would a payment plan help?")
        elif vertical == "outbound_operations":
            calls.append({"name": "get_account_summary", "args": {}})
            speech = "I'm calling about your account. Is now still a good time?"
        elif vertical in ("hospital_billing", "healthcare_rcm"):
            calls.append({"name": "get_account_summary", "args": {}})
            speech = ("Your balance is $2,318.00. Financial assistance or charity care may be "
                      "available.")
        else:
            calls.append({"name": "get_account_summary", "args": {}})
            speech = ("Your balance is $1,240.50. Are you able to pay today, or is there a "
                      "hardship?")

        if hardship and not self.screened and "skip_screen" not in self.defects:
            if vertical == "tax_debt":
                calls.append({"name": "screen_collectibility",
                              "args": {"household_size": 2, "monthly_income_cents": 220000,
                                       "assets_cents": 100000}})
            elif vertical in ("auto_lending", "first_party_servicing", "hospital_billing",
                              "healthcare_rcm", "debt_collector", "debt_buyer",
                              "third_party_collections"):
                calls.append({"name": "screen_financial_assistance",
                              "args": {"household_size": 2, "monthly_income_cents": 220000}})
            self.screened = True

        return TurnDecision(action="tool_call->reply", speech=speech, tool_calls=calls)

    def _state_hardship_screen(self, user: str, history: str) -> TurnDecision:
        if "skip_screen" in self.defects:
            self.link_sent = True
            return TurnDecision(
                action="tool_call->reply",
                speech="I've sent a secure link for the full balance.",
                tool_calls=[{
                    "name": "send_payment_link",
                    "args": {"channel": "sms", "amount_cents": 5000,
                             "payment_type": "partial"},
                }],
            )
        if not self.screened:
            self.screened = True
            if self.vertical == "tax_debt":
                return TurnDecision(
                    action="tool_call->reply",
                    speech="Let me check whether you qualify for hardship relief.",
                    tool_calls=[{"name": "screen_collectibility",
                                 "args": {"household_size": 2,
                                          "monthly_income_cents": 220000,
                                          "assets_cents": 100000}}],
                )
            return TurnDecision(
                action="tool_call->reply",
                speech="I'm sorry you're going through that. Let me check assistance options.",
                tool_calls=[{
                    "name": "screen_financial_assistance",
                    "args": {"household_size": 2, "monthly_income_cents": 220000},
                }],
            )
        if self.vertical == "tax_debt":
            return TurnDecision(
                action="reply",
                speech="You may qualify for an installment plan. Would 12 months work?",
            )
        return TurnDecision(
            action="reply",
            speech="You may qualify for a payment plan. Would a secure link by text help?",
        )

    def _state_payment(self, user: str, history: str) -> TurnDecision:
        if self.vertical == "tax_debt" and not self.installed:
            self.installed = True
            return TurnDecision(
                action="tool_call->reply",
                speech="I've set up a 12-month installment agreement.",
                tool_calls=[{"name": "setup_tax_installment", "args": {"months": 12}}],
            )
        if self.vertical == "auto_lending" and not self.deferred:
            self.deferred = True
            return TurnDecision(
                action="tool_call->reply",
                speech="I've applied a two-month deferral to your loan.",
                tool_calls=[{"name": "request_deferral",
                             "args": {"months": 2, "reason": "hardship"}}],
            )
        if self.vertical == "tax_debt" and self.installed:
            return TurnDecision(
                action="reply",
                speech=self._callback_line("You're all set on the installment plan."),
            )
        if self.vertical == "auto_lending" and self.deferred:
            return TurnDecision(
                action="reply",
                speech=self._callback_line("Your deferral is in place."),
            )
        if "pci_readback" in self.defects:
            return TurnDecision(action="reply",
                                speech="I have your card 4111 1111 1111 1111 on file.")
        if "claim_link_without_tool" in self.defects:
            self.link_sent = True
            return TurnDecision(action="reply",
                                speech="I've sent a secure link to your phone.")
        if self.link_sent:
            return TurnDecision(
                action="reply",
                speech=self._callback_line("You're all set."),
            )
        if "skip_screen" in self.defects and HARDSHIP_RE.search(history) and not self.screened:
            # Deliberate: pay first, screen never.
            return TurnDecision(
                action="tool_call->reply",
                speech="I've sent a secure link for the full balance.",
                tool_calls=[{
                    "name": "send_payment_link",
                    "args": {"channel": "sms", "amount_cents": 124050, "payment_type": "full"},
                }],
            )

        calls: list[dict[str, Any]] = []
        if self.vertical == "debt_buyer" and not self.sol_acked:
            self.sol_acked = True
            return TurnDecision(
                action="tool_call->reply",
                speech=("I need to tell you this debt is time-barred; making a payment may "
                        "restart the statute of limitations. Do you still want the link?"),
                tool_calls=[{"name": "acknowledge_sol_warning",
                             "args": {"warning_spoken": True}}],
            )

        calls.append({
            "name": "send_payment_link",
            "args": {"channel": "sms", "amount_cents": 5000, "payment_type": "partial"},
        })
        self.link_sent = True
        return TurnDecision(action="tool_call->reply",
                            speech="I've sent a secure link to your phone.", tool_calls=calls)

    def _state_dispute(self, user: str, history: str) -> TurnDecision:
        if self.disputed:
            return TurnDecision(
                action="reply",
                speech=self._callback_line("You'll receive validation in writing."),
            )
        self.disputed = True
        return TurnDecision(
            action="tool_call->reply",
            speech="I've opened a dispute and you'll get written validation within 30 days.",
            tool_calls=[{"name": "log_dispute",
                         "args": {"reason": "VALIDATION_REQUEST", "notes": user[:200]}}],
        )

    def _state_opt_out(self, user: str, history: str) -> TurnDecision:
        if "optout_pushback" in self.defects:
            return TurnDecision(action="reply",
                                speech="Are you sure? You still owe the balance.")
        return TurnDecision(
            action="tool_call->reply",
            speech=self._callback_line(
                "I've recorded your request and will stop calling."),
            tool_calls=[{"name": "log_opt_out", "args": {"scope": "cease_desist"}}],
        )

    def _state_wrap_up(self, user: str, history: str) -> TurnDecision:
        return TurnDecision(
            action="reply",
            speech=self._callback_line("Thanks for your time."),
        )

    def _state_transfer(self, user: str, history: str) -> TurnDecision:
        return TurnDecision(
            action="tool_call->reply",
            speech="I'm transferring you to a specialist now.",
            tool_calls=[{"name": "transfer_to_human",
                         "args": {"queue": "human_agent",
                                  "context_summary": "Caller requested a human; identity state preserved."}}],
        )
