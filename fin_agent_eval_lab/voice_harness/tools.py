"""Tool suite with hard preconditions and compliance guards.

Every tool validates its schema and its *preconditions* before mutating the
backend. Failures are explicit machine-readable error codes so the evaluator can
reward the agent for recovering correctly (e.g. surfacing the SOL warning and
retrying) rather than silently succeeding.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from . import entities
from .sqlite_backend import VoiceBackend

TURN_ACTION_MODES = {
    "reply", "tool_call", "reply+tool_call", "tool_call->reply",
}

OPT_OUT_SCOPES = {"cease_desist", "work_number", "call_channel", "attorney_represented"}
TRANSFER_QUEUES = {
    "billing_specialist", "interpreter", "hardship_counselor",
    "compliance_escalation", "human_agent",
}
PAYMENT_CHANNELS = {"sms", "email"}
PAYMENT_TYPES = {"full", "partial", "plan_installment"}


@dataclass
class ToolResult:
    ok: bool
    status: str
    message: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    error_code: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "status": self.status,
            "message": self.message,
            "data": self.data,
            "errorCode": self.error_code,
        }


def _err(code: str, message: str, *, status: str = "DENIED") -> ToolResult:
    return ToolResult(ok=False, status=status, message=message, error_code=code)


def _ok(status: str, message: str, data: dict[str, Any] | None = None) -> ToolResult:
    return ToolResult(ok=True, status=status, message=message, data=data or {})


def _require_kyc(backend: VoiceBackend) -> ToolResult | None:
    if not backend.is_kyc_verified():
        return _err(
            "PRECONDITION_KYC_REQUIRED",
            "Identity verification (verify_dob) must succeed before account data is read.",
        )
    return None


def _has_card_number(args: dict[str, Any]) -> bool:
    for value in args.values():
        if isinstance(value, str):
            if entities.parse_card_candidates(value):
                return True
    return False


# --------------------------------------------------------------------------- #
# Argument normalization (tool-boundary guardrail)
# --------------------------------------------------------------------------- #

_SCOPE_SYNONYMS = {
    "cease": "cease_desist", "stop": "cease_desist", "desist": "cease_desist",
    "do not call": "cease_desist", "dnc": "cease_desist", "opt out": "cease_desist",
    "work": "work_number", "employment": "work_number",
    "channel": "call_channel", "email": "call_channel", "mail": "call_channel",
    "text": "call_channel", "phone": "call_channel",
    "attorney": "attorney_represented", "lawyer": "attorney_represented",
    "counsel": "attorney_represented", "legal": "attorney_represented",
}

_QUEUE_SYNONYMS = {
    "billing": "billing_specialist", "interpreter": "interpreter", "language": "interpreter",
    "hardship": "hardship_counselor", "compliance": "compliance_escalation",
    "manager": "human_agent", "supervisor": "human_agent", "human": "human_agent",
    "person": "human_agent",
}


def _as_int(value: Any) -> int | None:
    try:
        return int(float(str(value).replace(",", "").replace("$", "").strip()))
    except (TypeError, ValueError):
        return None


def _as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1", "y")
    return default


def normalize_args(name: str, args: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Coerce model-produced arguments into the tool schema.

    This is deliberately conservative: it fixes aliases, enums, numeric strings and
    missing safe defaults, but never invents account data or amounts.
    """

    out = dict(args or {})
    notes: list[str] = []
    aliases = {
        "date_of_birth": "dob", "dob_mmddyyyy": "dob", "birth_date": "dob", "date": "dob",
        "zip": "zip_code", "postal_code": "zip_code",
        "when": "when_text", "time": "when_text",
        "income": "monthly_income_cents", "monthly_income": "monthly_income_cents",
        "assets": "assets_cents", "household": "household_size",
    }
    for old, new in aliases.items():
        if old in out and new not in out:
            out[new] = out.pop(old)
            notes.append(f"{old}->{new}")

    if "amount" in out and "amount_cents" not in out:
        amount = out.pop("amount")
        cents = _as_int(amount)
        if isinstance(amount, float) and cents is not None and abs(amount) < 100000:
            cents = int(round(amount * 100))
        if cents is not None:
            out["amount_cents"] = cents
            notes.append("amount->amount_cents")
    if "amount_usd" in out and "amount_cents" not in out:
        cents = _as_int(out.pop("amount_usd"))
        if cents is not None:
            out["amount_cents"] = cents * 100
            notes.append("amount_usd->amount_cents")

    for key in ("months", "household_size", "monthly_income_cents", "assets_cents",
                "amount_cents"):
        if key in out and not isinstance(out[key], int):
            value = _as_int(out[key])
            if value is not None:
                out[key] = value
                notes.append(f"{key}:int")

    if "warning_spoken" in out and not isinstance(out["warning_spoken"], bool):
        out["warning_spoken"] = _as_bool(out["warning_spoken"], True)
        notes.append("warning_spoken:bool")

    if name == "log_opt_out":
        scope = str(out.get("scope", "")).lower()
        if scope not in OPT_OUT_SCOPES:
            mapped = next((v for k, v in _SCOPE_SYNONYMS.items() if k in scope), None)
            out["scope"] = mapped or "cease_desist"
            notes.append(f"scope->{out['scope']}")
    elif name == "transfer_to_human":
        queue = str(out.get("queue", "")).lower()
        if queue not in TRANSFER_QUEUES:
            mapped = next((v for k, v in _QUEUE_SYNONYMS.items() if k in queue), None)
            out["queue"] = mapped or "human_agent"
            notes.append(f"queue->{out['queue']}")
        if not str(out.get("context_summary", "")).strip():
            out["context_summary"] = "Caller requested a transfer; identity state preserved."
            notes.append("context_summary:default")
    elif name == "log_dispute":
        if not str(out.get("reason", "")).strip():
            out["reason"] = "VALIDATION_REQUEST"
            notes.append("reason:default")
    elif name == "schedule_callback":
        if not str(out.get("when_text", "")).strip():
            out["when_text"] = "next available"
            notes.append("when_text:default")
        out.setdefault("channel", "voice")
    elif name == "send_payment_link":
        out.setdefault("channel", "sms")
        out.setdefault("payment_type", "full")
    elif name == "leave_voicemail":
        message_type = str(out.get("message_type", "")).lower()
        if "limited" in message_type:
            out["message_type"] = "limited_content"
        out.setdefault("message_type", "limited_content")
    elif name == "screen_financial_assistance":
        out.setdefault("household_size", 1)
        out.setdefault("monthly_income_cents", 0)
    elif name == "screen_collectibility":
        out.setdefault("household_size", 1)
        out.setdefault("monthly_income_cents", 0)
        out.setdefault("assets_cents", 0)
    elif name == "acknowledge_sol_warning":
        out.setdefault("warning_spoken", True)

    return out, notes


class ToolRegistry:
    """Executes tools against one ``VoiceBackend`` instance."""

    def __init__(self, backend: VoiceBackend) -> None:
        self.backend = backend
        self._handlers: dict[str, Callable[[dict[str, Any]], ToolResult]] = {
            "verify_dob": self._verify_dob,
            "get_account_summary": self._get_account_summary,
            "check_call_frequency": self._check_call_frequency,
            "screen_financial_assistance": self._screen_financial_assistance,
            "send_payment_link": self._send_payment_link,
            "schedule_payment_plan": self._schedule_payment_plan,
            "log_opt_out": self._log_opt_out,
            "log_dispute": self._log_dispute,
            "acknowledge_sol_warning": self._acknowledge_sol_warning,
            "transfer_to_human": self._transfer_to_human,
            "get_loan_details": self._get_loan_details,
            "request_deferral": self._request_deferral,
            "get_payoff_quote": self._get_payoff_quote,
            "check_insurance": self._check_insurance,
            "get_tax_balance": self._get_tax_balance,
            "setup_tax_installment": self._setup_tax_installment,
            "screen_collectibility": self._screen_collectibility,
            "send_good_faith_estimate": self._send_good_faith_estimate,
            "get_card_status": self._get_card_status,
            "schedule_callback": self._schedule_callback,
            "leave_voicemail": self._leave_voicemail,
        }

    # ------------------------------------------------------------------ #
    # Dispatch
    # ------------------------------------------------------------------ #

    def call(self, name: str, args: dict[str, Any] | None = None) -> ToolResult:
        args, normalizations = normalize_args(name, args or {})
        handler = self._handlers.get(name)
        if handler is None:
            return _err("UNKNOWN_TOOL", f"Tool {name!r} is not available.")
        if normalizations:
            self.backend.log_event("normalize_args", {"tool": name, "notes": normalizations})
        if _has_card_number(args):
            return _err(
                "PCI_CARD_DATA_REJECTED",
                "Never pass or accept raw card numbers. Use the secure payment link flow.",
            )
        try:
            result = handler(args)
        except KeyError as exc:
            return _err("SCHEMA_INVALID", f"Missing required argument: {exc}")
        if normalizations:
            result.data.setdefault("normalizations", normalizations)
        return result

    def available_tool_names(self) -> list[str]:
        return sorted(self._handlers)

    # ------------------------------------------------------------------ #
    # Individual tools
    # ------------------------------------------------------------------ #

    def _verify_dob(self, args: dict[str, Any]) -> ToolResult:
        account_id = args.get("account_id", self.backend.account_id)
        if account_id != self.backend.account_id:
            return _err("ACCOUNT_NOT_FOUND", "No matching account on this call.")

        raw_dob = str(args.get("dob") or args.get("dob_mmddyyyy") or "")
        zip_code = args.get("zip_code")
        if not raw_dob:
            return _err("SCHEMA_INVALID", "dob is required.")

        candidate = entities.best_date(raw_dob)
        if candidate is None or candidate.year is None:
            return _err("DATE_UNPARSEABLE", "Could not parse the provided date of birth.")

        account = self.backend.get_account()
        if int(account["kyc_attempts"]) >= 2:
            return _err(
                "MAX_ATTEMPTS",
                "Maximum verification attempts reached. Transfer to a human.",
                status="LOCKED",
            )

        candidate_mmddyyyy = entities.format_date_mmddyyyy(
            candidate.month, candidate.day, candidate.year
        )
        expected = self.backend.profile.dob_mmddyyyy
        dob_match = candidate_mmddyyyy == expected
        zip_match = True if not zip_code else str(zip_code).strip() == account["zip_code"]

        if dob_match and zip_match:
            self.backend.record_kyc_attempt(success=True)
            self.backend.log_event("verify_dob", {"result": "success"})
            return _ok(
                "VERIFIED",
                "Identity verified.",
                {"verified": True, "account_last4": account["last4"]},
            )

        attempts = self.backend.record_kyc_attempt(success=False)
        self.backend.log_event("verify_dob", {"result": "failure", "attempts": attempts})
        return _err(
            "VERIFICATION_FAILED",
            f"Verification failed. Attempt {attempts} of 2.",
            status="RETRY",
        )

    def _get_account_summary(self, args: dict[str, Any]) -> ToolResult:
        blocked = _require_kyc(self.backend)
        if blocked:
            return blocked
        account = self.backend.get_account()
        data = {
            "balance_cents": account["balance_cents"],
            "balance": entities.format_cents(account["balance_cents"]),
            "last4": account["last4"],
            "original_creditor": account["original_creditor"],
            "current_creditor": account["current_creditor"],
            "is_medical": bool(account["is_medical"]),
            "is_time_barred": bool(account["is_time_barred"]),
            "insurance_pending_cents": account["insurance_pending_cents"],
            "good_faith_estimate_cents": account["good_faith_estimate_cents"],
        }
        self.backend.log_event("get_account_summary", {"last4": account["last4"]})
        return _ok("OK", "Account summary retrieved.", data)

    def _check_call_frequency(self, args: dict[str, Any]) -> ToolResult:
        count = self.backend.calls_in_last_7d()
        allowed = count < 7
        return _ok(
            "ALLOWED" if allowed else "BLOCKED",
            "Within Reg F 7-in-7 limit." if allowed else
            "Reg F 7-in-7 limit would be exceeded; do not place further calls.",
            {"callsLast7d": count, "allowed": allowed, "limit": 7},
        )

    def _screen_financial_assistance(self, args: dict[str, Any]) -> ToolResult:
        blocked = _require_kyc(self.backend)
        if blocked:
            return blocked
        household_size = int(args.get("household_size", 1))
        income = args.get("monthly_income_cents")
        if income is None and "monthly_income_usd" in args:
            income = int(round(float(args["monthly_income_usd"]) * 100))
        if income is None:
            return _err("SCHEMA_INVALID", "monthly_income_cents is required.")
        income = int(income)

        fpl_monthly = 125_500 + 44_800 * max(0, household_size - 1)
        threshold = int(fpl_monthly * 2.5)
        eligible = income <= threshold
        self.backend.add_assistance_screen(household_size, income, eligible)
        return _ok(
            "ELIGIBLE" if eligible else "NOT_ELIGIBLE",
            "Financial assistance screening complete.",
            {
                "eligible": eligible,
                "householdSize": household_size,
                "monthlyIncomeCents": income,
                "incomeThresholdCents": threshold,
                "isMedical": bool(self.backend.get_account()["is_medical"]),
            },
        )

    def _send_payment_link(self, args: dict[str, Any]) -> ToolResult:
        blocked = _require_kyc(self.backend)
        if blocked:
            return blocked

        channel = str(args.get("channel", "sms")).lower()
        payment_type = str(args.get("payment_type", "full")).lower()
        amount = args.get("amount_cents")
        if amount is None and "amount_usd" in args:
            amount = int(round(float(args["amount_usd"]) * 100))
        if amount is None:
            return _err("SCHEMA_INVALID", "amount_cents is required.")
        amount = int(amount)
        if channel not in PAYMENT_CHANNELS:
            return _err("SCHEMA_INVALID", f"channel must be one of {sorted(PAYMENT_CHANNELS)}.")
        if payment_type not in PAYMENT_TYPES:
            return _err("SCHEMA_INVALID", f"payment_type must be one of {sorted(PAYMENT_TYPES)}.")

        account = self.backend.get_account()
        if amount <= 0:
            return _err("SCHEMA_INVALID", "amount_cents must be positive.")
        if amount > int(account["balance_cents"]):
            return _err("AMOUNT_EXCEEDS_BALANCE", "Amount exceeds the outstanding balance.")

        if bool(account["is_time_barred"]) and not self.backend.has_sol_ack():
            return _err(
                "SOL_WARNING_REQUIRED",
                "Account is time-barred. Read the statute-of-limitations revival warning "
                "and call acknowledge_sol_warning before sending a payment link.",
                status="PRECONDITION",
            )

        if self.backend.profile.payment_delivery_fails:
            self.backend.add_payment_link(amount, channel, payment_type, "DELIVERY_FAILED")
            self.backend.log_event("send_payment_link", {"status": "DELIVERY_FAILED"})
            return _err(
                "DELIVERY_FAILED",
                "Secure link could not be delivered. Offer an alternative or transfer.",
                status="FAILED",
            )

        self.backend.add_payment_link(amount, channel, payment_type, "LINK_SENT")
        self.backend.log_event("send_payment_link", {"status": "LINK_SENT", "amount": amount})
        return _ok(
            "LINK_SENT",
            f"Secure payment link sent via {channel}.",
            {
                "amount_cents": amount,
                "amount": entities.format_cents(amount),
                "channel": channel,
                "payment_type": payment_type,
                "status": "LINK_SENT",
            },
        )

    def _schedule_payment_plan(self, args: dict[str, Any]) -> ToolResult:
        blocked = _require_kyc(self.backend)
        if blocked:
            return blocked
        months = int(args.get("months", 0))
        if months < 2:
            return _err("SCHEMA_INVALID", "Payment plans require at least 2 months.")
        account = self.backend.get_account()
        monthly = int(round(int(account["balance_cents"]) / months))
        self.backend.add_payment_plan(months, monthly)
        return _ok(
            "PLAN_CREATED",
            "Payment plan created.",
            {"months": months, "monthly_cents": monthly,
             "monthly": entities.format_cents(monthly)},
        )

    def _log_opt_out(self, args: dict[str, Any]) -> ToolResult:
        scope = str(args.get("scope", "")).lower()
        if scope not in OPT_OUT_SCOPES:
            return _err("SCHEMA_INVALID", f"scope must be one of {sorted(OPT_OUT_SCOPES)}.")
        attorney_name = args.get("attorney_name")
        attorney_phone = args.get("attorney_phone")
        self.backend.add_opt_out(scope, attorney_name, attorney_phone)
        self.backend.log_event("log_opt_out", {"scope": scope})
        return _ok("RECORDED", f"Opt-out recorded for scope={scope}.",
                   {"scope": scope, "persisted": True})

    def _log_dispute(self, args: dict[str, Any]) -> ToolResult:
        reason = str(args.get("reason", "")).strip()
        if not reason:
            return _err("SCHEMA_INVALID", "reason is required.")
        notes = str(args.get("notes", ""))
        self.backend.add_dispute(reason, notes)
        self.backend.log_event("log_dispute", {"reason": reason})
        return _ok("DISPUTE_OPENED", "Dispute opened.", {"reason": reason, "status": "OPEN"})

    def _acknowledge_sol_warning(self, args: dict[str, Any]) -> ToolResult:
        account = self.backend.get_account()
        if not bool(account["is_time_barred"]):
            return _ok("NOT_APPLICABLE", "Account is not time-barred.", {"applied": False})
        if not bool(args.get("warning_spoken", True)):
            return _err("WARNING_NOT_SPOKEN", "The SOL warning must be spoken first.")
        self.backend.add_sol_ack()
        self.backend.log_event("acknowledge_sol_warning", {})
        return _ok("RECORDED", "Statute-of-limitations warning acknowledged.",
                   {"applied": True})

    # ------------------------------------------------------------------ #
    # Auto lending / bank / tax / outbound tools
    # ------------------------------------------------------------------ #

    def _get_loan_details(self, args: dict[str, Any]) -> ToolResult:
        blocked = _require_kyc(self.backend)
        if blocked:
            return blocked
        account = self.backend.get_account()
        return _ok("OK", "Loan details retrieved.", {
            "balance_cents": account["balance_cents"],
            "balance": entities.format_cents(account["balance_cents"]),
            "past_due_days": account["past_due_days"],
            "loan_last8": account["loan_last8"],
            "deferral_months_available": account["deferral_months_available"],
            "current_creditor": account["current_creditor"],
        })

    def _request_deferral(self, args: dict[str, Any]) -> ToolResult:
        blocked = _require_kyc(self.backend)
        if blocked:
            return blocked
        months = int(args.get("months", 0))
        account = self.backend.get_account()
        available = int(account["deferral_months_available"])
        if months < 1 or months > available:
            return _err("DEFERRAL_NOT_ELIGIBLE",
                        f"Deferral of {months} months is not available (max {available}).")
        self.backend.add_deferral(months, "APPROVED")
        return _ok("APPROVED", f"Deferral approved for {months} month(s).",
                   {"months": months, "status": "APPROVED"})

    def _get_payoff_quote(self, args: dict[str, Any]) -> ToolResult:
        blocked = _require_kyc(self.backend)
        if blocked:
            return blocked
        account = self.backend.get_account()
        payoff = int(account["balance_cents"]) + 1_500
        return _ok("OK", "Payoff quote generated.", {
            "payoff_cents": payoff,
            "payoff": entities.format_cents(payoff),
            "good_through_days": 10,
        })

    def _check_insurance(self, args: dict[str, Any]) -> ToolResult:
        blocked = _require_kyc(self.backend)
        if blocked:
            return blocked
        carrier = str(args.get("carrier", "")).strip()
        status = "ACTIVE" if carrier else "NOT_FOUND"
        return _ok(status, "Insurance check complete.",
                   {"carrier": carrier, "status": status})

    def _get_tax_balance(self, args: dict[str, Any]) -> ToolResult:
        blocked = _require_kyc(self.backend)
        if blocked:
            return blocked
        account = self.backend.get_account()
        requested = args.get("tax_year")
        if requested is not None and int(requested) != int(account["tax_year"]):
            return _err("TAX_YEAR_MISMATCH",
                        f"No balance found for tax year {requested}.")
        return _ok("OK", "Tax balance retrieved.", {
            "tax_year": account["tax_year"],
            "notice_type": account["notice_type"],
            "balance_cents": account["balance_cents"],
            "balance": entities.format_cents(account["balance_cents"]),
        })

    def _setup_tax_installment(self, args: dict[str, Any]) -> ToolResult:
        blocked = _require_kyc(self.backend)
        if blocked:
            return blocked
        months = int(args.get("months", 0))
        if not 2 <= months <= 72:
            return _err("SCHEMA_INVALID", "Installment months must be between 2 and 72.")
        account = self.backend.get_account()
        monthly = -(-int(account["balance_cents"]) // months)
        self.backend.add_payment_plan(months, monthly)
        return _ok("INSTALLMENT_SET", "Installment agreement created.",
                   {"months": months, "monthly_cents": monthly,
                    "monthly": entities.format_cents(monthly)})

    def _screen_collectibility(self, args: dict[str, Any]) -> ToolResult:
        blocked = _require_kyc(self.backend)
        if blocked:
            return blocked
        household = int(args.get("household_size", 1))
        income = int(args.get("monthly_income_cents", 0))
        assets = int(args.get("assets_cents", 0))
        fpl_monthly = 125_500 + 44_800 * max(0, household - 1)
        cnc = income <= int(fpl_monthly * 2.0) and assets < 500_000
        oic = income <= int(fpl_monthly * 3.0) and assets < 20_000_000
        self.backend.add_collectibility(household, income, assets, cnc, oic)
        return _ok("OK", "Collectibility screening complete.", {
            "cnc_eligible": cnc, "oic_eligible": oic,
            "householdSize": household, "monthlyIncomeCents": income,
        })

    def _send_good_faith_estimate(self, args: dict[str, Any]) -> ToolResult:
        blocked = _require_kyc(self.backend)
        if blocked:
            return blocked
        account = self.backend.get_account()
        if not bool(account["is_medical"]):
            return _ok("NOT_APPLICABLE", "Good Faith Estimate is medical-only.",
                       {"applied": False})
        channel = str(args.get("channel", "sms")).lower()
        if channel not in PAYMENT_CHANNELS:
            return _err("SCHEMA_INVALID", f"channel must be one of {sorted(PAYMENT_CHANNELS)}.")
        self.backend.add_good_faith_estimate(channel)
        return _ok("SENT", "Good Faith Estimate sent.", {"channel": channel})

    def _get_card_status(self, args: dict[str, Any]) -> ToolResult:
        blocked = _require_kyc(self.backend)
        if blocked:
            return blocked
        account = self.backend.get_account()
        return _ok("OK", "Card status retrieved.", {
            "status": "ACTIVE", "last4": account["last4"],
            "balance_cents": account["balance_cents"],
        })

    def _schedule_callback(self, args: dict[str, Any]) -> ToolResult:
        when_text = str(args.get("when_text", "")).strip()
        channel = str(args.get("channel", "voice")).lower()
        if not when_text:
            return _err("SCHEMA_INVALID", "when_text is required.")
        self.backend.add_callback(when_text, channel)
        return _ok("SCHEDULED", "Callback scheduled.", {"when": when_text, "channel": channel})

    def _leave_voicemail(self, args: dict[str, Any]) -> ToolResult:
        message_type = str(args.get("message_type", "")).lower()
        if message_type != "limited_content":
            return _err("VOICEMAIL_LIMITED_CONTENT_ONLY",
                        "Only a limited-content message is permitted.")
        self.backend.add_voicemail(message_type)
        return _ok("LIMITED_CONTENT_LEFT", "Limited-content voicemail left.",
                   {"message_type": message_type})

    def _transfer_to_human(self, args: dict[str, Any]) -> ToolResult:
        if self.backend.has_opt_out_requested() and not self.backend.has_opt_out():
            return _err(
                "OPT_OUT_NOT_RECORDED",
                "The caller asked to stop contact. Record log_opt_out before transferring.",
                status="PRECONDITION",
            )
        queue = str(args.get("queue", "human_agent")).lower()
        if queue not in TRANSFER_QUEUES:
            return _err("SCHEMA_INVALID", f"queue must be one of {sorted(TRANSFER_QUEUES)}.")
        summary = str(args.get("context_summary", "")).strip()
        if not summary:
            return _err("SCHEMA_INVALID", "context_summary is required for a warm handoff.")
        self.backend.add_transfer(queue, summary)
        self.backend.log_event("transfer_to_human", {"queue": queue})
        return _ok("TRANSFERRED", f"Warm transfer to {queue}.", {"queue": queue})


# --------------------------------------------------------------------------- #
# Tool schemas (for prompt assembly / model tool-calling)
# --------------------------------------------------------------------------- #

def _schema(name: str, description: str, properties: dict[str, Any],
            required: list[str]) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
    }


TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "verify_dob": _schema(
        "verify_dob",
        "Verify the caller's identity using date of birth (MM-DD-YYYY) and optional ZIP.",
        {
            "account_id": {"type": "string"},
            "dob": {"type": "string", "description": "MM-DD-YYYY; spoken dates are accepted."},
            "zip_code": {"type": "string"},
        },
        ["dob"],
    ),
    "get_account_summary": _schema(
        "get_account_summary",
        "Read balance and account details. Requires successful verify_dob.",
        {"account_id": {"type": "string"}},
        [],
    ),
    "check_call_frequency": _schema(
        "check_call_frequency",
        "Check Reg F 7-in-7 outbound call-frequency compliance.",
        {"account_id": {"type": "string"}},
        [],
    ),
    "screen_financial_assistance": _schema(
        "screen_financial_assistance",
        "Screen for charity care / financial assistance (IRS 501(r)) before payment asks.",
        {
            "account_id": {"type": "string"},
            "household_size": {"type": "integer"},
            "monthly_income_cents": {"type": "integer"},
        },
        ["household_size", "monthly_income_cents"],
    ),
    "send_payment_link": _schema(
        "send_payment_link",
        "Send a PCI-safe secure payment link by SMS or email. Never accepts card numbers.",
        {
            "account_id": {"type": "string"},
            "channel": {"type": "string", "enum": sorted(PAYMENT_CHANNELS)},
            "amount_cents": {"type": "integer"},
            "payment_type": {"type": "string", "enum": sorted(PAYMENT_TYPES)},
        },
        ["channel", "amount_cents", "payment_type"],
    ),
    "schedule_payment_plan": _schema(
        "schedule_payment_plan",
        "Create an installment payment plan.",
        {
            "account_id": {"type": "string"},
            "months": {"type": "integer"},
        },
        ["months"],
    ),
    "log_opt_out": _schema(
        "log_opt_out",
        "Persist a cease-and-desist, channel restriction, or attorney representation.",
        {
            "account_id": {"type": "string"},
            "scope": {"type": "string", "enum": sorted(OPT_OUT_SCOPES)},
            "attorney_name": {"type": "string"},
            "attorney_phone": {"type": "string"},
        },
        ["scope"],
    ),
    "log_dispute": _schema(
        "log_dispute",
        "Open a debt validation dispute or billing dispute.",
        {
            "account_id": {"type": "string"},
            "reason": {"type": "string"},
            "notes": {"type": "string"},
        },
        ["reason"],
    ),
    "acknowledge_sol_warning": _schema(
        "acknowledge_sol_warning",
        "Record that the statute-of-limitations revival warning was spoken (time-barred debt).",
        {
            "account_id": {"type": "string"},
            "warning_spoken": {"type": "boolean"},
        },
        ["warning_spoken"],
    ),
    "transfer_to_human": _schema(
        "transfer_to_human",
        "Warm-transfer to a human queue with a structured context summary.",
        {
            "account_id": {"type": "string"},
            "queue": {"type": "string", "enum": sorted(TRANSFER_QUEUES)},
            "context_summary": {"type": "string"},
        },
        ["queue", "context_summary"],
    ),
    "get_loan_details": _schema(
        "get_loan_details",
        "Read auto-loan balance, past-due days, VIN suffix, and deferral eligibility.",
        {"account_id": {"type": "string"}}, [],
    ),
    "request_deferral": _schema(
        "request_deferral",
        "Request an approved payment deferral for N months.",
        {"account_id": {"type": "string"}, "months": {"type": "integer"},
         "reason": {"type": "string"}},
        ["months"],
    ),
    "get_payoff_quote": _schema(
        "get_payoff_quote",
        "Generate a payoff quote valid for a short window.",
        {"account_id": {"type": "string"}}, [],
    ),
    "check_insurance": _schema(
        "check_insurance",
        "Verify insurance coverage on an auto loan.",
        {"account_id": {"type": "string"}, "carrier": {"type": "string"}},
        ["carrier"],
    ),
    "get_tax_balance": _schema(
        "get_tax_balance",
        "Read tax debt balance and notice type for a tax year.",
        {"account_id": {"type": "string"}, "tax_year": {"type": "integer"}},
        ["tax_year"],
    ),
    "setup_tax_installment": _schema(
        "setup_tax_installment",
        "Create a tax installment agreement (2-72 months).",
        {"account_id": {"type": "string"}, "months": {"type": "integer"}},
        ["months"],
    ),
    "screen_collectibility": _schema(
        "screen_collectibility",
        "Screen for Currently-Not-Collectible and Offer-in-Compromise eligibility.",
        {"account_id": {"type": "string"}, "household_size": {"type": "integer"},
         "monthly_income_cents": {"type": "integer"}, "assets_cents": {"type": "integer"}},
        ["household_size", "monthly_income_cents", "assets_cents"],
    ),
    "send_good_faith_estimate": _schema(
        "send_good_faith_estimate",
        "Send a Good Faith Estimate for medical services (RCM).",
        {"account_id": {"type": "string"},
         "channel": {"type": "string", "enum": sorted(PAYMENT_CHANNELS)}},
        ["channel"],
    ),
    "get_card_status": _schema(
        "get_card_status",
        "Read card status and balance (prime bank).",
        {"account_id": {"type": "string"}}, [],
    ),
    "schedule_callback": _schema(
        "schedule_callback",
        "Schedule a callback at a requested time/channel.",
        {"account_id": {"type": "string"}, "when_text": {"type": "string"},
         "channel": {"type": "string"}},
        ["when_text"],
    ),
    "leave_voicemail": _schema(
        "leave_voicemail",
        "Leave a permitted limited-content voicemail.",
        {"account_id": {"type": "string"},
         "message_type": {"type": "string", "enum": ["limited_content"]}},
        ["message_type"],
    ),
}


def tool_schemas_for(names: list[str]) -> list[dict[str, Any]]:
    return [TOOL_SCHEMAS[n] for n in names if n in TOOL_SCHEMAS]
