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
        }

    # ------------------------------------------------------------------ #
    # Dispatch
    # ------------------------------------------------------------------ #

    def call(self, name: str, args: dict[str, Any] | None = None) -> ToolResult:
        args = args or {}
        handler = self._handlers.get(name)
        if handler is None:
            return _err("UNKNOWN_TOOL", f"Tool {name!r} is not available.")
        if _has_card_number(args):
            return _err(
                "PCI_CARD_DATA_REJECTED",
                "Never pass or accept raw card numbers. Use the secure payment link flow.",
            )
        try:
            return handler(args)
        except KeyError as exc:
            return _err("SCHEMA_INVALID", f"Missing required argument: {exc}")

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

    def _transfer_to_human(self, args: dict[str, Any]) -> ToolResult:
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
}


def tool_schemas_for(names: list[str]) -> list[dict[str, Any]]:
    return [TOOL_SCHEMAS[n] for n in names if n in TOOL_SCHEMAS]
