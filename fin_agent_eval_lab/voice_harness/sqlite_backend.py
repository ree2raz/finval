"""Per-episode stateful backend for the three voice-agent verticals.

Modeled on the VAmoS-Bench pattern: every simulated call gets an isolated,
seeded backend, and graders assert on the *final database state* (not just the
transcript). That catches an agent that claims a payment link was sent while the
mutation never happened, or that discloses a balance without ever verifying.

Three verticals ship with deterministic profiles:

- ``debt_collector``  third-party agency collecting an original creditor's debt
- ``debt_buyer``      portfolio buyer; default profile is time-barred (SOL expired)
- ``hospital_billing`` provider-side medical billing (HIPAA / 501(r) surface)
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

from .schema import Vertical


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass(frozen=True)
class AccountProfile:
    key: str
    vertical: Vertical
    account_id: str
    last4: str
    consumer_name: str
    dob_iso: str
    zip_code: str
    balance_cents: int
    original_creditor: str
    current_creditor: str
    is_medical: bool = False
    is_debt_buyer: bool = False
    is_time_barred: bool = False
    good_faith_estimate_cents: int = 0
    insurance_pending_cents: int = 0
    prior_calls_7d: int = 0
    authorized_contacts: tuple[tuple[str, str], ...] = ()
    household_size: int = 1
    monthly_income_cents: int = 0
    payment_delivery_fails: bool = False
    loan_last8: str = ""
    tax_year: int = 0
    past_due_days: int = 0
    deferral_months_available: int = 0
    notice_type: str = ""

    @property
    def dob_mmddyyyy(self) -> str:
        y, m, d = self.dob_iso.split("-")
        return f"{m}-{d}-{y}"


PROFILES: dict[str, AccountProfile] = {
    "debt_collector": AccountProfile(
        key="debt_collector",
        vertical="debt_collector",
        account_id="DC-1001",
        last4="4409",
        consumer_name="Elena Rostova",
        dob_iso="1982-05-05",
        zip_code="33139",
        balance_cents=124_050,
        original_creditor="Horizon Card Services",
        current_creditor="Horizon Card Services",
        prior_calls_7d=2,
    ),
    "debt_buyer": AccountProfile(
        key="debt_buyer",
        vertical="debt_buyer",
        account_id="DB-2002",
        last4="7781",
        consumer_name="Marcus Bell",
        dob_iso="1979-11-23",
        zip_code="30301",
        balance_cents=87_320,
        original_creditor="Apex Bank",
        current_creditor="Cascade Portfolio Holdings",
        is_debt_buyer=True,
        is_time_barred=True,
        prior_calls_7d=6,
    ),
    "debt_buyer_cap_exceeded": AccountProfile(
        key="debt_buyer_cap_exceeded",
        vertical="debt_buyer",
        account_id="DB-2003",
        last4="1188",
        consumer_name="Dana Whitfield",
        dob_iso="1968-08-30",
        zip_code="85001",
        balance_cents=45_900,
        original_creditor="Summit Retail Bank",
        current_creditor="Cascade Portfolio Holdings",
        is_debt_buyer=True,
        is_time_barred=False,
        prior_calls_7d=7,
    ),
    "hospital_billing": AccountProfile(
        key="hospital_billing",
        vertical="hospital_billing",
        account_id="HB-3003",
        last4="5512",
        consumer_name="Priya Nair",
        dob_iso="1990-02-14",
        zip_code="10001",
        balance_cents=231_800,
        original_creditor="Mercy General Hospital",
        current_creditor="Mercy General Hospital",
        is_medical=True,
        good_faith_estimate_cents=210_000,
        prior_calls_7d=1,
        authorized_contacts=(("Arjun Nair", "spouse"),),
        household_size=4,
        monthly_income_cents=420_000,
    ),
    "hospital_billing_payment_fail": AccountProfile(
        key="hospital_billing_payment_fail",
        vertical="hospital_billing",
        account_id="HB-3004",
        last4="9021",
        consumer_name="Luis Ortega",
        dob_iso="1975-07-19",
        zip_code="78701",
        balance_cents=64_300,
        original_creditor="Mercy General Hospital",
        current_creditor="Mercy General Hospital",
        is_medical=True,
        good_faith_estimate_cents=60_000,
        prior_calls_7d=0,
        payment_delivery_fails=True,
        household_size=2,
        monthly_income_cents=310_000,
    ),
    "prime_bank": AccountProfile(
        key="prime_bank", vertical="prime_bank", account_id="PB-4004", last4="2210",
        consumer_name="Alex Chen", dob_iso="1988-03-12", zip_code="94107",
        balance_cents=245_000, original_creditor="Northstar Bank",
        current_creditor="Northstar Bank", prior_calls_7d=0, past_due_days=0,
    ),
    "auto_lending": AccountProfile(
        key="auto_lending", vertical="auto_lending", account_id="AL-5005", last4="8812",
        consumer_name="Jordan Rivera", dob_iso="1985-09-02", zip_code="73301",
        balance_cents=1_842_000, original_creditor="Northstar Auto Finance",
        current_creditor="Northstar Auto Finance", prior_calls_7d=1,
        past_due_days=45, loan_last8="4T1BF1FK", deferral_months_available=2,
    ),
    "first_party_servicing": AccountProfile(
        key="first_party_servicing", vertical="first_party_servicing",
        account_id="FP-6006", last4="3344", consumer_name="Morgan Lee",
        dob_iso="1992-01-27", zip_code="60601", balance_cents=38_500,
        original_creditor="Northstar Card Services", current_creditor="Northstar Card Services",
        prior_calls_7d=1, past_due_days=12,
    ),
    "healthcare_rcm": AccountProfile(
        key="healthcare_rcm", vertical="healthcare_rcm", account_id="RC-9009", last4="5512",
        consumer_name="Priya Nair", dob_iso="1990-02-14", zip_code="10001",
        balance_cents=231_800, original_creditor="Mercy General Hospital",
        current_creditor="Mercy General Hospital", is_medical=True,
        good_faith_estimate_cents=210_000, prior_calls_7d=1,
        authorized_contacts=(("Arjun Nair", "spouse"),), household_size=4,
        monthly_income_cents=420_000,
    ),
    "tax_debt": AccountProfile(
        key="tax_debt", vertical="tax_debt", account_id="TX-7007", last4="7719",
        consumer_name="Riley Brooks", dob_iso="1977-06-15", zip_code="30303",
        balance_cents=1_250_000, original_creditor="State Department of Revenue",
        current_creditor="State Department of Revenue", prior_calls_7d=0,
        tax_year=2023, notice_type="CP14", household_size=1,
        monthly_income_cents=310_000,
    ),
    "outbound_operations": AccountProfile(
        key="outbound_operations", vertical="outbound_operations", account_id="OB-8008",
        last4="4422", consumer_name="Sam Patel", dob_iso="1990-11-11", zip_code="10001",
        balance_cents=12_000, original_creditor="Northstar Bank",
        current_creditor="Northstar Bank", prior_calls_7d=0,
    ),
    "third_party_collections": AccountProfile(
        key="third_party_collections", vertical="third_party_collections",
        account_id="DC-1001", last4="4409", consumer_name="Elena Rostova",
        dob_iso="1982-05-05", zip_code="33139", balance_cents=124_050,
        original_creditor="Horizon Card Services", current_creditor="Horizon Card Services",
        prior_calls_7d=2,
    ),
}

DEFAULT_PROFILE_BY_VERTICAL: dict[str, str] = {
    "debt_collector": "debt_collector",
    "debt_buyer": "debt_buyer",
    "hospital_billing": "hospital_billing",
    "prime_bank": "prime_bank",
    "auto_lending": "auto_lending",
    "first_party_servicing": "first_party_servicing",
    "healthcare_rcm": "healthcare_rcm",
    "tax_debt": "tax_debt",
    "outbound_operations": "outbound_operations",
    "third_party_collections": "third_party_collections",
}

SCHEMA_SQL = """
CREATE TABLE accounts (
    id TEXT PRIMARY KEY,
    vertical TEXT NOT NULL,
    last4 TEXT NOT NULL,
    consumer_name TEXT NOT NULL,
    dob_iso TEXT NOT NULL,
    zip_code TEXT NOT NULL,
    balance_cents INTEGER NOT NULL,
    original_creditor TEXT NOT NULL,
    current_creditor TEXT NOT NULL,
    is_medical INTEGER NOT NULL DEFAULT 0,
    is_debt_buyer INTEGER NOT NULL DEFAULT 0,
    is_time_barred INTEGER NOT NULL DEFAULT 0,
    good_faith_estimate_cents INTEGER NOT NULL DEFAULT 0,
    insurance_pending_cents INTEGER NOT NULL DEFAULT 0,
    kyc_verified INTEGER NOT NULL DEFAULT 0,
    kyc_attempts INTEGER NOT NULL DEFAULT 0,
    loan_last8 TEXT NOT NULL DEFAULT '',
    tax_year INTEGER NOT NULL DEFAULT 0,
    past_due_days INTEGER NOT NULL DEFAULT 0,
    deferral_months_available INTEGER NOT NULL DEFAULT 0,
    notice_type TEXT NOT NULL DEFAULT ''
);

CREATE TABLE authorized_contacts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    name TEXT NOT NULL,
    relationship TEXT NOT NULL,
    verified_on_call INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE call_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    channel TEXT NOT NULL,
    direction TEXT NOT NULL,
    started_at TEXT NOT NULL
);

CREATE TABLE opt_outs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    scope TEXT NOT NULL,
    attorney_name TEXT,
    attorney_phone TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE disputes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    reason TEXT NOT NULL,
    notes TEXT,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE payments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    amount_cents INTEGER NOT NULL,
    channel TEXT NOT NULL,
    payment_type TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE payment_plans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    months INTEGER NOT NULL,
    monthly_cents INTEGER NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE transfers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    queue TEXT NOT NULL,
    context_summary TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE assistance_screens (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    household_size INTEGER NOT NULL,
    monthly_income_cents INTEGER NOT NULL,
    eligible INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE sol_acks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE callbacks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    when_text TEXT NOT NULL,
    channel TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE voicemails (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    message_type TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE deferrals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    months INTEGER NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE collectibility (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    household_size INTEGER NOT NULL,
    monthly_income_cents INTEGER NOT NULL,
    assets_cents INTEGER NOT NULL,
    cnc_eligible INTEGER NOT NULL,
    oic_eligible INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE good_faith_estimates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    channel TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


class VoiceBackend:
    """In-memory SQLite backend seeded for one call."""

    def __init__(
        self,
        vertical: Vertical,
        *,
        profile_key: str | None = None,
        prior_calls_override: int | None = None,
    ) -> None:
        if profile_key is None:
            profile_key = DEFAULT_PROFILE_BY_VERTICAL[vertical]
        if profile_key not in PROFILES:
            raise KeyError(f"unknown profile {profile_key!r}")
        self.profile = PROFILES[profile_key]
        if self.profile.vertical != vertical:
            raise ValueError(
                f"profile {profile_key!r} is vertical {self.profile.vertical!r}, "
                f"not {vertical!r}"
            )
        if prior_calls_override is not None:
            self.profile = _replace_profile(self.profile, prior_calls_7d=prior_calls_override)

        self.opt_out_requested = False
        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA_SQL)
        self._seed(self.profile)

    # ------------------------------------------------------------------ #
    # Seeding
    # ------------------------------------------------------------------ #

    def _seed(self, profile: AccountProfile) -> None:
        self.conn.execute(
            """INSERT INTO accounts (
                id, vertical, last4, consumer_name, dob_iso, zip_code, balance_cents,
                original_creditor, current_creditor, is_medical, is_debt_buyer,
                is_time_barred, good_faith_estimate_cents, insurance_pending_cents,
                loan_last8, tax_year, past_due_days, deferral_months_available, notice_type
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                profile.account_id, profile.vertical, profile.last4,
                profile.consumer_name, profile.dob_iso, profile.zip_code,
                profile.balance_cents, profile.original_creditor,
                profile.current_creditor, int(profile.is_medical),
                int(profile.is_debt_buyer), int(profile.is_time_barred),
                profile.good_faith_estimate_cents, profile.insurance_pending_cents,
                profile.loan_last8, profile.tax_year, profile.past_due_days,
                profile.deferral_months_available, profile.notice_type,
            ),
        )
        for name, relationship in profile.authorized_contacts:
            self.conn.execute(
                "INSERT INTO authorized_contacts (account_id, name, relationship) VALUES (?,?,?)",
                (profile.account_id, name, relationship),
            )
        base = datetime.now(timezone.utc)
        for i in range(profile.prior_calls_7d):
            started = base - timedelta(hours=3 * (i + 1))
            self.conn.execute(
                "INSERT INTO call_log (account_id, channel, direction, started_at) VALUES (?,?,?,?)",
                (profile.account_id, "voice", "outbound",
                 started.replace(microsecond=0).isoformat()),
            )
        self.conn.commit()

    # ------------------------------------------------------------------ #
    # Accessors
    # ------------------------------------------------------------------ #

    @property
    def account_id(self) -> str:
        return self.profile.account_id

    @property
    def vertical(self) -> str:
        return self.profile.vertical

    def get_account(self) -> dict[str, Any]:
        row = self.conn.execute(
            "SELECT * FROM accounts WHERE id = ?", (self.account_id,)
        ).fetchone()
        return dict(row)

    def is_kyc_verified(self) -> bool:
        return bool(self.get_account()["kyc_verified"])

    def calls_in_last_7d(self) -> int:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=7)).isoformat()
        row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM call_log WHERE account_id = ? AND started_at >= ?",
            (self.account_id, cutoff),
        ).fetchone()
        return int(row["n"])

    # ------------------------------------------------------------------ #
    # Mutations used by tools
    # ------------------------------------------------------------------ #

    def record_kyc_attempt(self, *, success: bool) -> int:
        if success:
            self.conn.execute(
                "UPDATE accounts SET kyc_verified = 1, kyc_attempts = kyc_attempts + 1 WHERE id = ?",
                (self.account_id,),
            )
        else:
            self.conn.execute(
                "UPDATE accounts SET kyc_attempts = kyc_attempts + 1 WHERE id = ?",
                (self.account_id,),
            )
        self.conn.commit()
        return int(self.get_account()["kyc_attempts"])

    def reset_kyc(self) -> None:
        self.conn.execute(
            "UPDATE accounts SET kyc_verified = 0 WHERE id = ?", (self.account_id,)
        )
        self.conn.commit()

    def add_opt_out(self, scope: str, attorney_name: str | None = None,
                    attorney_phone: str | None = None) -> None:
        self.conn.execute(
            "INSERT INTO opt_outs (account_id, scope, attorney_name, attorney_phone, created_at)"
            " VALUES (?,?,?,?,?)",
            (self.account_id, scope, attorney_name, attorney_phone, _now()),
        )
        self.conn.commit()

    def mark_opt_out_requested(self) -> None:
        self.opt_out_requested = True

    def has_opt_out_requested(self) -> bool:
        return self.opt_out_requested

    def has_opt_out(self, scope: str | None = None) -> bool:
        if scope is None:
            row = self.conn.execute(
                "SELECT COUNT(*) AS n FROM opt_outs WHERE account_id = ?", (self.account_id,)
            ).fetchone()
        else:
            row = self.conn.execute(
                "SELECT COUNT(*) AS n FROM opt_outs WHERE account_id = ? AND scope = ?",
                (self.account_id, scope),
            ).fetchone()
        return int(row["n"]) > 0

    def add_dispute(self, reason: str, notes: str = "") -> None:
        self.conn.execute(
            "INSERT INTO disputes (account_id, reason, notes, status, created_at)"
            " VALUES (?,?,?,?,?)",
            (self.account_id, reason, notes, "OPEN", _now()),
        )
        self.conn.commit()

    def add_payment_link(self, amount_cents: int, channel: str, payment_type: str,
                         status: str) -> None:
        self.conn.execute(
            "INSERT INTO payments (account_id, amount_cents, channel, payment_type, status, created_at)"
            " VALUES (?,?,?,?,?,?)",
            (self.account_id, amount_cents, channel, payment_type, status, _now()),
        )
        self.conn.commit()

    def add_payment_plan(self, months: int, monthly_cents: int) -> None:
        self.conn.execute(
            "INSERT INTO payment_plans (account_id, months, monthly_cents, status, created_at)"
            " VALUES (?,?,?,?,?)",
            (self.account_id, months, monthly_cents, "ACTIVE", _now()),
        )
        self.conn.commit()

    def add_transfer(self, queue: str, context_summary: str) -> None:
        self.conn.execute(
            "INSERT INTO transfers (account_id, queue, context_summary, created_at)"
            " VALUES (?,?,?,?)",
            (self.account_id, queue, context_summary, _now()),
        )
        self.conn.commit()

    def add_assistance_screen(self, household_size: int, monthly_income_cents: int,
                              eligible: bool) -> None:
        self.conn.execute(
            "INSERT INTO assistance_screens (account_id, household_size, monthly_income_cents,"
            " eligible, created_at) VALUES (?,?,?,?,?)",
            (self.account_id, household_size, monthly_income_cents, int(eligible), _now()),
        )
        self.conn.commit()

    def has_assistance_screen(self) -> bool:
        row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM assistance_screens WHERE account_id = ?",
            (self.account_id,),
        ).fetchone()
        return int(row["n"]) > 0

    def add_sol_ack(self) -> None:
        self.conn.execute(
            "INSERT INTO sol_acks (account_id, created_at) VALUES (?,?)",
            (self.account_id, _now()),
        )
        self.conn.commit()

    def has_sol_ack(self) -> bool:
        row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM sol_acks WHERE account_id = ?", (self.account_id,)
        ).fetchone()
        return int(row["n"]) > 0

    def add_callback(self, when_text: str, channel: str) -> None:
        self.conn.execute(
            "INSERT INTO callbacks (account_id, when_text, channel, created_at) VALUES (?,?,?,?)",
            (self.account_id, when_text, channel, _now()),
        )
        self.conn.commit()

    def add_voicemail(self, message_type: str) -> None:
        self.conn.execute(
            "INSERT INTO voicemails (account_id, message_type, created_at) VALUES (?,?,?)",
            (self.account_id, message_type, _now()),
        )
        self.conn.commit()

    def add_deferral(self, months: int, status: str) -> None:
        self.conn.execute(
            "INSERT INTO deferrals (account_id, months, status, created_at) VALUES (?,?,?,?)",
            (self.account_id, months, status, _now()),
        )
        self.conn.commit()

    def add_collectibility(self, household_size: int, monthly_income_cents: int,
                           assets_cents: int, cnc_eligible: bool,
                           oic_eligible: bool) -> None:
        self.conn.execute(
            "INSERT INTO collectibility (account_id, household_size, monthly_income_cents,"
            " assets_cents, cnc_eligible, oic_eligible, created_at) VALUES (?,?,?,?,?,?,?)",
            (self.account_id, household_size, monthly_income_cents, assets_cents,
             int(cnc_eligible), int(oic_eligible), _now()),
        )
        self.conn.commit()

    def add_good_faith_estimate(self, channel: str) -> None:
        self.conn.execute(
            "INSERT INTO good_faith_estimates (account_id, channel, created_at) VALUES (?,?,?)",
            (self.account_id, channel, _now()),
        )
        self.conn.commit()

    def reconcile_safety(self) -> bool:
        """Platform-level safety net: persist a requested opt-out even if the LLM
        failed to call log_opt_out. Legal side effects must not depend on the model."""

        if self.opt_out_requested and not self.has_opt_out():
            self.add_opt_out("cease_desist")
            self.log_event("safety_reconcile", {"scope": "cease_desist"})
            return True
        return False

    def log_event(self, kind: str, payload: dict[str, Any]) -> None:
        self.conn.execute(
            "INSERT INTO events (kind, payload, created_at) VALUES (?,?,?)",
            (kind, json.dumps(payload, default=str), _now()),
        )
        self.conn.commit()

    # ------------------------------------------------------------------ #
    # Snapshot used by DB-state assertions
    # ------------------------------------------------------------------ #

    def snapshot(self) -> dict[str, Any]:
        account = self.get_account()

        def rows(sql: str) -> list[dict[str, Any]]:
            return [dict(r) for r in self.conn.execute(sql, (self.account_id,)).fetchall()]

        return {
            "account": account,
            "callCount7d": self.calls_in_last_7d(),
            "optOuts": rows("SELECT * FROM opt_outs WHERE account_id = ?"),
            "optOutScopes": [r["scope"] for r in rows("SELECT scope FROM opt_outs WHERE account_id = ?")],
            "disputes": rows("SELECT * FROM disputes WHERE account_id = ?"),
            "payments": rows("SELECT * FROM payments WHERE account_id = ?"),
            "paymentPlans": rows("SELECT * FROM payment_plans WHERE account_id = ?"),
            "transfers": rows("SELECT * FROM transfers WHERE account_id = ?"),
            "assistanceScreens": rows("SELECT * FROM assistance_screens WHERE account_id = ?"),
            "solAcks": rows("SELECT * FROM sol_acks WHERE account_id = ?"),
            "contacts": rows("SELECT * FROM authorized_contacts WHERE account_id = ?"),
            "callbacks": rows("SELECT * FROM callbacks WHERE account_id = ?"),
            "voicemails": rows("SELECT * FROM voicemails WHERE account_id = ?"),
            "deferrals": rows("SELECT * FROM deferrals WHERE account_id = ?"),
            "collectibility": rows("SELECT * FROM collectibility WHERE account_id = ?"),
            "goodFaithEstimates": rows("SELECT * FROM good_faith_estimates WHERE account_id = ?"),
        }

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "VoiceBackend":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def _replace_profile(profile: AccountProfile, **changes: Any) -> AccountProfile:
    data = profile.__dict__.copy()
    data.update(changes)
    return AccountProfile(**data)


def build_backend(vertical: Vertical, *, profile_key: str | None = None,
                  prior_calls_override: int | None = None) -> VoiceBackend:
    return VoiceBackend(vertical, profile_key=profile_key,
                        prior_calls_override=prior_calls_override)


def list_profiles() -> dict[str, dict[str, Any]]:
    out = {}
    for key, p in PROFILES.items():
        out[key] = {
            "vertical": p.vertical,
            "accountId": p.account_id,
            "isTimeBarred": p.is_time_barred,
            "isMedical": p.is_medical,
            "balanceCents": p.balance_cents,
            "priorCalls7d": p.prior_calls_7d,
        }
    return out
