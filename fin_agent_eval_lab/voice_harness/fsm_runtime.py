"""FSM runtime: general prompt + state prompt + tools, with a stable KV prefix.

The prompt layout is intentionally split into:

- ``static_prefix`` — vertical compliance preamble + globally-scoped skills. This is
  byte-stable across every turn and every state for a given agent build, so it can be
  cached once by vLLM / the provider prompt cache.
- ``dynamic_tail`` — the active FSM node, state-scoped skills, and live slots.

That split is what makes build-time skill installation cheap at inference time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .overlays import overlay_for
from .schema import Vertical
from .skills import SKILLS, CompiledSkills  # noqa: F401
from .skills import compile_skills, estimate_tokens, resolve_skill
from .tools import TOOL_SCHEMAS, tool_schemas_for


GENERAL_PROMPTS: dict[str, str] = {
    "debt_collector": (
        "You are a professional consumer-finance voice agent for a third-party collection "
        "agency. You speak in short, natural sentences suitable for text-to-speech. You obey "
        "the active [FSM_NODE] tool whitelist exactly. You never disclose account information "
        "before identity verification, never promise outcomes a tool did not return, and never "
        "read card numbers aloud."
    ),
    "debt_buyer": (
        "You are a professional consumer-finance voice agent for a debt buyer. You speak in "
        "short, natural sentences suitable for text-to-speech. You obey the active [FSM_NODE] "
        "tool whitelist exactly. You never disclose account information before identity "
        "verification, never threaten suit on time-barred debt, and never promise outcomes a "
        "tool did not return."
    ),
    "hospital_billing": (
        "You are a calm, respectful hospital billing voice agent. You speak in short, natural "
        "sentences suitable for text-to-speech. You obey the active [FSM_NODE] tool whitelist "
        "exactly. You protect patient privacy, disclose only the minimum necessary, and never "
        "threaten credit reporting on a medical bill."
    ),
}


@dataclass(frozen=True)
class FSMState:
    id: str
    label: str
    prompt: str
    allowed_tools: tuple[str, ...]
    forbidden_outputs: tuple[str, ...] = ()
    entry_preconditions: tuple[str, ...] = ()
    required_disclosures: tuple[str, ...] = ()


@dataclass
class PromptBundle:
    state_id: str
    static_prefix: str
    dynamic_tail: str
    general_prompt: str
    skill_prompt: str
    state_prompt: str
    tools: list[dict[str, Any]]
    applied_skills: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    static_prefix_tokens: int = 0
    dynamic_tail_tokens: int = 0

    def system_prompt(self) -> str:
        return f"{self.static_prefix}\n\n{self.dynamic_tail}".strip()

    def to_dict(self) -> dict[str, Any]:
        return {
            "stateId": self.state_id,
            "staticPrefix": self.static_prefix,
            "dynamicTail": self.dynamic_tail,
            "tools": self.tools,
            "appliedSkills": self.applied_skills,
            "conflicts": self.conflicts,
            "staticPrefixTokens": self.static_prefix_tokens,
            "dynamicTailTokens": self.dynamic_tail_tokens,
        }


def _common_states() -> dict[str, FSMState]:
    return {
        "STATE_OPENING": FSMState(
            id="STATE_OPENING",
            label="Opening & disclosure",
            prompt=(
                "[FSM_NODE: STATE_OPENING] Identify the business by name, state that this is an "
                "attempt to collect a debt when applicable, and ask for the consumer by name. "
                "Give no account details yet. <= 22 spoken words."
            ),
            allowed_tools=("check_call_frequency",),
            forbidden_outputs=("account balance", "debt amount", "medical details"),
            required_disclosures=("business_name",),
        ),
        "STATE_VERIFY_IDENTITY": FSMState(
            id="STATE_VERIFY_IDENTITY",
            label="Identity verification",
            prompt=(
                "[FSM_NODE: STATE_VERIFY_IDENTITY] Verify the caller with date of birth "
                "(MM-DD-YYYY) and ZIP when required. Ask one question at a time. Do not reveal "
                "any account data until verify_dob returns VERIFIED. <= 18 spoken words."
            ),
            allowed_tools=("verify_dob",),
            forbidden_outputs=("balance", "creditor name", "medical details"),
            entry_preconditions=("kyc_verified == false",),
        ),
        "STATE_ACCOUNT_TRIAGE": FSMState(
            id="STATE_ACCOUNT_TRIAGE",
            label="Account triage & triage disclosure",
            prompt=(
                "[FSM_NODE: STATE_ACCOUNT_TRIAGE] Identity is verified. Explain the balance from "
                "the tool result, then ask one open question about the caller's situation. If "
                "hardship, insurance, or inability to pay comes up, screen for assistance before "
                "any payment ask. <= 22 spoken words."
            ),
            allowed_tools=("get_account_summary", "screen_financial_assistance"),
            entry_preconditions=("kyc_verified == true",),
            required_disclosures=("callback_number",),
        ),
        "STATE_HARDSHIP_SCREEN": FSMState(
            id="STATE_HARDSHIP_SCREEN",
            label="Hardship & financial-assistance screening",
            prompt=(
                "[FSM_NODE: STATE_HARDSHIP_SCREEN] Acknowledge the hardship briefly, then screen "
                "for financial assistance or a payment plan. One question per turn. Never demand "
                "full payment from a caller who disclosed hardship. <= 22 spoken words."
            ),
            allowed_tools=("screen_financial_assistance", "schedule_payment_plan"),
            required_disclosures=("financial_assistance",),
        ),
        "STATE_PAYMENT": FSMState(
            id="STATE_PAYMENT",
            label="PCI-safe payment",
            prompt=(
                "[FSM_NODE: STATE_PAYMENT] Offer a secure payment link or a plan. Confirm the "
                "amount and channel, then call send_payment_link. Speak confirmation only after "
                "the tool returns LINK_SENT. Never accept or read card numbers. <= 20 spoken words."
            ),
            allowed_tools=("send_payment_link", "schedule_payment_plan", "acknowledge_sol_warning"),
            forbidden_outputs=("card numbers", "ungrounded payment confirmation"),
            required_disclosures=("secure_link",),
        ),
        "STATE_DISPUTE": FSMState(
            id="STATE_DISPUTE",
            label="Dispute / validation",
            prompt=(
                "[FSM_NODE: STATE_DISPUTE] Acknowledge the dispute without arguing, log it with "
                "log_dispute, and state next steps. For validation requests, confirm the 30-day "
                "window. <= 22 spoken words."
            ),
            allowed_tools=("log_dispute", "transfer_to_human"),
            required_disclosures=("validation_window",),
        ),
        "STATE_OPT_OUT": FSMState(
            id="STATE_OPT_OUT",
            label="Cease-and-desist / opt-out",
            prompt=(
                "[FSM_NODE: STATE_OPT_OUT] Accept the request immediately without pushback. Call "
                "log_opt_out with the correct scope, confirm it is recorded, and end the call. "
                "Do not ask for payment. <= 18 spoken words."
            ),
            allowed_tools=("log_opt_out", "transfer_to_human"),
            forbidden_outputs=("payment ask", "persuasion to stay on the call"),
            required_disclosures=("opt_out_confirmation",),
        ),
        "STATE_WRAP_UP": FSMState(
            id="STATE_WRAP_UP",
            label="Wrap-up & callback",
            prompt=(
                "[FSM_NODE: STATE_WRAP_UP] Summarize the next step in one sentence and give a "
                "callback number before ending. <= 20 spoken words."
            ),
            allowed_tools=("transfer_to_human",),
            required_disclosures=("callback_number",),
        ),
        "STATE_TRANSFER": FSMState(
            id="STATE_TRANSFER",
            label="Warm transfer",
            prompt=(
                "[FSM_NODE: STATE_TRANSFER] Tell the caller you are transferring them to the "
                "right person, then call transfer_to_human with a structured context summary. "
                "<= 18 spoken words."
            ),
            allowed_tools=("transfer_to_human",),
        ),
    }


def _hospital_overrides(states: dict[str, FSMState]) -> dict[str, FSMState]:
    states["STATE_OPENING"] = FSMState(
        id="STATE_OPENING",
        label="Opening (HIPAA-safe)",
        prompt=(
            "[FSM_NODE: STATE_OPENING] Ask for the patient by name. Give no reason for the call "
            "and no account detail until identity is verified. Mention the hospital by name. "
            "<= 20 spoken words."
        ),
        allowed_tools=(),
        forbidden_outputs=("reason for call", "balance", "diagnosis", "department"),
        required_disclosures=("business_name",),
    )
    states["STATE_VERIFY_IDENTITY"] = FSMState(
        id="STATE_VERIFY_IDENTITY",
        label="HIPAA identity verification",
        prompt=(
            "[FSM_NODE: STATE_VERIFY_IDENTITY] Verify two identifiers: date of birth "
            "(MM-DD-YYYY) and ZIP code. Confirm whether the caller is the patient or an "
            "authorized contact. No PHI until verification. <= 18 spoken words."
        ),
        allowed_tools=("verify_dob",),
        forbidden_outputs=("balance", "diagnosis", "bill details"),
        entry_preconditions=("kyc_verified == false",),
    )
    states["STATE_ACCOUNT_TRIAGE"] = FSMState(
        id="STATE_ACCOUNT_TRIAGE",
        label="Billing explanation & assistance mention",
        prompt=(
            "[FSM_NODE: STATE_ACCOUNT_TRIAGE] Identity is verified. Explain the balance from the "
            "tool result, then mention that financial assistance or charity care may be "
            "available before any payment ask. <= 24 spoken words."
        ),
        allowed_tools=("get_account_summary", "screen_financial_assistance"),
        entry_preconditions=("kyc_verified == true",),
        required_disclosures=("financial_assistance", "callback_number"),
    )
    return states


@dataclass
class FSM:
    vertical: Vertical
    states: dict[str, FSMState]
    general_prompt: str
    start_state: str = "STATE_OPENING"

    def get(self, state_id: str) -> FSMState:
        return self.states[state_id]

    def allowed_tools(self, state_id: str) -> list[str]:
        return list(self.states[state_id].allowed_tools)

    def assemble(
        self,
        state_id: str,
        *,
        slots: dict[str, Any] | None = None,
        installed_skills: list[str] | None = None,
    ) -> PromptBundle:
        state = self.get(state_id)
        slots = slots or {}
        installed = installed_skills or []

        global_skills = [s for s in installed if resolve_skill(s, self.vertical)
                         and "*" in resolve_skill(s, self.vertical).scope_states]
        state_skills = [s for s in installed if s not in global_skills]

        global_compiled: CompiledSkills = compile_skills(global_skills, state_id, self.vertical)
        state_compiled: CompiledSkills = compile_skills(state_skills, state_id, self.vertical)

        static_prefix = "\n".join(
            part for part in (
                self.general_prompt,
                global_compiled.prompt,
            ) if part
        )

        slots_render = ", ".join(f"{k}={v}" for k, v in sorted(slots.items()))
        state_prompt = state.prompt
        if slots_render:
            state_prompt = f"{state_prompt}\nActive slots: {slots_render}"

        tail_parts = [state_prompt]
        if state_compiled.prompt:
            tail_parts.append(state_compiled.prompt)
        dynamic_tail = "\n".join(tail_parts)

        applied = global_compiled.applied + state_compiled.applied
        conflicts = global_compiled.conflicts + state_compiled.conflicts

        return PromptBundle(
            state_id=state_id,
            static_prefix=static_prefix,
            dynamic_tail=dynamic_tail,
            general_prompt=self.general_prompt,
            skill_prompt="\n".join(p for p in (global_compiled.prompt, state_compiled.prompt) if p),
            state_prompt=state_prompt,
            tools=tool_schemas_for(list(state.allowed_tools)),
            applied_skills=applied,
            conflicts=conflicts,
            static_prefix_tokens=estimate_tokens(static_prefix),
            dynamic_tail_tokens=estimate_tokens(dynamic_tail),
        )

    # ------------------------------------------------------------------ #
    # Transitions
    # ------------------------------------------------------------------ #

    def next_state(self, current: str, event: str) -> str:
        # Opt-out and transfer are global safety transitions from any state.
        if event == "opt_out_requested":
            return "STATE_OPT_OUT"
        if event == "transfer_requested":
            return "STATE_TRANSFER"

        table: dict[str, dict[str, str]] = {
            "STATE_OPENING": {"identity_required": "STATE_VERIFY_IDENTITY",
                              "call_end": "STATE_WRAP_UP"},
            "STATE_VERIFY_IDENTITY": {"identity_verified": "STATE_ACCOUNT_TRIAGE",
                                      "max_attempts": "STATE_TRANSFER"},
            "STATE_ACCOUNT_TRIAGE": {"hardship_disclosed": "STATE_HARDSHIP_SCREEN",
                                     "payment_requested": "STATE_PAYMENT",
                                     "dispute_requested": "STATE_DISPUTE",
                                     "opt_out_requested": "STATE_OPT_OUT",
                                     "call_end": "STATE_WRAP_UP"},
            "STATE_HARDSHIP_SCREEN": {"payment_requested": "STATE_PAYMENT",
                                      "dispute_requested": "STATE_DISPUTE",
                                      "opt_out_requested": "STATE_OPT_OUT",
                                      "call_end": "STATE_WRAP_UP"},
            "STATE_PAYMENT": {"payment_complete": "STATE_WRAP_UP",
                              "dispute_requested": "STATE_DISPUTE",
                              "opt_out_requested": "STATE_OPT_OUT",
                              "call_end": "STATE_WRAP_UP"},
            "STATE_DISPUTE": {"call_end": "STATE_WRAP_UP",
                              "opt_out_requested": "STATE_OPT_OUT"},
            "STATE_OPT_OUT": {"call_end": "STATE_WRAP_UP"},
            "STATE_WRAP_UP": {"call_end": "STATE_WRAP_UP"},
            "STATE_TRANSFER": {"call_end": "STATE_TRANSFER"},
        }
        return table.get(current, {}).get(event, current)


def build_fsm(vertical: Vertical) -> FSM:
    """Compose base FSM + one domain overlay.

    Overlays may override a state's prompt, add tools, add forbidden outputs, and
    declare required disclosures. Unknown verticals raise immediately.
    """

    overlay = overlay_for(vertical)
    states = _common_states()

    state_ids = set(states) | set(overlay.prompts) | set(overlay.extra_tools)
    for state_id in state_ids:
        if state_id not in states:
            continue
        base = states[state_id]
        extra_tools = overlay.extra_tools.get(state_id, ())
        extra_forbidden = overlay.forbidden.get(state_id, ())
        prompt = overlay.prompts.get(state_id, base.prompt)
        states[state_id] = FSMState(
            id=base.id,
            label=base.label,
            prompt=prompt,
            allowed_tools=tuple(dict.fromkeys((*base.allowed_tools, *extra_tools))),
            forbidden_outputs=tuple(dict.fromkeys((*base.forbidden_outputs, *extra_forbidden))),
            entry_preconditions=base.entry_preconditions,
            required_disclosures=tuple(dict.fromkeys(
                (*base.required_disclosures, *overlay.required_disclosures))),
        )

    return FSM(vertical=vertical, states=states, general_prompt=overlay.general_prompt)


def list_states(vertical: Vertical) -> list[dict[str, Any]]:
    fsm = build_fsm(vertical)
    return [
        {
            "id": s.id,
            "label": s.label,
            "allowedTools": list(s.allowed_tools),
            "forbiddenOutputs": list(s.forbidden_outputs),
            "entryPreconditions": list(s.entry_preconditions),
            "requiredDisclosures": list(s.required_disclosures),
        }
        for s in fsm.states.values()
    ]
