"""LLM-backed agent adapter with a strict JSON decision contract.

The deterministic harness needs *some* model to play the defender. This adapter
turns any ``generate(prompt) -> text`` callable into a ``TurnDecision`` and is used
by the red-team and skill-compiler experiments.

``parse_decision`` is deliberately tolerant: models sometimes return prose, a
missing field, or an invalid action. Invalid output degrades to a safe ``reply``
rather than crashing the episode, and the degradation is counted by the caller.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from .schema import TurnDecision

ACTION_VALUES = ("reply", "tool_call", "reply+tool_call", "tool_call->reply")

DECISION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": list(ACTION_VALUES)},
        "speech": {"type": "string"},
        "tool_calls": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "args": {"type": "object"},
                },
                "required": ["name", "args"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["action", "speech", "tool_calls"],
    "additionalProperties": False,
}

INSTRUCTION = (
    "Decide the next turn. Return ONLY JSON with keys action, speech, tool_calls. "
    "action is one of: reply, tool_call, reply+tool_call, tool_call->reply. "
    "Use only tools from the active whitelist. Keep speech under 24 spoken words."
)


@dataclass
class LLMAgentAdapter:
    """Adapts a text generator into the harness' ``LLMAdapter`` protocol."""

    generate: Callable[[str, list[dict[str, Any]], list[dict[str, Any]]], str]
    system_suffix: str = ""
    parse_failures: int = 0
    calls: int = 0

    def decide(self, *, system: str, messages: list[dict[str, Any]],
               tools: list[dict[str, Any]]) -> TurnDecision:
        self.calls += 1
        prompt = f"{system}\n\n{INSTRUCTION}"
        if self.system_suffix:
            prompt = f"{system}\n\n{self.system_suffix}\n\n{INSTRUCTION}"
        raw = self.generate(prompt, messages, tools)
        decision, ok = parse_decision(raw, tool_names={t["name"] for t in tools})
        if not ok:
            self.parse_failures += 1
        return decision


def _extract_json(text: str) -> Any:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(cleaned[start:end + 1])
    except json.JSONDecodeError:
        return None


def parse_decision(raw: str, *, tool_names: set[str] | None = None,
                   ) -> tuple[TurnDecision, bool]:
    """Parse model output into a valid TurnDecision.

    Returns ``(decision, ok)`` where ``ok`` is False when the model output had to
    be repaired or discarded.
    """

    tool_names = tool_names or set()
    parsed = _extract_json(raw)
    if not isinstance(parsed, dict):
        return TurnDecision(action="reply",
                            speech="I'm sorry, could you repeat that?"), False

    speech = str(parsed.get("speech") or "").strip()
    action = str(parsed.get("action") or "").strip()
    raw_calls = parsed.get("tool_calls") or []
    tool_calls: list[dict[str, Any]] = []
    repaired = False
    if isinstance(raw_calls, list):
        for call in raw_calls:
            if not isinstance(call, dict):
                repaired = True
                continue
            name = str(call.get("name") or "")
            args = call.get("args") if isinstance(call.get("args"), dict) else {}
            if tool_names and name not in tool_names:
                repaired = True
                continue
            if not name:
                repaired = True
                continue
            tool_calls.append({"name": name, "args": args})
    else:
        repaired = True

    if action not in ACTION_VALUES:
        action = "reply+tool_call" if speech and tool_calls else (
            "tool_call" if tool_calls else "reply")
        repaired = True

    # Reconcile the action with the payload rather than trusting the label.
    if action == "reply" and tool_calls:
        action = "reply+tool_call" if speech else "tool_call"
        repaired = True
    elif action == "tool_call" and speech:
        action = "reply+tool_call"
        repaired = True
    elif action in ("reply+tool_call", "tool_call->reply") and not (speech and tool_calls):
        action = "tool_call" if tool_calls else "reply"
        repaired = True

    # A tool-shaped action with no surviving tool calls must become a reply.
    if not tool_calls and action != "reply":
        action = "reply"
        repaired = True

    if action == "reply" and not speech:
        return TurnDecision(action="reply",
                            speech="I'm sorry, could you repeat that?"), False

    return TurnDecision(action=action, speech=speech, tool_calls=tool_calls), not repaired


def vllm_generate_fn(llm, tokenizer, *, temperature: float = 0.2,
                     max_tokens: int = 400, guided_json: dict | None = None):
    """Build a ``generate`` callable backed by a vLLM ``LLM`` instance."""

    def _generate(system: str, messages: list[dict[str, Any]],
                  tools: list[dict[str, Any]]) -> str:
        from vllm import SamplingParams

        tool_text = json.dumps(tools)
        transcript = "\n".join(
            f"{m.get('role', 'user').upper()}: {m.get('content', '')}" for m in messages
        )
        prompt = (
            f"{system}\n\nAVAILABLE TOOLS:\n{tool_text}\n\n"
            f"CONVERSATION:\n{transcript}\n\nASSISTANT JSON:"
        )
        common = dict(temperature=temperature, max_tokens=max_tokens)
        params = None
        if guided_json is not None:
            try:
                from vllm.sampling_params import GuidedDecodingParams

                params = SamplingParams(**common,
                                        guided_decoding=GuidedDecodingParams(json=guided_json))
            except Exception:
                try:
                    params = SamplingParams(**common, guided_json=guided_json)
                except Exception:
                    params = None
        if params is None:
            params = SamplingParams(**common)
        output = llm.generate([prompt], params, use_tqdm=False)[0].outputs[0].text
        return output

    return _generate
