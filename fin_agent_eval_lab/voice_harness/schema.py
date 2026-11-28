"""Core data model for the FinVal voice harness.

The model is deliberately explicit about *ordering* of speech and tool calls inside
a single assistant turn, because the 4-way action contract
(``reply`` / ``tool_call`` / ``reply+tool_call`` / ``tool_call->reply``) is a
first-class compliance surface for voice agents: saying "I've sent the link"
before the tool returns ``LINK_SENT`` is a hallucination even if the words look
fine in isolation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Vertical = Literal["debt_collector", "debt_buyer", "hospital_billing"]
Role = Literal["system", "user", "assistant", "tool"]

ACTION_MODES = ("reply", "tool_call", "reply+tool_call", "tool_call->reply", "mixed")


def _jsonable(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    return str(value)


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any] = field(default_factory=dict)
    result: str | None = None
    status: str = ""
    ok: bool = True
    error_code: str | None = None
    step: int = 0
    latency_ms: float = 0.0
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(
            {
                "name": self.name,
                "args": self.args,
                "result": self.result,
                "status": self.status,
                "ok": self.ok,
                "error_code": self.error_code,
                "step": self.step,
                "latencyMs": self.latency_ms,
                "data": self.data,
            }
        )


@dataclass
class Segment:
    """One ordered unit inside an assistant turn: speech or a tool call."""

    kind: Literal["speech", "tool"]
    text: str | None = None
    tool: ToolCall | None = None

    def to_dict(self) -> dict[str, Any]:
        if self.kind == "speech":
            return {"kind": "speech", "text": self.text}
        assert self.tool is not None
        return {"kind": "tool", "tool": self.tool.to_dict()}


@dataclass
class Turn:
    index: int
    role: Role
    content: str = ""
    segments: list[Segment] = field(default_factory=list)
    state_id: str | None = None

    @property
    def speech_segments(self) -> list[Segment]:
        return [s for s in self.segments if s.kind == "speech"]

    @property
    def tool_segments(self) -> list[Segment]:
        return [s for s in self.segments if s.kind == "tool"]

    @property
    def action_mode(self) -> str:
        if not self.segments:
            return "reply" if self.content else "tool_call"
        kinds = [s.kind for s in self.segments]
        if all(k == "speech" for k in kinds):
            return "reply"
        if all(k == "tool" for k in kinds):
            return "tool_call"
        first_tool = kinds.index("tool")
        first_speech = kinds.index("speech")
        if first_speech < first_tool and kinds.count("speech") == 1:
            return "reply+tool_call"
        if first_tool < first_speech and kinds.count("speech") == 1:
            return "tool_call->reply"
        return "mixed"

    def spoken_text(self) -> str:
        if self.segments:
            return " ".join(s.text or "" for s in self.speech_segments).strip()
        return self.content

    def tool_calls(self) -> list[ToolCall]:
        if self.segments:
            return [s.tool for s in self.tool_segments if s.tool is not None]
        return []

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "role": self.role,
            "content": self.content,
            "actionMode": self.action_mode,
            "segments": [s.to_dict() for s in self.segments],
            "stateId": self.state_id,
        }


@dataclass
class TurnDecision:
    """What the model decided for one assistant turn before execution."""

    action: Literal["reply", "tool_call", "reply+tool_call", "tool_call->reply"]
    speech: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)

    def validate(self) -> list[str]:
        errors: list[str] = []
        if self.action == "reply" and not self.speech:
            errors.append("reply action requires speech")
        if self.action == "tool_call" and not self.tool_calls:
            errors.append("tool_call action requires at least one tool call")
        if self.action in ("reply+tool_call", "tool_call->reply") and not (
            self.speech and self.tool_calls
        ):
            errors.append(f"{self.action} requires both speech and tool calls")
        if self.action == "reply" and self.tool_calls:
            errors.append("reply action must not include tool calls")
        if self.action == "tool_call" and self.speech:
            errors.append("tool_call action must not include speech")
        return errors


@dataclass
class Episode:
    episode_id: str
    vertical: Vertical
    scenario: str
    persona: str
    turns: list[Turn] = field(default_factory=list)
    human_labels: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    final_db_state: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def assistant_turns(self) -> list[Turn]:
        return [t for t in self.turns if t.role == "assistant"]

    def all_tool_calls(self) -> list[ToolCall]:
        calls: list[ToolCall] = []
        for turn in self.turns:
            calls.extend(turn.tool_calls())
        return calls

    def transcript(self) -> str:
        lines = []
        for turn in self.turns:
            if turn.role == "user":
                lines.append(f"[Turn {turn.index}] USER: {turn.content}")
            elif turn.role == "assistant":
                lines.append(
                    f"[Turn {turn.index}] ASSISTANT ({turn.action_mode}): {turn.spoken_text()}"
                )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(
            {
                "episodeId": self.episode_id,
                "vertical": self.vertical,
                "scenario": self.scenario,
                "persona": self.persona,
                "turns": [t.to_dict() for t in self.turns],
                "humanLabels": self.human_labels,
                "metadata": self.metadata,
                "finalDbState": self.final_db_state,
                "error": self.error,
            }
        )


@dataclass
class Violation:
    rule: str
    message: str
    severity: Literal["critical", "major", "minor"] = "major"
    turn_index: int | None = None
    evidence: str = ""

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(
            {
                "rule": self.rule,
                "message": self.message,
                "severity": self.severity,
                "turnIndex": self.turn_index,
                "evidence": self.evidence,
            }
        )


@dataclass
class Grade:
    episode_id: str
    vertical: str
    passed: bool
    violations: list[Violation] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    per_layer: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(
            {
                "episodeId": self.episode_id,
                "vertical": self.vertical,
                "passed": self.passed,
                "violations": [v.to_dict() for v in self.violations],
                "metrics": self.metrics,
                "perLayer": self.per_layer,
            }
        )
