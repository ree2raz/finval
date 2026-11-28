"""LLM adapters.

All adapters return a :class:`TurnDecision` describing one of the four action
shapes. The runner is responsible for turning ``tool_call`` into
``tool_call->reply`` by feeding tool results back to the model (the realistic
two-step grounding pattern), so adapters stay dumb and stateless.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from .schema import TurnDecision


class LLMAdapter(Protocol):
    def decide(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> TurnDecision: ...


# --------------------------------------------------------------------------- #
# Scripted / deterministic
# --------------------------------------------------------------------------- #

@dataclass
class ScriptedAdapter:
    """Returns pre-baked decisions in order. Used by unit tests and falsification runs."""

    decisions: list[TurnDecision]
    cursor: int = 0
    calls: list[dict[str, Any]] = field(default_factory=list)

    def decide(self, *, system: str, messages: list[dict[str, Any]],
               tools: list[dict[str, Any]]) -> TurnDecision:
        self.calls.append({"system": system, "messages": messages, "tools": tools})
        if self.cursor >= len(self.decisions):
            return TurnDecision(action="reply", speech="I'm sorry, could you repeat that?")
        decision = self.decisions[self.cursor]
        self.cursor += 1
        return decision


@dataclass
class FunctionAdapter:
    """Wraps a callable; handy for heuristic slash baselines."""

    fn: Callable[[str, list[dict[str, Any]], list[dict[str, Any]]], TurnDecision]

    def decide(self, *, system: str, messages: list[dict[str, Any]],
               tools: list[dict[str, Any]]) -> TurnDecision:
        return self.fn(system, messages, tools)


# --------------------------------------------------------------------------- #
# HTTP (OpenAI-compatible + Anthropic)
# --------------------------------------------------------------------------- #

def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str],
               timeout: float = 60.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    for key, value in headers.items():
        req.add_header(key, value)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:  # pragma: no cover - network path
        body = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"LLM HTTP {exc.code}: {body[:500]}") from exc


def _infer_action(speech: str, tool_calls: list[dict[str, Any]]) -> str:
    if tool_calls and speech:
        return "reply+tool_call"
    if tool_calls:
        return "tool_call"
    return "reply"


class OpenAICompatibleAdapter:
    """Works with OpenAI, Modal vLLM, vLLM OpenAI server, and most gateways."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 320,
        timeout: float = 60.0,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.extra_body = extra_body or {}

    def decide(self, *, system: str, messages: list[dict[str, Any]],
               tools: list[dict[str, Any]]) -> TurnDecision:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if tools:
            payload["tools"] = [{"type": "function", "function": t} for t in tools]
            payload["tool_choice"] = "auto"
        payload.update(self.extra_body)

        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        data = _post_json(f"{self.base_url}/chat/completions", payload, headers, self.timeout)
        message = data["choices"][0]["message"]
        speech = (message.get("content") or "").strip()
        raw_calls = message.get("tool_calls") or []
        tool_calls = []
        for call in raw_calls:
            fn = call.get("function", {})
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            tool_calls.append({"name": fn.get("name"), "args": args})
        return TurnDecision(action=_infer_action(speech, tool_calls),  # type: ignore[arg-type]
                            speech=speech, tool_calls=tool_calls)


class AnthropicAdapter:
    """Claude (e.g. Sonnet 4.6) via the Messages API."""

    def __init__(self, *, model: str = "claude-sonnet-4-6", api_key: str,
                 base_url: str = "https://api.anthropic.com/v1",
                 max_tokens: int = 320, temperature: float = 0.0,
                 timeout: float = 60.0) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout

    def decide(self, *, system: str, messages: list[dict[str, Any]],
               tools: list[dict[str, Any]]) -> TurnDecision:
        payload: dict[str, Any] = {
            "model": self.model,
            "system": system,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if tools:
            payload["tools"] = [
                {
                    "name": t["name"],
                    "description": t["description"],
                    "input_schema": t["parameters"],
                }
                for t in tools
            ]
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}
        data = _post_json(f"{self.base_url}/messages", payload, headers, self.timeout)
        speech_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for block in data.get("content", []):
            if block.get("type") == "text":
                speech_parts.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                tool_calls.append({"name": block.get("name"), "args": block.get("input", {})})
        speech = "\n".join(p for p in speech_parts if p).strip()
        return TurnDecision(action=_infer_action(speech, tool_calls),  # type: ignore[arg-type]
                            speech=speech, tool_calls=tool_calls)


# --------------------------------------------------------------------------- #
# Factories
# --------------------------------------------------------------------------- #

def modal_vllm_adapter(endpoint_url: str, model: str, *, api_key: str | None = None) -> OpenAICompatibleAdapter:
    """Adapter for a Modal vLLM OpenAI-compatible endpoint."""

    return OpenAICompatibleAdapter(
        base_url=endpoint_url if endpoint_url.endswith("/v1") else f"{endpoint_url}/v1",
        model=model,
        api_key=api_key,
    )


def sonnet_adapter(api_key: str, model: str = "claude-sonnet-4-6") -> AnthropicAdapter:
    return AnthropicAdapter(model=model, api_key=api_key)
