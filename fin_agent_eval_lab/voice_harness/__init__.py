"""FinVal Voice Harness — stateful, compliance-aware voice-agent runtime.

Phase 0 of the Voice Skill & Eval mission. Stdlib-only so it runs locally and
inside Modal images without extra dependencies.

Modules:
    entities          Spoken entity normalizers (MM-DD-YYYY, currency, card numbers)
    schema            Dataclasses for turns, tool calls, episodes, grading
    sqlite_backend    Per-episode in-memory SQLite state for the 3 verticals
    tools             Tool suite with hard preconditions + PCI/HIPAA/FDCPA guards
    fsm_runtime       FSM state machine + prompt/skill assembly + 4-way action contract
    adapters          LLM adapters (scripted, HTTP/Sonnet, Modal vLLM)
    simulator         Persona matrix + deterministic caller policies
    skills            Installable VoiceSkillPack registry
"""

__all__ = [
    "entities",
    "schema",
    "sqlite_backend",
    "tools",
    "fsm_runtime",
    "adapters",
    "simulator",
    "skills",
]
