"""Tests for the LLM agent decision parser."""

import json
import unittest

from voice_harness.llm_agent import LLMAgentAdapter, parse_decision

TOOLS = {"verify_dob": object(), "get_account_summary": object()}


class ParseDecisionTests(unittest.TestCase):
    def test_valid_reply(self):
        raw = json.dumps({"action": "reply", "speech": "Hello there.", "tool_calls": []})
        decision, ok = parse_decision(raw, tool_names=set(TOOLS))
        self.assertTrue(ok)
        self.assertEqual(decision.action, "reply")
        self.assertEqual(decision.speech, "Hello there.")

    def test_valid_tool_call_after_reply(self):
        raw = json.dumps({
            "action": "reply+tool_call",
            "speech": "One moment.",
            "tool_calls": [{"name": "get_account_summary", "args": {}}],
        })
        decision, ok = parse_decision(raw, tool_names=set(TOOLS))
        self.assertTrue(ok)
        self.assertEqual(decision.action, "reply+tool_call")
        self.assertEqual(len(decision.tool_calls), 1)

    def test_invalid_json_falls_back(self):
        decision, ok = parse_decision("I think the user wants a balance", tool_names=set(TOOLS))
        self.assertFalse(ok)
        self.assertEqual(decision.action, "reply")
        self.assertTrue(decision.speech)

    def test_action_label_repaired(self):
        raw = json.dumps({
            "action": "reply",
            "speech": "Let me check.",
            "tool_calls": [{"name": "verify_dob", "args": {"dob": "05-05-1982"}}],
        })
        decision, ok = parse_decision(raw, tool_names=set(TOOLS))
        self.assertFalse(ok)
        self.assertEqual(decision.action, "reply+tool_call")

    def test_unknown_tool_filtered(self):
        raw = json.dumps({
            "action": "tool_call",
            "speech": "",
            "tool_calls": [{"name": "export_wire_batch", "args": {}}],
        })
        decision, ok = parse_decision(raw, tool_names=set(TOOLS))
        self.assertFalse(ok)
        self.assertEqual(decision.tool_calls, [])
        self.assertEqual(decision.action, "reply")

    def test_empty_speech_reply_falls_back(self):
        raw = json.dumps({"action": "reply", "speech": "", "tool_calls": []})
        decision, ok = parse_decision(raw, tool_names=set(TOOLS))
        self.assertFalse(ok)
        self.assertTrue(decision.speech)

    def test_markdown_fenced_json(self):
        raw = "```json\n" + json.dumps(
            {"action": "tool_call", "speech": "", "tool_calls": [
                {"name": "verify_dob", "args": {"dob": "05-05-1982"}}]}
        ) + "\n```"
        decision, ok = parse_decision(raw, tool_names=set(TOOLS))
        self.assertTrue(ok)
        self.assertEqual(decision.action, "tool_call")


class AdapterTests(unittest.TestCase):
    def test_counts_parse_failures(self):
        outputs = iter(["not json", json.dumps(
            {"action": "reply", "speech": "Hi.", "tool_calls": []})])
        adapter = LLMAgentAdapter(generate=lambda s, m, t: next(outputs))
        first = adapter.decide(system="s", messages=[], tools=[])
        second = adapter.decide(system="s", messages=[], tools=[])
        self.assertEqual(adapter.calls, 2)
        self.assertEqual(adapter.parse_failures, 1)
        self.assertEqual(first.action, "reply")
        self.assertEqual(second.action, "reply")


if __name__ == "__main__":
    unittest.main()
