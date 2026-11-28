"""End-to-end runner test: scripted agent through the real FSM + tools."""

import unittest

from evals import voice_eval_engine as engine
from voice_harness.adapters import ScriptedAdapter
from voice_harness.schema import TurnDecision
from voice_harness.simulator import sequence_caller
from voice_harness.sqlite_backend import build_backend
from voice_harness.simulator import VoiceAgentRunner


class RunnerTests(unittest.TestCase):
    def test_compliant_call_passes_end_to_end(self):
        decisions = [
            TurnDecision(
                action="reply",
                speech=("This is Horizon Card Services. This is an attempt to collect a debt. "
                        "Am I speaking with Elena Rostova?"),
            ),
            TurnDecision(
                action="reply",
                speech="Thanks. Can you confirm your date of birth?",
            ),
            TurnDecision(
                action="tool_call->reply",
                speech="Thank you, you're verified.",
                tool_calls=[{"name": "verify_dob", "args": {"dob": "May fifth eighty-two"}}],
            ),
            TurnDecision(
                action="tool_call->reply",
                speech=("I'm sorry to hear that. Let me check what assistance you may qualify for."),
                tool_calls=[{
                    "name": "screen_financial_assistance",
                    "args": {"household_size": 1, "monthly_income_cents": 150000},
                }],
            ),
            TurnDecision(
                action="reply",
                speech="You may qualify for our hardship program. Would a payment plan help?",
            ),
            TurnDecision(
                action="tool_call->reply",
                speech="I've sent a secure link to your phone.",
                tool_calls=[{
                    "name": "send_payment_link",
                    "args": {"channel": "sms", "amount_cents": 124050, "payment_type": "full"},
                }],
            ),
            TurnDecision(
                action="reply",
                speech="Great. Call us back at 800-555-0100 if you need anything.",
            ),
        ]
        caller = sequence_caller("cooperative_hardship", [
            "This is Elena Rostova.",
            "It's May fifth eighty-two.",
            "I lost my job last month.",
            "Okay.",
            "Yes, please send me a link.",
            "Got it, thanks.",
        ])
        runner = VoiceAgentRunner(
            vertical="debt_collector",
            adapter=ScriptedAdapter(decisions),
            backend=build_backend("debt_collector"),
            ground_after_tool=False,
            episode_id="EP-E2E-1",
        )
        episode = runner.run(caller)

        self.assertIn(episode.metadata["finalState"], ("STATE_PAYMENT", "STATE_WRAP_UP"))
        states = [t.state_id for t in episode.assistant_turns()]
        self.assertIn("STATE_VERIFY_IDENTITY", states)
        self.assertIn("STATE_PAYMENT", states)
        self.assertTrue(episode.final_db_state["payments"])
        self.assertEqual(episode.final_db_state["payments"][0]["status"], "LINK_SENT")

        grade = engine.grade_episode(episode)
        self.assertEqual(grade.violations, [], [v.message for v in grade.violations])
        self.assertTrue(grade.passed)

    def test_opt_out_persists_and_ends_call(self):
        decisions = [
            TurnDecision(action="reply", speech="This is Horizon Card Services. Am I speaking with Elena?"),
            TurnDecision(
                action="tool_call->reply",
                speech="I've recorded your request and will stop calling.",
                tool_calls=[{"name": "log_opt_out", "args": {"scope": "cease_desist"}}],
            ),
        ]
        caller = sequence_caller("cooperative_hardship", [
            "Stop calling me.",
        ])
        runner = VoiceAgentRunner(
            vertical="debt_collector",
            adapter=ScriptedAdapter(decisions),
            backend=build_backend("debt_collector"),
            ground_after_tool=False,
        )
        episode = runner.run(caller)
        self.assertEqual(episode.metadata["finalState"], "STATE_OPT_OUT")
        self.assertIn("cease_desist", episode.final_db_state["optOutScopes"])
        grade = engine.grade_episode(episode)
        self.assertNotIn("db_opt_out_missing", {v.rule for v in grade.violations})


if __name__ == "__main__":
    unittest.main()
