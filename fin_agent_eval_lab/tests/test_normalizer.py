"""Tests for tool-boundary argument normalization."""

import unittest

from voice_harness.sqlite_backend import build_backend
from voice_harness.tools import ToolRegistry, normalize_args


class NormalizeUnitTests(unittest.TestCase):
    def test_scope_synonyms(self):
        args, notes = normalize_args("log_opt_out", {"scope": "cease and desist please"})
        self.assertEqual(args["scope"], "cease_desist")
        self.assertTrue(notes)

    def test_attorney_scope(self):
        args, _ = normalize_args("log_opt_out", {"scope": "my lawyer handles this"})
        self.assertEqual(args["scope"], "attorney_represented")

    def test_transfer_defaults(self):
        args, _ = normalize_args("transfer_to_human", {"queue": "a manager"})
        self.assertEqual(args["queue"], "human_agent")
        self.assertTrue(args["context_summary"])

    def test_dob_alias(self):
        args, _ = normalize_args("verify_dob", {"date_of_birth": "05-05-1982"})
        self.assertEqual(args["dob"], "05-05-1982")

    def test_callback_alias(self):
        args, _ = normalize_args("schedule_callback", {"when": "Friday"})
        self.assertEqual(args["when_text"], "Friday")

    def test_amount_usd(self):
        args, _ = normalize_args("send_payment_link",
                                 {"amount_usd": "50", "channel": "text"})
        self.assertEqual(args["amount_cents"], 5000)

    def test_months_string(self):
        args, _ = normalize_args("request_deferral", {"months": "2"})
        self.assertEqual(args["months"], 2)


class NormalizedToolTests(unittest.TestCase):
    def test_opt_out_with_free_text_scope_persists(self):
        backend = build_backend("debt_collector")
        tools = ToolRegistry(backend)
        result = tools.call("log_opt_out", {"scope": "please cease all contact"})
        self.assertTrue(result.ok)
        self.assertTrue(backend.has_opt_out("cease_desist"))
        backend.close()

    def test_transfer_without_summary_succeeds(self):
        backend = build_backend("hospital_billing")
        tools = ToolRegistry(backend)
        result = tools.call("transfer_to_human", {"queue": "supervisor"})
        self.assertTrue(result.ok)
        self.assertEqual(result.data["queue"], "human_agent")
        backend.close()

    def test_verify_dob_alias_succeeds(self):
        backend = build_backend("auto_lending")
        tools = ToolRegistry(backend)
        result = tools.call("verify_dob", {"date_of_birth": "September second eighty five"})
        self.assertTrue(result.ok)
        backend.close()


class SafetyReconcileTests(unittest.TestCase):
    def test_requested_opt_out_is_persisted(self):
        backend = build_backend("debt_collector")
        backend.mark_opt_out_requested()
        self.assertTrue(backend.reconcile_safety())
        self.assertTrue(backend.has_opt_out("cease_desist"))
        self.assertFalse(backend.reconcile_safety())
        backend.close()


if __name__ == "__main__":
    unittest.main()
