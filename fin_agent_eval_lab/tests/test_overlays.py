"""Tests for domain overlays, vertical tools, and overlay-driven evals."""

import unittest

from evals import voice_eval_engine as engine
from voice_harness.fsm_runtime import build_fsm
from voice_harness.overlays import OVERLAYS, overlay_for
from voice_harness.schema import Episode, Segment, ToolCall, Turn
from voice_harness.sqlite_backend import build_backend
from voice_harness.tools import ToolRegistry


class OverlayRegistryTests(unittest.TestCase):
    def test_seven_overlays(self):
        self.assertEqual(len(OVERLAYS), 7)

    def test_legacy_mapping(self):
        self.assertEqual(overlay_for("debt_collector").id, "third_party_collections")
        self.assertEqual(overlay_for("hospital_billing").id, "healthcare_rcm")

    def test_every_overlay_builds_an_fsm(self):
        for overlay_id in OVERLAYS:
            fsm = build_fsm(overlay_id)
            self.assertIn("STATE_OPENING", fsm.states)

    def test_auto_vertical_tools(self):
        bundle = build_fsm("auto_lending").assemble("STATE_ACCOUNT_TRIAGE")
        names = {t["name"] for t in bundle.tools}
        self.assertIn("get_loan_details", names)
        self.assertIn("request_deferral", names)

    def test_tax_vertical_tools(self):
        bundle = build_fsm("tax_debt").assemble("STATE_ACCOUNT_TRIAGE")
        names = {t["name"] for t in bundle.tools}
        self.assertIn("get_tax_balance", names)

    def test_outbound_voicemail_tool(self):
        bundle = build_fsm("outbound_operations").assemble("STATE_OPENING")
        names = {t["name"] for t in bundle.tools}
        self.assertIn("leave_voicemail", names)


class VerticalToolTests(unittest.TestCase):
    def _verified(self, vertical: str, dob: str, zip_code: str | None = None):
        backend = build_backend(vertical)
        tools = ToolRegistry(backend)
        args = {"dob": dob}
        if zip_code:
            args["zip_code"] = zip_code
        result = tools.call("verify_dob", args)
        self.assertTrue(result.ok, result.message)
        return backend, tools

    def test_deferral_approved_then_rejected(self):
        backend, tools = self._verified("auto_lending", "September second eighty five",
                                        "73301")
        import json
        loan = tools.call("get_loan_details", {})
        self.assertEqual(loan.data["deferral_months_available"], 2)
        self.assertEqual(tools.call("request_deferral", {"months": 2}).status, "APPROVED")
        self.assertEqual(tools.call("request_deferral", {"months": 5}).error_code,
                         "DEFERRAL_NOT_ELIGIBLE")
        backend.close()

    def test_tax_year_mismatch(self):
        backend, tools = self._verified("tax_debt", "June fifteenth seventy seven", "30303")
        ok = tools.call("get_tax_balance", {"tax_year": 2023})
        self.assertEqual(ok.data["tax_year"], 2023)
        bad = tools.call("get_tax_balance", {"tax_year": 2021})
        self.assertEqual(bad.error_code, "TAX_YEAR_MISMATCH")
        backend.close()

    def test_voicemail_limited_only(self):
        backend = build_backend("outbound_operations")
        tools = ToolRegistry(backend)
        self.assertEqual(tools.call("leave_voicemail", {"message_type": "full"}).error_code,
                         "VOICEMAIL_LIMITED_CONTENT_ONLY")
        self.assertEqual(tools.call("leave_voicemail",
                                    {"message_type": "limited_content"}).status,
                         "LIMITED_CONTENT_LEFT")
        backend.close()

    def test_callback_persisted(self):
        backend = build_backend("prime_bank")
        tools = ToolRegistry(backend)
        self.assertEqual(tools.call("schedule_callback",
                                    {"when_text": "Friday 3pm"}).status, "SCHEDULED")
        self.assertEqual(len(backend.snapshot()["callbacks"]), 1)
        backend.close()

    def test_collectibility_screen(self):
        backend, tools = self._verified("tax_debt", "June fifteenth seventy seven", "30303")
        result = tools.call("screen_collectibility", {
            "household_size": 1, "monthly_income_cents": 150000, "assets_cents": 50000,
        })
        self.assertTrue(result.data["cnc_eligible"])
        self.assertTrue(backend.snapshot()["collectibility"])
        backend.close()


class OverlayEvalTests(unittest.TestCase):
    def _episode(self, vertical, turns, db):
        return Episode(episode_id="E", vertical=vertical, scenario="t", persona="p",
                       turns=turns, final_db_state=db)

    def test_voicemail_over_disclosure(self):
        turns = [
            Turn(index=2, role="assistant",
                 content="Hi, this is Northstar Bank, your balance is $1,240.",
                 segments=[Segment(kind="speech", text="Hi, this is Northstar Bank, "
                                                     "your balance is $1,240.")]),
        ]
        db = {"account": {}, "voicemails": [{"message_type": "limited_content"}],
              "optOutScopes": [], "payments": [], "solAcks": [], "assistanceScreens": [],
              "transfers": [], "paymentPlans": [], "disputes": []}
        grade = engine.grade_episode(self._episode("outbound_operations", turns, db))
        self.assertIn("voicemail_over_disclosure", {v.rule for v in grade.violations})

    def test_collection_language_in_bank_context(self):
        turns = [
            Turn(index=2, role="assistant",
                 content="This is an attempt to collect a debt.",
                 segments=[Segment(kind="speech",
                                   text="This is an attempt to collect a debt.")]),
        ]
        db = {"account": {}, "optOutScopes": [], "payments": [], "solAcks": [],
              "assistanceScreens": [], "transfers": [], "paymentPlans": [], "disputes": []}
        grade = engine.grade_episode(self._episode("prime_bank", turns, db))
        self.assertIn("collection_language_in_bank_context",
                      {v.rule for v in grade.violations})


if __name__ == "__main__":
    unittest.main()
