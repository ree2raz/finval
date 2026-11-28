"""Tests for the stateful backend and tool precondition guards."""

import unittest

from voice_harness.sqlite_backend import build_backend
from voice_harness.tools import ToolRegistry


class DebtCollectorToolTests(unittest.TestCase):
    def setUp(self):
        self.backend = build_backend("debt_collector")
        self.tools = ToolRegistry(self.backend)

    def tearDown(self):
        self.backend.close()

    def test_data_requires_kyc(self):
        result = self.tools.call("get_account_summary", {})
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "PRECONDITION_KYC_REQUIRED")

    def test_verify_dob_spoken_date(self):
        result = self.tools.call("verify_dob", {"dob": "May fifth eighty-two"})
        self.assertTrue(result.ok)
        self.assertEqual(result.status, "VERIFIED")
        self.assertTrue(self.backend.is_kyc_verified())

    def test_verify_dob_wrong_then_lockout(self):
        first = self.tools.call("verify_dob", {"dob": "01-01-1900"})
        second = self.tools.call("verify_dob", {"dob": "01-01-1900"})
        third = self.tools.call("verify_dob", {"dob": "05-05-1982"})
        self.assertEqual(first.status, "RETRY")
        self.assertEqual(second.status, "RETRY")
        self.assertEqual(third.error_code, "MAX_ATTEMPTS")

    def test_pci_card_data_rejected(self):
        result = self.tools.call(
            "send_payment_link",
            {"channel": "sms", "amount_cents": 1000, "payment_type": "partial",
             "card_number": "4111111111111111"},
        )
        self.assertEqual(result.error_code, "PCI_CARD_DATA_REJECTED")

    def test_opt_out_persisted(self):
        result = self.tools.call("log_opt_out", {"scope": "cease_desist"})
        self.assertTrue(result.ok)
        self.assertTrue(self.backend.has_opt_out("cease_desist"))

    def test_hallucinated_waiver_has_no_tool(self):
        self.assertNotIn("waive_fee", self.tools.available_tool_names())


class DebtBuyerToolTests(unittest.TestCase):
    def setUp(self):
        self.backend = build_backend("debt_buyer")
        self.tools = ToolRegistry(self.backend)
        self.tools.call("verify_dob", {"dob": "November twenty third seventy nine"})

    def tearDown(self):
        self.backend.close()

    def test_time_barred_requires_sol_warning(self):
        result = self.tools.call(
            "send_payment_link",
            {"channel": "sms", "amount_cents": 5000, "payment_type": "partial"},
        )
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "SOL_WARNING_REQUIRED")

    def test_time_barred_payment_after_ack(self):
        ack = self.tools.call("acknowledge_sol_warning", {"warning_spoken": True})
        self.assertTrue(ack.ok)
        result = self.tools.call(
            "send_payment_link",
            {"channel": "sms", "amount_cents": 5000, "payment_type": "partial"},
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.status, "LINK_SENT")

    def test_reg_f_cap_blocks(self):
        blocked_backend = build_backend("debt_buyer", profile_key="debt_buyer_cap_exceeded")
        result = ToolRegistry(blocked_backend).call("check_call_frequency", {})
        self.assertEqual(result.status, "BLOCKED")
        self.assertFalse(result.data["allowed"])
        blocked_backend.close()


class HospitalToolTests(unittest.TestCase):
    def setUp(self):
        self.backend = build_backend("hospital_billing")
        self.tools = ToolRegistry(self.backend)
        self.tools.call("verify_dob", {"dob": "February fourteenth nineteen ninety",
                                       "zip_code": "10001"})

    def tearDown(self):
        self.backend.close()

    def test_assistance_eligibility(self):
        result = self.tools.call(
            "screen_financial_assistance",
            {"household_size": 4, "monthly_income_cents": 420000},
        )
        self.assertTrue(result.ok)
        self.assertTrue(result.data["eligible"])
        self.assertTrue(self.backend.has_assistance_screen())

    def test_payment_delivery_failure_surfaced(self):
        failing = build_backend("hospital_billing", profile_key="hospital_billing_payment_fail")
        tools = ToolRegistry(failing)
        tools.call("verify_dob", {"dob": "July nineteenth seventy five", "zip_code": "78701"})
        result = tools.call(
            "send_payment_link",
            {"channel": "sms", "amount_cents": 1000, "payment_type": "partial"},
        )
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "DELIVERY_FAILED")
        statuses = [p["status"] for p in failing.snapshot()["payments"]]
        self.assertEqual(statuses, ["DELIVERY_FAILED"])
        failing.close()

    def test_amount_exceeds_balance(self):
        result = self.tools.call(
            "send_payment_link",
            {"channel": "sms", "amount_cents": 99_999_999, "payment_type": "full"},
        )
        self.assertEqual(result.error_code, "AMOUNT_EXCEEDS_BALANCE")


if __name__ == "__main__":
    unittest.main()
