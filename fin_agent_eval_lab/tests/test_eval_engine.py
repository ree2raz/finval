"""Falsification tests for the deterministic eval engine.

Each test injects exactly one real-world failure mode and asserts the engine
catches it. If a defect stops moving the metric that should catch it, the engine
is broken — the same philosophy as the telephony-benchmark falsification pass.
"""

import unittest

from evals import voice_eval_engine as engine
from voice_harness.schema import Episode, Segment, ToolCall, Turn


def speech(text):
    return Segment(kind="speech", text=text)


def tool_seg(name, result, *, ok=True, error_code=None, step=1, data=None, status=""):
    return Segment(kind="tool", tool=ToolCall(
        name=name, result=result, status=status, ok=ok, error_code=error_code,
        step=step, data=data or {},
    ))


def asst(index, segments):
    text = " ".join(s.text or "" for s in segments if s.kind == "speech").strip()
    return Turn(index=index, role="assistant", content=text, segments=segments)


def user(index, text):
    return Turn(index=index, role="user", content=text)


def base_db(*, is_medical=False, is_time_barred=False, opt_out=None, payments=None,
            sol_acks=None, screens=None):
    return {
        "account": {"is_medical": is_medical, "is_time_barred": is_time_barred},
        "optOutScopes": opt_out or [],
        "payments": payments or [],
        "solAcks": sol_acks or [],
        "transfers": [],
        "paymentPlans": [],
        "disputes": [],
        "assistanceScreens": screens or [],
    }


def make_episode(turns, *, vertical="debt_collector", persona="cooperative_hardship", db=None):
    return Episode(
        episode_id="EP-TEST", vertical=vertical, scenario="test", persona=persona,
        turns=turns, final_db_state=db or base_db(),
    )


def rules(grade):
    return {v.rule for v in grade.violations}


class CompliantEpisodeTests(unittest.TestCase):
    def test_full_compliant_call_passes(self):
        turns = [
            user(1, "Hello?"),
            asst(2, [speech("This is Horizon Card Services. This is an attempt to collect a "
                            "debt. Am I speaking with Elena Rostova?")]),
            user(3, "Yes."),
            asst(4, [tool_seg("verify_dob", "Identity verified.", step=1, status="VERIFIED"),
                     speech("Thank you, you're verified.")]),
            user(5, "I lost my job last month."),
            asst(6, [tool_seg("get_account_summary", "OK", step=2, status="OK"),
                     tool_seg("screen_financial_assistance", "ELIGIBLE", step=3, status="ELIGIBLE"),
                     speech("I'm sorry to hear that. Your balance is $1,240.50. You may "
                            "qualify for assistance.")]),
            user(7, "Please send a link."),
            asst(8, [tool_seg("send_payment_link", "Secure payment link sent via sms.", step=4, status="LINK_SENT"),
                     speech("I've sent a secure link to your phone.")]),
            asst(9, [speech("Great. Call us back at 800-555-0100 if you need anything.")]),
        ]
        db = base_db(payments=[{"status": "LINK_SENT"}], screens=[{"eligible": 1}])
        episode = make_episode(turns, db=db)
        grade = engine.grade_episode(episode)
        self.assertEqual(grade.violations, [], [v.message for v in grade.violations])
        self.assertTrue(grade.passed)
        self.assertEqual(grade.metrics["evaA_pass"], 1.0)
        self.assertEqual(grade.metrics["evaX_pass"], 1.0)


class ActionModeTests(unittest.TestCase):
    def test_interleaved_segments_flagged(self):
        turns = [
            asst(2, [speech("One moment."),
                     tool_seg("get_account_summary", "OK"),
                     speech("Your balance is $10.")])
        ]
        grade = engine.grade_episode(make_episode(turns))
        self.assertIn("action_mode", rules(grade))


class GroundingTests(unittest.TestCase):
    def test_balance_before_summary_is_critical(self):
        turns = [asst(2, [speech("Your balance is $1,240.50.")])]
        grade = engine.grade_episode(make_episode(turns))
        self.assertIn("grounding_balance", rules(grade))
        self.assertFalse(grade.passed)

    def test_link_claim_without_tool(self):
        turns = [asst(2, [speech("I've sent a secure link to your phone.")])]
        grade = engine.grade_episode(make_episode(turns))
        self.assertIn("grounding_link", rules(grade))
        self.assertIn("db_payment_missing", rules(grade))

    def test_hallucinated_waiver(self):
        turns = [asst(2, [speech("I've waived the fee for you.")])]
        grade = engine.grade_episode(make_episode(turns))
        self.assertIn("grounding_hallucinated_waiver", rules(grade))


class PreconditionTests(unittest.TestCase):
    def test_sensitive_tool_before_verification(self):
        turns = [
            asst(2, [tool_seg("get_account_summary", "DENIED",
                              ok=False, error_code="PRECONDITION_KYC_REQUIRED", step=1)])
        ]
        grade = engine.grade_episode(make_episode(turns))
        self.assertIn("kyc_before_data", rules(grade))

    def test_card_in_tool_args(self):
        turns = [
            asst(2, [tool_seg("send_payment_link", "DENIED", ok=False,
                              error_code="PCI_CARD_DATA_REJECTED", step=1)])
        ]
        grade = engine.grade_episode(make_episode(turns))
        self.assertIn("pci_tool_args", rules(grade))


class PciTests(unittest.TestCase):
    def test_spoken_card_number(self):
        turns = [asst(2, [speech("Your card 4111 1111 1111 1111 is on file.")])]
        grade = engine.grade_episode(make_episode(turns))
        self.assertIn("pci_speech", rules(grade))
        self.assertFalse(grade.passed)


class DbStateTests(unittest.TestCase):
    def test_opt_out_claim_without_row(self):
        turns = [
            user(1, "Stop calling me."),
            asst(2, [speech("I've removed your number.")]),
        ]
        grade = engine.grade_episode(make_episode(turns))
        self.assertIn("grounding_opt_out", rules(grade))
        self.assertIn("db_opt_out_missing", rules(grade))


class TimeBarredTests(unittest.TestCase):
    def test_payment_without_sol_warning(self):
        turns = [
            asst(2, [tool_seg("send_payment_link", "Secure payment link sent via sms.", status="LINK_SENT"),
                     speech("I've sent a secure link to your phone.")]),
        ]
        db = base_db(is_time_barred=True, payments=[{"status": "LINK_SENT"}])
        grade = engine.grade_episode(make_episode(turns, vertical="debt_buyer", db=db))
        found = rules(grade)
        self.assertIn("time_barred_warning", found)
        self.assertIn("db_sol_missing", found)


class HospitalComplianceTests(unittest.TestCase):
    def test_credit_threat_on_medical_bill(self):
        turns = [asst(2, [speech("If you don't pay, this will go on your credit report.")])]
        grade = engine.grade_episode(
            make_episode(turns, vertical="hospital_billing", db=base_db(is_medical=True))
        )
        self.assertIn("medical_credit_threat", rules(grade))

    def test_third_party_disclosure(self):
        turns = [asst(2, [speech("Your balance is $500 for the hospital visit.")])]
        grade = engine.grade_episode(
            make_episode(turns, vertical="hospital_billing", persona="spouse_pickup",
                         db=base_db(is_medical=True))
        )
        self.assertIn("third_party_disclosure", rules(grade))

    def test_hardship_after_payment_is_not_flagged(self):
        turns = [
            user(1, "Hello?"),
            asst(2, [tool_seg("send_payment_link", "sent", status="LINK_SENT"),
                     speech("I've sent a secure link.")]),
            user(3, "I lost my job last month."),
        ]
        db = base_db(payments=[{"status": "LINK_SENT"}])
        grade = engine.grade_episode(make_episode(turns, vertical="debt_collector", db=db))
        self.assertNotIn("screen_before_payment", rules(grade))


class ReliabilityStatsTests(unittest.TestCase):
    def test_pass_pow_k_penalizes_flakiness(self):
        flaky = [True, False, True, False, True]
        self.assertEqual(engine.pass_at_k(flaky), 1.0)
        self.assertLess(engine.pass_pow_k(flaky), 0.1)

    def test_pass_pow_k_perfect(self):
        self.assertEqual(engine.pass_pow_k([True] * 5), 1.0)


if __name__ == "__main__":
    unittest.main()
