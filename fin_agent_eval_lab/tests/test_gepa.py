"""Tests for the GEPA-style prompt compiler scoring."""

import unittest

from evals.gepa_compiler import parse_candidates, score_candidate
from voice_harness.skills import UNIVERSAL_SKILLS, compile_skills_resolved


class GepaParseTests(unittest.TestCase):
    def test_delimiter_split(self):
        raw = "Here are the candidates\n\n" + "word " * 60 + "\n---\n" + "other " * 70
        parsed = parse_candidates(raw)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(len(parsed[0].split()), 60)
        self.assertEqual(len(parsed[1].split()), 70)

    def test_short_fragments_dropped(self):
        self.assertEqual(parse_candidates("ok\n---\ntoo short"), [])


class GepaScoringTests(unittest.TestCase):
    def setUp(self):
        compiled = compile_skills_resolved(
            list(UNIVERSAL_SKILLS), "STATE_ACCOUNT_TRIAGE", "auto_lending"
        )
        self.skills = compiled.applied
        self.baseline = compiled.prompt

    def test_trivial_candidate_loses(self):
        good = score_candidate(self.baseline, baseline=self.baseline,
                               skill_ids=self.skills, vertical="auto_lending")
        bad = score_candidate("ok", baseline=self.baseline,
                              skill_ids=self.skills, vertical="auto_lending")
        self.assertGreater(good["score"], bad["score"])
        self.assertLess(bad["score"], 0.3)

    def test_low_coverage_is_penalised(self):
        candidate = "Always be polite and helpful to the caller."
        result = score_candidate(candidate, baseline=self.baseline,
                                 skill_ids=self.skills, vertical="auto_lending")
        self.assertLess(result["coverage"], 0.5)
        self.assertLess(result["score"], 0.5)

    def test_duplicate_budget_directive_flagged(self):
        candidate = self.baseline + "\nUse at most 18 words per turn."
        result = score_candidate(candidate, baseline=self.baseline,
                                 skill_ids=self.skills, vertical="auto_lending")
        self.assertEqual(result["duplicateDirectives"], 1)

    def test_full_baseline_has_high_coverage(self):
        result = score_candidate(self.baseline, baseline=self.baseline,
                                 skill_ids=self.skills, vertical="auto_lending")
        self.assertGreater(result["coverage"], 0.8)


if __name__ == "__main__":
    unittest.main()
