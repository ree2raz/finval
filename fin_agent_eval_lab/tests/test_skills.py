"""Tests for the installable skill compiler."""

import unittest

from voice_harness.fsm_runtime import build_fsm
from voice_harness.skills import (
    compile_skills,
    compile_skills_resolved,
    skill_ids,
)


class CompilerTests(unittest.TestCase):
    def test_all_skills_conflict_on_budget(self):
        compiled = compile_skills(skill_ids(), "STATE_PAYMENT", "debt_collector")
        self.assertTrue(compiled.conflicts)

    def test_resolver_clears_conflicts_and_picks_strictest(self):
        resolved = compile_skills_resolved(skill_ids(), "STATE_PAYMENT", "debt_collector")
        self.assertEqual(resolved.conflicts, [])
        self.assertIn("word_budget=20", resolved.resolved[0])
        self.assertIn("[SPOKEN BUDGET]", resolved.prompt)

    def test_verify_state_uses_18_word_budget(self):
        resolved = compile_skills_resolved(skill_ids(), "STATE_VERIFY_IDENTITY", "debt_collector")
        self.assertIn("word_budget=18", resolved.resolved[0])

    def test_fragments_deduplicated(self):
        resolved = compile_skills_resolved(skill_ids(), "STATE_PAYMENT", "hospital_billing")
        lines = [line for line in resolved.prompt.splitlines() if line.startswith("[SKILL")]
        self.assertEqual(len(lines), len(set(lines)))

    def test_prefix_stable_across_states(self):
        fsm = build_fsm("debt_buyer")
        prefixes = {
            fsm.assemble(state, installed_skills=skill_ids()).static_prefix
            for state in fsm.states
        }
        self.assertEqual(len(prefixes), 1)

    def test_state_scoped_skill_not_in_prefix(self):
        fsm = build_fsm("debt_collector")
        bundle = fsm.assemble("STATE_WRAP_UP", installed_skills=["dob_entity_mmddyyyy"])
        self.assertNotIn("dob_entity_mmddyyyy", bundle.applied_skills)


if __name__ == "__main__":
    unittest.main()
