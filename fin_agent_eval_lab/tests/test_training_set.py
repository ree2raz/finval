"""Tests for the episode -> training-record converter."""

import json
import unittest

from evals.build_training_set import build_records, split


def episode_row(*, passed=True, action="reply", state="STATE_OPENING"):
    segments = [{"kind": "speech", "text": "Hello there."}]
    if action != "reply":
        segments = [{"kind": "tool", "tool": {"name": "verify_dob", "args": {"dob": "05-05-1982"},
                                              "status": "VERIFIED", "result": "ok", "data": {}}}]
        if action == "reply+tool_call":
            segments = [{"kind": "speech", "text": "One moment."}, segments[0]]
    return {
        "grade": {"passed": passed},
        "episode": {
            "episodeId": "E1",
            "vertical": "auto_lending",
            "metadata": {"installedSkills": []},
            "turns": [
                {"index": 1, "role": "user", "content": "Hi"},
                {"index": 2, "role": "assistant", "content": "Hello there.",
                 "actionMode": action, "stateId": state, "segments": segments},
            ],
        },
    }


class TrainingSetTests(unittest.TestCase):
    def test_passing_episode_becomes_a_record(self):
        records = build_records([episode_row()])
        self.assertEqual(len(records), 1)
        self.assertEqual(json.loads(records[0]["target"])["action"], "reply")
        self.assertIn("FSM_NODE", records[0]["system"])
        self.assertEqual(records[0]["label"], "positive")

    def test_failed_episode_excluded_by_default(self):
        self.assertEqual(build_records([episode_row(passed=False)]), [])

    def test_failed_episode_included_as_negative(self):
        records = build_records([episode_row(passed=False)], include_failed=True)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["label"], "negative")

    def test_tool_target_keeps_args(self):
        records = build_records([episode_row(action="tool_call")])
        target = json.loads(records[0]["target"])
        self.assertEqual(target["action"], "tool_call")
        self.assertEqual(target["tool_calls"][0]["name"], "verify_dob")
        self.assertEqual(target["tool_calls"][0]["args"]["dob"], "05-05-1982")


class SplitTests(unittest.TestCase):
    def test_episode_level_split_has_no_leakage(self):
        records = []
        for episode in range(20):
            for turn in range(2):
                records.append({"episodeId": f"E{episode}", "turn": turn})
        train, val = split(records, val_frac=0.2, seed=7)
        train_eps = {r["episodeId"] for r in train}
        val_eps = {r["episodeId"] for r in val}
        self.assertFalse(train_eps & val_eps)
        self.assertEqual(len(train) + len(val), len(records))


if __name__ == "__main__":
    unittest.main()
