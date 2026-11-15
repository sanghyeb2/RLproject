"""Evaluation gain is measured against the champion on paired seeds."""

import json
import tempfile
import unittest
from pathlib import Path

from tools import training_gain_monitor as monitor


class GainMonitorTests(unittest.TestCase):
    def test_gain_uses_same_evaluation_summary_and_target_opponents(self):
        summary = {
            "valid": True, "core_delta": -0.10,
            "core_paired_ci95": [-0.25, 0.05],
            "opponents": {
                "Search1500": {"Candidate": {"score_rate": 0.40},
                               "Champion": {"score_rate": 0.50}},
                "MacroMCTS@0.5": {"Candidate": {"score_rate": 0.60},
                                  "Champion": {"score_rate": 0.50}},
                "PPO": {"Candidate": {"score_rate": 0.50},
                        "Champion": {"score_rate": 0.70}},
            },
        }
        gain = monitor.evaluation_gain(
            summary, {"Search1500": 64, "MacroMCTS@0.5": 64})
        self.assertAlmostEqual(gain["core"], -0.10)
        self.assertAlmostEqual(gain["target"], 0.0)
        self.assertAlmostEqual(gain["by_opponent"]["Search1500"], -0.10)
        self.assertEqual(gain["ci95"], [-0.25, 0.05])

    def test_snapshot_marks_gain_pending_until_evaluation_finishes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps({
                "updates": 10, "train_pairs": {"Search1500": 64}}),
                encoding="utf-8")
            update = root / "update_002"
            update.mkdir()
            (update / "progress.json").write_text(json.dumps({
                "phase": "collect", "completed": 159, "total": 256}),
                encoding="utf-8")
            line = monitor.snapshot_line(root)
            self.assertIn("update=2 collect=159/256", line)
            self.assertIn("gain=pending", line)

    def test_snapshot_shows_gain_and_decision_after_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps({
                "updates": 10, "train_pairs": {"Search1500": 64}}),
                encoding="utf-8")
            update = root / "update_002"
            update.mkdir()
            (update / "evaluation_summary.json").write_text(json.dumps({
                "valid": True, "core_delta": 0.05,
                "core_paired_ci95": [-0.01, 0.10],
                "opponents": {"Search1500": {
                    "Candidate": {"score_rate": 0.60},
                    "Champion": {"score_rate": 0.50}}}}), encoding="utf-8")
            (update / "decision.json").write_text(json.dumps({
                "status": "accepted", "accepted": True}), encoding="utf-8")
            line = monitor.snapshot_line(root)
            self.assertIn("update=2", line)
            self.assertIn("core_gain=+5.0pp", line)
            self.assertIn("target_gain=+10.0pp", line)
            self.assertIn("Search1500=+10.0pp", line)
            self.assertIn("accepted=True", line)


if __name__ == "__main__":
    unittest.main()
