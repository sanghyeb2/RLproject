"""Fast schedule and resumability checks for the v3 offline trainer."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import learn_from_opponents_v3 as v3


CONFIG = {"cycles": 3, "core_pairs": 4, "trade_pairs": 2,
          "past_pairs": 2, "eval_pairs": 4, "train_seed": 400000,
          "eval_seed": 500000, "learning_rate": 1e-5,
          "epochs": 2, "batch_size": 256}


class V3Tests(unittest.TestCase):
    def test_schedules_are_paired_and_disjoint(self):
        v3._check_config(CONFIG)
        training = [v3.training_schedule(CONFIG, i) for i in range(3)]
        evaluation = [v3.evaluation_schedule(CONFIG, i) for i in range(3)]
        self.assertTrue(all(len(rows) == 48 for rows in training))
        self.assertTrue(all(len(rows) == 96 for rows in evaluation))
        for rows in training:
            self.assertEqual(len({(r["opponent"], r["seed"], r["seat"])
                                  for r in rows}), 48)
        train_seeds = {r["seed"] for rows in training for r in rows}
        eval_seeds = {r["seed"] for rows in evaluation for r in rows}
        self.assertFalse(train_seeds & eval_seeds)
        self.assertEqual(len(train_seeds), 12)
        self.assertEqual(len(eval_seeds), 12)

    def test_evaluation_saves_and_resumes(self):
        config = dict(CONFIG, eval_pairs=1)
        calls = []

        class FakeStudent:
            def __init__(self, path):
                self.path = str(path)

            def act(self, observation, action_mask):
                return 0

        def fake_game(agents, *, seed, time_limit_s):
            calls.append(seed)
            seat = next(i for i, agent in enumerate(agents)
                        if isinstance(agent, FakeStudent))
            candidate = "candidate" in agents[seat].path
            winner = seat if candidate else 1-seat
            scores = [20, 20]
            scores[winner] = 30
            return {"winners": [winner], "scores": scores,
                    "timeouts": [0, 0], "illegal": [0, 0],
                    "tampered": [0, 0], "truncated": False}

        with tempfile.TemporaryDirectory(dir=v3.ROOT / "results") as tmp:
            directory = Path(tmp)
            with (patch.object(v3, "PpoAgent", FakeStudent),
                  patch.object(v3, "_opponent", return_value=object()),
                  patch.object(v3, "play_game", side_effect=fake_game)):
                first = v3._evaluate(config, 0, directory,
                                     "candidate.pt", "champion.pt", float("inf"))
                second = v3._evaluate(config, 0, directory,
                                      "candidate.pt", "champion.pt", float("inf"))
            self.assertEqual(len(calls), 24)
            self.assertEqual(first, second)
            self.assertEqual(first["games"], 24)
            self.assertEqual(first["core_delta"], 1.0)
            self.assertEqual(first["worst_core_delta"], 1.0)
            self.assertIsNone(first["core_paired_ci95"])
            self.assertEqual(len(list((directory / "evaluation").glob("game_*.json"))), 24)
            saved = json.loads((directory / "evaluation_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["trade_delta"], 1.0)

    def test_champion_and_latest_are_separate_on_resume(self):
        config = dict(CONFIG, cycles=2)
        summaries = [
            {"valid": True, "core_delta": 0.05,
             "worst_core_delta": 0.0, "trade_delta": 0.0,
             "core_paired_ci95": [-0.1, 0.2]},
            {"valid": True, "core_delta": -0.05,
             "worst_core_delta": -0.1, "trade_delta": 0.0,
             "core_paired_ci95": [-0.2, 0.1]},
        ]

        def fake_train(source, games, target, **kwargs):
            Path(target).write_bytes(b"placeholder")
            return {"valid_games": 48, "decisions": 5000,
                    "approx_kl": 0.01}

        with tempfile.TemporaryDirectory(dir=v3.ROOT / "results") as tmp:
            with (patch.object(v3, "_collect", return_value=True),
                  patch.object(v3, "train_on_policy", side_effect=fake_train),
                  patch.object(v3, "_evaluate", side_effect=summaries)):
                result = v3.run(config, tmp, max_hours=1)
            self.assertEqual(result["status"], "completed")
            self.assertTrue(result["champion_checkpoint"].endswith(
                "cycle_001\\student.pt") or result["champion_checkpoint"].endswith(
                "cycle_001/student.pt"))
            self.assertTrue(result["latest_checkpoint"].endswith(
                "cycle_002\\student.pt") or result["latest_checkpoint"].endswith(
                "cycle_002/student.pt"))
            with (patch.object(v3, "_collect", side_effect=AssertionError("recollected")),
                  patch.object(v3, "train_on_policy", side_effect=AssertionError("retrained")),
                  patch.object(v3, "_evaluate", side_effect=AssertionError("reevaluated"))):
                self.assertEqual(v3.run(config, tmp, max_hours=1), result)


if __name__ == "__main__":
    unittest.main()
