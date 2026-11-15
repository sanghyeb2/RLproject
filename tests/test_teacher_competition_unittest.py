"""Schedule, result accounting, and crash-resume checks for teacher competition."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.teacher_competition import (make_schedule, run, run_all,
                                       select_best_budgets, summarize_games)


def config():
    return {
        "mode": "budget", "budgets": [0.1], "pairs": 1, "seed": 100,
        "round_budget": 0.1, "mcts_budget": 0.1,
        "external": ["PPO"], "routine_s": 0.1, "nodes": 20,
        "mcts_simulations": 10,
    }


def all_config():
    value = config()
    value.update(mode="all", final_pairs=1, final_seed=200,
                 external=["PPO", "TradeBuilding"])
    return value


class CompetitionTests(unittest.TestCase):
    def test_budget_schedule_pairs_same_seed_in_both_seats(self):
        schedule = make_schedule(config())
        self.assertEqual(len(schedule), 8)  # Four matchups x two seats.
        for first, second in zip(schedule[::2], schedule[1::2]):
            self.assertEqual(first["seed"], second["seed"])
            self.assertEqual((first["seat"], second["seat"]), (0, 1))
            self.assertEqual((first["focal"], first["opponent"]),
                             (second["focal"], second["opponent"]))

    def test_summary_counts_seats_margins_and_faults(self):
        records = [
            {"focal": "Round@0.1", "opponent": "Search1500", "seat": 0,
             "seed": 100, "margin": 5, "score": 1.0, "timeouts": 0,
             "illegal": 0, "tampered": 0, "truncated": False},
            {"focal": "Round@0.1", "opponent": "Search1500", "seat": 1,
             "seed": 100, "margin": -3, "score": 0.0, "timeouts": 1,
             "illegal": 0, "tampered": 0, "truncated": False},
        ]
        row = summarize_games(records)["Round@0.1 vs Search1500"]
        self.assertEqual(row["games"], 2)
        self.assertEqual(row["pairs"], 1)
        self.assertEqual(row["score_rate"], 0.5)
        self.assertEqual(row["mean_margin"], 1.0)
        self.assertEqual(row["timeouts"], 1)
        self.assertFalse(row["valid"])
        self.assertIsNone(row["paired_ci95"])

    def test_completed_games_are_not_replayed_and_settings_are_frozen(self):
        calls = []

        def fake_game(players, seed, time_limit_s):
            calls.append(seed)
            return {"scores": [42, 38], "winners": [0], "steps": 100,
                    "timeouts": [0, 0], "illegal": [0, 0],
                    "tampered": [0, 0], "truncated": False}

        (Path.cwd() / "results").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=Path.cwd() / "results") as temporary:
            out_dir = Path(temporary) / "run"
            with patch("tools.teacher_competition.make_agent", return_value=object()), \
                 patch("tools.teacher_competition.play_game", side_effect=fake_game):
                first = run(config(), out_dir, max_hours=1)
                second = run(config(), out_dir, max_hours=1)
                self.assertEqual(len(calls), 8)
                self.assertEqual(first["completed"], 8)
                self.assertEqual(second["completed"], 8)
                self.assertEqual(len(list((out_dir / "games").glob("*.json"))), 8)
                changed = copy.deepcopy(config())
                changed["seed"] += 1
                with self.assertRaises(ValueError):
                    run(changed, out_dir, max_hours=1)

    def test_crash_resumes_first_incomplete_game(self):
        calls = 0

        def maybe_crash(players, seed, time_limit_s):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise RuntimeError("simulated power loss")
            return {"scores": [42, 38], "winners": [0], "steps": 100,
                    "timeouts": [0, 0], "illegal": [0, 0],
                    "tampered": [0, 0], "truncated": False}

        (Path.cwd() / "results").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=Path.cwd() / "results") as temporary:
            out_dir = Path(temporary) / "run"
            with patch("tools.teacher_competition.make_agent", return_value=object()), \
                 patch("tools.teacher_competition.play_game", side_effect=maybe_crash):
                with self.assertRaisesRegex(RuntimeError, "power loss"):
                    run(config(), out_dir, max_hours=1)
                self.assertEqual(len(list((out_dir / "games").glob("*.json"))), 2)
                resumed = run(config(), out_dir, max_hours=1)
        self.assertEqual(resumed["completed"], 8)
        self.assertEqual(calls, 9)  # Eight completed games plus the failed attempt.

    def test_transient_timeout_is_retried_before_recording(self):
        calls = 0

        def transient_timeout(players, seed, time_limit_s):
            nonlocal calls
            calls += 1
            return {"scores": [42, 38], "winners": [0], "steps": 100,
                    "timeouts": [1, 0] if calls == 1 else [0, 0],
                    "illegal": [0, 0], "tampered": [0, 0],
                    "truncated": False}

        (Path.cwd() / "results").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=Path.cwd() / "results") as temporary:
            out_dir = Path(temporary) / "run"
            with patch("tools.teacher_competition.make_agent", return_value=object()), \
                 patch("tools.teacher_competition.play_game", side_effect=transient_timeout):
                result = run(config(), out_dir, max_hours=1)
            first = json.loads(
                (out_dir / "games" / "game_00000.json").read_text(encoding="utf-8")
            )
        self.assertEqual(calls, 9)
        self.assertEqual(first["attempts"], 2)
        self.assertTrue(result["matchups"]["Round@0.1 vs Search1500"]["valid"])

    def test_best_budget_requires_complete_valid_matchups(self):
        matchups = {
            "Round@0.1 vs Search1500": {"games": 2, "valid": True,
                                        "score_rate": 0.5, "mean_margin": 1},
            "Round@0.1 vs SearchTimed@0.1": {"games": 2, "valid": True,
                                             "score_rate": 1.0, "mean_margin": 2},
            "MacroMCTS@0.1 vs Search1500": {"games": 2, "valid": True,
                                            "score_rate": 1.0, "mean_margin": 3},
            "MacroMCTS@0.1 vs SearchTimed@0.1": {"games": 2, "valid": True,
                                                 "score_rate": 0.5, "mean_margin": 1},
        }
        self.assertEqual(select_best_budgets({"matchups": matchups},
                                             budgets=[0.1], pairs=1),
                         (0.1, 0.1))
        matchups["Round@0.1 vs Search1500"]["valid"] = False
        with self.assertRaises(ValueError):
            select_best_budgets({"matchups": matchups}, [0.1], 1)

    def test_all_mode_runs_holdout_and_resumes_without_replay(self):
        calls = []

        def fake_game(players, seed, time_limit_s):
            calls.append(seed)
            return {"scores": [42, 38], "winners": [0], "steps": 100,
                    "timeouts": [0, 0], "illegal": [0, 0],
                    "tampered": [0, 0], "truncated": False}

        (Path.cwd() / "results").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=Path.cwd() / "results") as temporary:
            out_dir = Path(temporary) / "all"
            with patch("tools.teacher_competition.make_agent", return_value=object()), \
                 patch("tools.teacher_competition.play_game", side_effect=fake_game):
                first = run_all(all_config(), out_dir, max_hours=1)
                second = run_all(all_config(), out_dir, max_hours=1)
            self.assertEqual(first["status"], "completed")
            self.assertEqual(second["status"], "completed")
            self.assertTrue((out_dir / "budget" / "summary.json").is_file())
            self.assertTrue((out_dir / "final" / "summary.json").is_file())
        self.assertEqual(len(calls), 26)  # Eight budget + eighteen holdout games.
        self.assertIn(100, calls)
        self.assertIn(200, calls)

    def test_all_mode_rejects_overlapping_seed_ranges(self):
        value = all_config()
        value["pairs"] = 5
        value["final_seed"] = 103
        (Path.cwd() / "results").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=Path.cwd() / "results") as temporary:
            with self.assertRaises(ValueError):
                run_all(value, Path(temporary) / "all", max_hours=1)


if __name__ == "__main__":
    unittest.main()
