"""Fast checks for randomized schedules and resumable long PPO training."""

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import long_train_ppo as trainer


START = trainer.ROOT / "results/mixed_opponent_ppo_v2/cycle_003/student.pt"


def settings(**changes):
    base = {"start_checkpoint": str(START), "updates": 2,
            "eval_every": 2, "eval_pairs": 2, "final_pairs": 0,
            "learning_rate": 1e-5, "epochs": 2, "batch_size": 256,
            "max_kl": 0.03}
    return {**base, **changes}


class LongTrainerTests(unittest.TestCase):
    def test_past_ppo_schedule_pairs_seats_and_freezes_choices(self):
        with tempfile.TemporaryDirectory(dir=trainer.ROOT / "results") as tmp:
            root = Path(tmp)
            older = [root / f"older_{index}.pt" for index in (5, 10, 15)]
            for path in older:
                path.write_bytes(b"checkpoint")
            first = trainer.train_schedule(
                root, 1, START, START, START,
                train_pairs={"PPO": 1}, past_pairs=6,
                past_checkpoints=older)
            self.assertEqual(first["expected_valid_games"], 14)
            self.assertEqual(len(first["games"]), 14)
            past = [item for item in first["games"]
                    if item["opponent"] == "Past"]
            self.assertEqual(len(past), 12)
            self.assertEqual({item["opponent_checkpoint"] for item in past},
                             {str(path.resolve()) for path in older})
            pairs = {}
            for item in past:
                pairs.setdefault(item["seed"], []).append(item)
            self.assertEqual(len(pairs), 6)
            for items in pairs.values():
                self.assertEqual({item["seat"] for item in items}, {0, 1})
                self.assertEqual(len({item["opponent_checkpoint"]
                                      for item in items}), 1)
            self.assertEqual(first, trainer.train_schedule(
                root, 1, START, START, START,
                train_pairs={"PPO": 1}, past_pairs=6,
                past_checkpoints=older))

    def test_past_pool_adds_only_spaced_older_milestones(self):
        with tempfile.TemporaryDirectory(dir=trainer.ROOT / "results") as tmp:
            root = Path(tmp)
            for number in (5, 10):
                path = root / f"update_{number:03d}/student.pt"
                path.parent.mkdir()
                path.write_bytes(b"checkpoint")
            pool = trainer.past_snapshot_pool(root, 11, START, [])
            self.assertIn((root / "update_005/student.pt").resolve(), pool)
            self.assertNotIn((root / "update_010/student.pt").resolve(), pool)
            self.assertNotIn(START.resolve(), pool)

    def test_past_ppo_games_collect_and_resume(self):
        with tempfile.TemporaryDirectory(dir=trainer.ROOT / "results") as tmp:
            first = trainer.collect_update(
                tmp, 1, START, START, START,
                time.monotonic() + 180, workers=1,
                train_pairs={"TradeBuilding": 1}, past_pairs=1,
                past_checkpoints=[START])
            self.assertGreaterEqual(first["valid_games"], 4)
            schedule = trainer.train_schedule(
                tmp, 1, START, START, START,
                train_pairs={"TradeBuilding": 1}, past_pairs=1,
                past_checkpoints=[START])
            self.assertEqual(len(schedule["games"]), 4)
            self.assertEqual(sum(item["opponent"] == "Past"
                                 for item in schedule["games"]), 2)
            self.assertEqual(first, trainer.collect_update(
                tmp, 1, START, START, START,
                time.monotonic() + 180, workers=1,
                train_pairs={"TradeBuilding": 1}, past_pairs=1,
                past_checkpoints=[START]))

    def test_cli_parses_past_pool(self):
        argv = ["long_train_ppo", "--start-checkpoint", str(START),
                "--train-pairs", "PPO=1", "--past-pairs", "6",
                "--past-checkpoints", str(START)]
        with patch.object(sys, "argv", argv):
            config, _, _, _ = trainer.parse_args()
        self.assertEqual(config["past_pairs"], 6)
        self.assertEqual(config["past_checkpoints"],
                         [str(START.resolve())])

    def test_cli_parses_score_shaping(self):
        argv = ["long_train_ppo", "--start-checkpoint", str(START),
                "--train-pairs", "PPO=1", "--score-shaping", "0.25"]
        with patch.object(sys, "argv", argv):
            config, _, _, _ = trainer.parse_args()
        self.assertEqual(config["score_shaping"], 0.25)
        with self.assertRaises(ValueError):
            trainer._check_settings(settings(score_shaping=-0.1))

    def test_evaluation_pairs_include_frozen_historical_ppos(self):
        with tempfile.TemporaryDirectory(dir=trainer.ROOT / "results") as tmp:
            older = [START, trainer.ROOT / "results/mixed_opponent_ppo_v2/cycle_002/student.pt"]
            first = trainer.eval_schedule(tmp, 10, START, START, 2,
                                          past_checkpoints=older)
            self.assertEqual(len(first["games"]), 64)
            past = [item for item in first["games"]
                    if item["opponent"].startswith("Past:")]
            self.assertEqual(len(past), 16)
            self.assertEqual({item["opponent"] for item in past},
                             {"Past:1", "Past:2"})
            for label in ("Past:1", "Past:2"):
                rows = [item for item in past if item["opponent"] == label]
                self.assertEqual({(item["seed"], item["model"], item["seat"])
                                  for item in rows},
                                 {(seed, model, seat)
                                  for seed in {item["seed"] for item in rows}
                                  for model in ("Candidate", "Champion")
                                  for seat in (0, 1)})
            self.assertEqual(first, trainer.eval_schedule(
                tmp, 10, START, START, 2, past_checkpoints=older))
            with self.assertRaises(ValueError):
                trainer.eval_schedule(tmp, 10, START, START, 2,
                                      past_checkpoints=older[:1])

    def test_league_acceptance_allows_small_losses_but_rejects_regression(self):
        summary = {"valid": True, "core_delta": 0.05,
                   "worst_core_delta": -0.08, "trade_delta": -0.04,
                   "opponents": {
                       "PPO": {"Candidate": {"score_rate": 0.62},
                               "Champion": {"score_rate": 0.70}},
                       "Past:1": {"Candidate": {"score_rate": 0.55},
                                  "Champion": {"score_rate": 0.60}},
                       "Past:2": {"Candidate": {"score_rate": 0.66},
                                  "Champion": {"score_rate": 0.65}}}}
        self.assertFalse(trainer.accept_candidate(summary, {"PPO": 4}))
        self.assertTrue(trainer.accept_candidate(
            summary, {"PPO": 4}, league_acceptance=True))
        summary["opponents"]["Past:1"]["Candidate"]["score_rate"] = 0.48
        self.assertFalse(trainer.accept_candidate(
            summary, {"PPO": 4}, league_acceptance=True))

    def test_run_passes_score_shaping_to_training(self):
        seen = []

        def fake_collect(out_dir, update, latest, champion, start, deadline,
                         **kwargs):
            trainer.train_schedule(out_dir, update, latest, champion, start,
                                   train_pairs=kwargs["train_pairs"])
            return {"valid_games": 2}

        def fake_train(source, game_dir, output, **kwargs):
            seen.append(kwargs["score_shaping"])
            Path(output).write_bytes(b"placeholder")
            return {"source": str(source), "valid_games": 2,
                    "decisions": 10, "approx_kl": 0.01}

        with tempfile.TemporaryDirectory(dir=trainer.ROOT / "results") as tmp:
            with (patch.object(trainer, "collect_update", side_effect=fake_collect),
                  patch.object(trainer, "train_on_policy", side_effect=fake_train)):
                trainer.run(settings(updates=1, train_pairs={"PPO": 1},
                                     score_shaping=0.25), tmp, max_hours=1)
        self.assertEqual(seen, [0.25])

    def test_custom_training_opponents_keep_full_evaluation(self):
        pair_counts = {"Search1500": 2, "MacroMCTS@0.5": 3}
        with tempfile.TemporaryDirectory(dir=trainer.ROOT / "results") as tmp:
            train = trainer.train_schedule(
                tmp, 1, START, START, START, train_pairs=pair_counts)
            self.assertEqual(train["expected_valid_games"], 10)
            self.assertEqual(len(train["games"]), 10)
            self.assertEqual({item["opponent"] for item in train["games"]},
                             set(pair_counts))
            self.assertEqual(train, trainer.train_schedule(
                tmp, 1, START, START, START, train_pairs=pair_counts))
            ev = trainer.eval_schedule(tmp, 1, START, START, 1)
            self.assertEqual({item["opponent"] for item in ev["games"]},
                             set(trainer.ALL_OPPONENTS))

    def test_custom_training_counts_are_frozen_in_config(self):
        with tempfile.TemporaryDirectory(dir=trainer.ROOT / "results") as tmp:
            first = settings(train_pairs={"Search1500": 2,
                                          "MacroMCTS@0.5": 3})
            trainer._check_settings(first)
            trainer._load_config(Path(tmp), first)
            trainer._load_config(Path(tmp), first)
            with self.assertRaises(ValueError):
                trainer._load_config(Path(tmp), settings(
                    train_pairs={"Search1500": 3, "MacroMCTS@0.5": 2}))
            with self.assertRaises(ValueError):
                trainer._check_settings(settings(train_pairs={"Unknown": 1}))

    def test_cli_parses_strong_opponent_pair_counts(self):
        argv = ["long_train_ppo", "--start-checkpoint", str(START),
                "--train-pairs", "Search1500=64", "MacroMCTS@0.5=64",
                "--workers", "4", "--continue-on-reject"]
        with patch.object(sys, "argv", argv):
            config, _, _, workers = trainer.parse_args()
        self.assertEqual(config["train_pairs"],
                         {"Search1500": 64, "MacroMCTS@0.5": 64})
        self.assertEqual(workers, 4)
        self.assertTrue(config["continue_on_reject"])

    def test_targeted_acceptance_requires_strong_opponent_gain(self):
        summary = {"valid": True, "core_delta": 0.08,
                   "worst_core_delta": -0.10, "trade_delta": 0.0,
                   "opponents": {
                       "Search1500": {"Candidate": {"score_rate": 0.4},
                                      "Champion": {"score_rate": 0.5}},
                       "MacroMCTS@0.5": {"Candidate": {"score_rate": 0.6},
                                         "Champion": {"score_rate": 0.6}}}}
        target = {"Search1500": 64, "MacroMCTS@0.5": 64}
        self.assertFalse(trainer.accept_candidate(summary, target))
        summary["opponents"]["Search1500"]["Candidate"]["score_rate"] = 0.6
        self.assertTrue(trainer.accept_candidate(summary, target))
        summary["core_delta"] = -0.01
        self.assertFalse(trainer.accept_candidate(summary, target))

    def test_parallel_collection_resumes_saved_games(self):
        with tempfile.TemporaryDirectory(dir=trainer.ROOT / "results") as tmp:
            first = trainer.collect_update(
                tmp, 1, START, START, START,
                time.monotonic() + 180, workers=2,
                train_pairs={"TradeBuilding": 1})
            self.assertGreaterEqual(first["valid_games"], 2)
            files = sorted((Path(tmp) / "update_001/games").glob("*.json"))
            self.assertEqual(len(files), 2)
            again = trainer.collect_update(
                tmp, 1, START, START, START,
                time.monotonic() + 180, workers=2,
                train_pairs={"TradeBuilding": 1})
            self.assertEqual(first, again)
            self.assertEqual(files, sorted(
                (Path(tmp) / "update_001/games").glob("*.json")))

    def test_parallel_evaluation_resumes_saved_games(self):
        with tempfile.TemporaryDirectory(dir=trainer.ROOT / "results") as tmp:
            game_dir = Path(tmp) / "evaluation"
            game_dir.mkdir()
            games = [{"seed": 42001, "opponent": "TradeBuilding",
                      "model": model, "seat": seat}
                     for model in ("Candidate", "Champion")
                     for seat in (0, 1)]
            args = ({"games": games}, game_dir,
                    {"Candidate": START, "Champion": START},
                    Path(tmp) / "progress.json", time.monotonic() + 180,
                    2, "smoke_eval", "evaluate")
            first = trainer._evaluation_games(*args)
            self.assertEqual(len(first), 4)
            self.assertTrue(all(row["valid"] for row in first))
            again = trainer._evaluation_games(*args)
            self.assertEqual(first, again)
            self.assertEqual(len(list(game_dir.glob("*.json"))), 4)

    def test_random_schedules_are_persisted_and_disjoint(self):
        with tempfile.TemporaryDirectory(dir=trainer.ROOT / "results") as tmp:
            first = trainer.train_schedule(tmp, 1, START, START, START)
            again = trainer.train_schedule(tmp, 1, START, START, START)
            self.assertEqual(first, again)
            self.assertEqual(len(first["games"]), 128)
            pairs = {(x["opponent"], x["seed"], x["opponent_checkpoint"])
                     for x in first["games"]}
            self.assertEqual(len(pairs), 64)
            for _, seed, _ in pairs:
                self.assertEqual(sum(x["seed"] == seed for x in first["games"]), 2)
            second = trainer.train_schedule(tmp, 2, START, START, START)
            self.assertFalse({x["seed"] for x in first["games"]} &
                             {x["seed"] for x in second["games"]})
            dev = trainer.eval_schedule(tmp, 2, START, START, 3)
            self.assertEqual(len(dev["games"]), 72)
            train_seeds = {x["seed"] for schedule in (first, second)
                           for x in schedule["games"]}
            self.assertFalse(train_seeds & {x["seed"] for x in dev["games"]})
            self.assertEqual(dev, trainer.eval_schedule(tmp, 2, START, START, 3))
            final = trainer.final_schedule(tmp, START, START, START, 2)
            self.assertEqual(len(final["games"]), 24)
            self.assertFalse((train_seeds | {x["seed"] for x in dev["games"]}) &
                             {x["seed"] for x in final["games"]})

    def test_paired_summary(self):
        records = []
        for seed in (1, 2):
            for opponent in trainer.ALL_OPPONENTS:
                for model, score in (("Candidate", 1.0), ("Champion", 0.0)):
                    for seat in (0, 1):
                        records.append({"seed": seed, "opponent": opponent,
                                        "model": model, "seat": seat,
                                        "score": score, "margin": 10 if score else -10,
                                        "valid": True})
        summary = trainer.summarize_evaluation(records, ("Candidate", "Champion"))
        self.assertEqual(summary["core_delta"], 1.0)
        self.assertEqual(summary["worst_core_delta"], 1.0)
        self.assertEqual(summary["core_paired_ci95"], [1.0, 1.0])

    def test_development_and_final_evaluation_resume(self):
        calls = []

        def fake_play(item, model_path):
            calls.append((item["seed"], item["model"]))
            score = float(item["model"] == "Candidate")
            return {**item, "valid": True, "score": score,
                    "margin": 10 if score else -10}

        with tempfile.TemporaryDirectory(dir=trainer.ROOT / "results") as tmp:
            with patch.object(trainer, "_play_evaluation", side_effect=fake_play):
                first = trainer.evaluate_update(tmp, 1, "candidate.pt",
                                                "champion.pt", 2, float("inf"))
                again = trainer.evaluate_update(tmp, 1, "candidate.pt",
                                                "champion.pt", 2, float("inf"))
                final = trainer.evaluate_final(tmp, "start.pt",
                                               "champion.pt", "latest.pt",
                                               2, float("inf"))
                final_again = trainer.evaluate_final(
                    tmp, "start.pt", "champion.pt", "latest.pt", 2,
                    float("inf"))
            self.assertEqual(first, again)
            self.assertEqual(final, final_again)
            self.assertEqual(first["games"], 48)
            self.assertEqual(first["core_delta"], 1.0)
            self.assertEqual(final["games"], 72)
            self.assertEqual(len(calls), 120)
            dev_seeds = {x["seed"] for x in json.loads(
                (Path(tmp) / "update_001/eval_schedule.json").read_text(
                    encoding="utf-8"))["games"]}
            final_seeds = {x["seed"] for x in json.loads(
                (Path(tmp) / "final_holdout/schedule.json").read_text(
                    encoding="utf-8"))["games"]}
            self.assertFalse(dev_seeds & final_seeds)

    def test_updates_resume_and_preserve_champion(self):
        def fake_collect(out_dir, update, latest, champion, start, deadline,
                         **kwargs):
            trainer.train_schedule(out_dir, update, latest, champion, start)
            return {"valid_games": 128}

        def fake_train(source, game_dir, output, **kwargs):
            Path(output).write_bytes(b"placeholder")
            return {"source": str(source), "valid_games": 128,
                    "decisions": 19000, "approx_kl": 0.01}

        evaluation = {"valid": True, "core_delta": -0.05,
                      "worst_core_delta": -0.1, "trade_delta": 0.0,
                      "core_paired_ci95": [-0.2, 0.1]}
        with tempfile.TemporaryDirectory(dir=trainer.ROOT / "results") as tmp:
            with (patch.object(trainer, "collect_update", side_effect=fake_collect),
                  patch.object(trainer, "train_on_policy", side_effect=fake_train),
                  patch.object(trainer, "evaluate_update", return_value=evaluation)):
                result = trainer.run(settings(), tmp, max_hours=1)
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["champion_checkpoint"], str(START))
            self.assertTrue(result["latest_checkpoint"].endswith(
                str(Path("update_002") / "student.pt")))
            with (patch.object(trainer, "collect_update",
                               side_effect=AssertionError("recollected")),
                  patch.object(trainer, "train_on_policy",
                               side_effect=AssertionError("retrained")),
                  patch.object(trainer, "evaluate_update",
                               side_effect=AssertionError("reevaluated"))):
                self.assertEqual(trainer.run(settings(), tmp, max_hours=1), result)
            decision = json.loads((Path(tmp) / "update_002/decision.json")
                                  .read_text(encoding="utf-8"))
            self.assertEqual(decision["champion_before"], str(START))

    def test_accepted_update_changes_champion(self):
        def fake_collect(out_dir, update, latest, champion, start, deadline,
                         **kwargs):
            trainer.train_schedule(out_dir, update, latest, champion, start)
            return {"valid_games": 128}

        def fake_train(source, game_dir, output, **kwargs):
            Path(output).write_bytes(b"placeholder")
            return {"source": str(source), "valid_games": 128,
                    "decisions": 19000, "approx_kl": 0.01}

        evaluation = {"valid": True, "core_delta": 0.05,
                      "worst_core_delta": -0.1, "trade_delta": 0.0,
                      "core_paired_ci95": [-0.1, 0.2]}
        with tempfile.TemporaryDirectory(dir=trainer.ROOT / "results") as tmp:
            with (patch.object(trainer, "collect_update", side_effect=fake_collect),
                  patch.object(trainer, "train_on_policy", side_effect=fake_train),
                  patch.object(trainer, "evaluate_update", return_value=evaluation)):
                result = trainer.run(settings(updates=1, eval_every=1),
                                     tmp, max_hours=1)
            self.assertEqual(result["champion_checkpoint"],
                             str(Path(tmp) / "update_001/student.pt"))
            decision = json.loads((Path(tmp) / "update_001/decision.json")
                                  .read_text(encoding="utf-8"))
            self.assertEqual(decision["champion_before"], str(START))
            self.assertTrue(decision["accepted"])

    def test_targeted_rejection_returns_to_starting_champion(self):
        def fake_collect(out_dir, update, latest, champion, start, deadline,
                         **kwargs):
            trainer.train_schedule(out_dir, update, latest, champion, start,
                                   train_pairs=kwargs["train_pairs"])
            return {"valid_games": 2}

        def fake_train(source, game_dir, output, **kwargs):
            Path(output).write_bytes(b"placeholder")
            return {"source": str(source), "valid_games": 2,
                    "decisions": 300, "approx_kl": 0.01}

        evaluation = {"valid": True, "core_delta": 0.06,
                      "worst_core_delta": -0.10, "trade_delta": 0.0,
                      "core_paired_ci95": [-0.1, 0.2],
                      "opponents": {"Search1500": {
                          "Candidate": {"score_rate": 0.4},
                          "Champion": {"score_rate": 0.5}}}}
        with tempfile.TemporaryDirectory(dir=trainer.ROOT / "results") as tmp:
            with (patch.object(trainer, "collect_update", side_effect=fake_collect),
                  patch.object(trainer, "train_on_policy", side_effect=fake_train),
                  patch.object(trainer, "evaluate_update", return_value=evaluation)):
                result = trainer.run(settings(
                    updates=1, eval_every=1,
                    train_pairs={"Search1500": 1}), tmp, max_hours=1)
            self.assertEqual(result["champion_checkpoint"], str(START))
            self.assertEqual(result["latest_checkpoint"], str(START))
            decision = json.loads((Path(tmp) / "update_001/decision.json")
                                  .read_text(encoding="utf-8"))
            self.assertEqual(decision["status"], "rejected")

    def test_continuation_keeps_training_rejected_candidate(self):
        sources = []

        def fake_collect(out_dir, update, latest, champion, start, deadline,
                         **kwargs):
            trainer.train_schedule(out_dir, update, latest, champion, start,
                                   train_pairs=kwargs["train_pairs"])
            return {"valid_games": 2}

        def fake_train(source, game_dir, output, **kwargs):
            sources.append(str(source))
            Path(output).write_bytes(b"placeholder")
            return {"source": str(source), "valid_games": 2,
                    "decisions": 300, "approx_kl": 0.01}

        evaluation = {"valid": True, "core_delta": -0.15,
                      "worst_core_delta": -0.2, "trade_delta": 0.0,
                      "core_paired_ci95": [-0.3, 0.0],
                      "opponents": {"Search1500": {
                          "Candidate": {"score_rate": 0.4},
                          "Champion": {"score_rate": 0.5}}}}
        with tempfile.TemporaryDirectory(dir=trainer.ROOT / "results") as tmp:
            with (patch.object(trainer, "collect_update", side_effect=fake_collect),
                  patch.object(trainer, "train_on_policy", side_effect=fake_train),
                  patch.object(trainer, "evaluate_update", return_value=evaluation)):
                result = trainer.run(settings(
                    updates=2, eval_every=1,
                    train_pairs={"Search1500": 1},
                    continue_on_reject=True), tmp, max_hours=1)
            self.assertEqual(sources, [str(START),
                                       str(Path(tmp) / "update_001/student.pt")])
            self.assertEqual(result["champion_checkpoint"], str(START))
            self.assertEqual(result["latest_checkpoint"],
                             str(Path(tmp) / "update_002/student.pt"))
            first = json.loads((Path(tmp) / "update_001/decision.json")
                               .read_text(encoding="utf-8"))
            self.assertFalse(first["accepted"])
            self.assertEqual(first["latest_after"],
                             str(Path(tmp) / "update_001/student.pt"))


if __name__ == "__main__":
    unittest.main()
