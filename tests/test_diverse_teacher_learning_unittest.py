import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from agents.base import Agent
from agents.ppo_agent import PpoAgent, PpoNetwork
from tools.learn_from_teachers import (ACTOR_WEIGHTS, evaluation_schedule,
                                       run, training_schedule, _evaluate,
                                       _freeze_config, _check_seed_ranges)
from training.teacher_decisions import RecordingAgent, collect_game, policy_target
from training.teacher_student import (distillation_loss, load_dataset,
                                      save_network, train_student)


class FirstLegal(Agent):
    def act(self, observation, action_mask):
        return int(np.flatnonzero(action_mask)[0])


class DecisionsTests(unittest.TestCase):
    def test_targets_are_legal_and_normalized(self):
        class Mcts:
            last_role_stats = {"root_visits": {1: 2, 2: 6, 3: 50}}

        target, kind = policy_target(Mcts(), [1, 2], 2)
        self.assertEqual(kind, "mcts_visits")
        self.assertAlmostEqual(float(target.sum()), 1)
        self.assertAlmostEqual(float(target[2]), .75)
        self.assertEqual(target[3], 0)

        class Round:
            last_role_stats = {"mean_values": {1: 1, 2: 3}}

        target, kind = policy_target(Round(), [1, 2], 2)
        self.assertEqual(kind, "round_values")
        self.assertGreater(target[2], target[1])

    def test_recording_uses_egocentric_observation(self):
        agent = RecordingAgent(FirstLegal(), "Search1500")
        obs = np.zeros(225, dtype=np.float32)
        obs[36] = 1
        obs[79] = 4
        obs[79 + 73] = 9
        mask = np.zeros(200, dtype=np.uint8)
        mask[2] = 1
        self.assertEqual(agent.act(obs, mask), 2)
        self.assertEqual(agent.decisions[0]["observation"][79], 9)
        self.assertEqual(agent.decisions[0]["target"][2], 1)

    def test_real_game_is_reloadable_and_valid(self):
        (Path.cwd() / "results").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=Path.cwd() / "results") as folder:
            stem = Path(folder) / "game_00000"
            meta = collect_game((FirstLegal(), "Search1500"),
                                (FirstLegal(), "TradeBuilding"),
                                seed=991, out_stem=stem, limits=[2, 2])
            self.assertTrue(meta["valid"])
            data, count = load_dataset(folder, ACTOR_WEIGHTS)
            self.assertEqual(count, 1)
            self.assertEqual(data["observation"].shape[1], 225)
            self.assertTrue(np.all(data["target"].sum(axis=1) > 0.99))
            self.assertEqual(meta, collect_game(
                (FirstLegal(), "Search1500"), (FirstLegal(), "TradeBuilding"),
                seed=991, out_stem=stem, limits=[2, 2]))

    def test_faulty_game_is_excluded(self):
        (Path.cwd() / "results").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=Path.cwd() / "results") as folder:
            path = Path(folder) / "game_00000"
            path.with_suffix(".json").write_text(
                json.dumps({"valid": False}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_dataset(folder, ACTOR_WEIGHTS)

    def test_orphan_decision_file_is_recollected(self):
        (Path.cwd() / "results").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=Path.cwd() / "results") as folder:
            stem = Path(folder) / "game_00000"
            stem.with_suffix(".npz").write_bytes(b"interrupted")
            meta = collect_game((FirstLegal(), "Search1500"),
                                (FirstLegal(), "TradeBuilding"),
                                seed=993, out_stem=stem, limits=[2, 2])
            self.assertTrue(meta["valid"])
            with np.load(stem.with_suffix(".npz"), allow_pickle=False) as data:
                self.assertGreater(len(data["action"]), 0)


class StudentTests(unittest.TestCase):
    def test_masked_loss_has_finite_gradients(self):
        net = PpoNetwork(obs_dim=225, action_dim=200, hidden_dim=16,
                         num_res_blocks=1)
        obs = torch.zeros((2, 225))
        mask = torch.zeros((2, 200))
        mask[:, 1:3] = 1
        target = torch.zeros((2, 200))
        target[:, 2] = 1
        outcome = torch.tensor([1., -1.])
        weights = torch.tensor([1., .25])
        loss, actor, critic = distillation_loss(
            net, obs, mask, target, outcome, weights)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(actor), 0)
        self.assertGreater(float(critic), 0)

    def test_student_checkpoint_reloads_in_competition_agent(self):
        (Path.cwd() / "results").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=Path.cwd() / "results") as folder:
            checkpoint = Path(folder) / "student.pt"
            save_network(PpoNetwork(obs_dim=225), checkpoint,
                         metadata={"samples": 1})
            agent = PpoAgent(checkpoint)
            mask = np.zeros(200, dtype=np.uint8)
            mask[7] = 1
            self.assertEqual(agent.act(np.zeros(225), mask), 7)
            from training.teacher_decisions import policy_target
            policy, kind = policy_target(agent, [7, 8], 7,
                                         np.zeros(225, dtype=np.float32))
            self.assertEqual(kind, "ppo_probs")
            self.assertAlmostEqual(float(policy.sum()), 1)
            self.assertEqual(float(policy[9]), 0)

    def test_real_distillation_and_ppo_update(self):
        (Path.cwd() / "results").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=Path.cwd() / "results") as folder:
            root = Path(folder)
            collect_game((FirstLegal(), "Search1500"),
                         (FirstLegal(), "TradeBuilding"), seed=992,
                         out_stem=root / "game_00000", limits=[2, 2])
            initial = root / "initial.pt"
            final = root / "student.pt"
            save_network(PpoNetwork(obs_dim=225), initial, metadata={})
            info = train_student(initial, root, final,
                                 weights=ACTOR_WEIGHTS, epochs=1,
                                 batch_size=64, ppo_steps=16,
                                 ppo_envs=1, ppo_rollout=16, seed=3)
            self.assertEqual(info["ppo_updates"], 1)
            self.assertTrue(final.is_file())
            self.assertEqual(PpoAgent(final).obs_dim, 225)


class LoopTests(unittest.TestCase):
    def test_schedules_pair_seats_and_keep_seeds_separate(self):
        config = {"train_seed": 61000, "train_pairs": 1,
                  "eval_seed": 71000, "eval_pairs": 1}
        training = training_schedule(config, 0)
        no_student = training_schedule(config, 1)
        with_student = training_schedule(config, 1, include_student=True)
        evaluation = evaluation_schedule(config, 0)
        self.assertEqual(len(training), 20)
        self.assertEqual(len(no_student), 20)
        self.assertEqual(len(with_student), 26)
        self.assertEqual(no_student, with_student[:20])
        self.assertEqual(len(evaluation), 8)
        self.assertEqual({x["seed"] for x in training}, {61000})
        self.assertEqual({x["seed"] for x in evaluation}, {71000})
        self.assertIn(("Search1500", "Round@0.5"),
                      {(x["first"], x["second"]) for x in training})
        self.assertIn(("Round@0.5", "Search1500"),
                      {(x["first"], x["second"]) for x in training})
        final_config = dict(config, final_seed=81000, final_pairs=2)
        holdout = evaluation_schedule(final_config, 0, final=True)
        self.assertEqual(len(holdout), 12)
        self.assertEqual({x["seed"] for x in holdout}, {81000, 81001})
        self.assertNotIn("Previous", {x["opponent"] for x in holdout})

    def test_resume_does_not_recollect_completed_cycle(self):
        config = {"cycles": 1, "train_pairs": 1, "train_seed": 61000,
                  "eval_pairs": 1, "eval_seed": 71000, "epochs": 1,
                  "batch_size": 2, "actor_weights": ACTOR_WEIGHTS,
                  "learning_rate": 1e-4, "max_samples": 1000,
                  "ppo_steps": 0, "ppo_envs": 1, "ppo_rollout": 16,
                  "routine_s": .1, "nodes": 20, "mcts_simulations": 10}
        (Path.cwd() / "results").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=Path.cwd() / "results") as folder:
            output = Path(folder) / "run"
            with patch("tools.learn_from_teachers._collect", return_value=True) as collect, \
                 patch("tools.learn_from_teachers.train_student",
                       return_value={"samples": 1, "ppo_updates": 0}) as train, \
                 patch("tools.learn_from_teachers._evaluate",
                       return_value={name: {"valid": True, "score_rate": .6}
                                     for name in ("Previous", "Search1500",
                                                  "PPO", "TradeBuilding")}) as evaluate:
                first = run(config, output, max_hours=1)
                second = run(config, output, max_hours=1)
            self.assertEqual(first["status"], "completed")
            self.assertEqual(second["status"], "completed")
            self.assertEqual(collect.call_count, 1)
            self.assertEqual(train.call_count, 1)
            self.assertEqual(evaluate.call_count, 1)

    def test_final_holdout_is_separate_and_resume_safe(self):
        config = {"cycles": 1, "train_pairs": 1, "train_seed": 61000,
                  "eval_pairs": 1, "eval_seed": 71000,
                  "final_pairs": 1, "final_seed": 81000,
                  "epochs": 1, "batch_size": 2,
                  "actor_weights": ACTOR_WEIGHTS,
                  "learning_rate": 1e-4, "max_samples": 1000,
                  "ppo_steps": 0, "ppo_envs": 1, "ppo_rollout": 16,
                  "routine_s": .1, "nodes": 20, "mcts_simulations": 10}
        (Path.cwd() / "results").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=Path.cwd() / "results") as folder:
            output = Path(folder) / "run"
            def summary(*args, final=False, **kwargs):
                names = (("Search1500", "PPO", "TradeBuilding") if final else
                         ("Previous", "Search1500", "PPO", "TradeBuilding"))
                return {name: {"valid": True, "score_rate": .6} for name in names}
            with patch("tools.learn_from_teachers._collect", return_value=True), \
                 patch("tools.learn_from_teachers.train_student",
                       return_value={"samples": 1, "ppo_updates": 0}), \
                 patch("tools.learn_from_teachers._evaluate",
                       side_effect=summary) as evaluate:
                self.assertEqual(run(config, output, max_hours=1)["status"],
                                 "completed")
                self.assertEqual(run(config, output, max_hours=1)["status"],
                                 "completed")
            self.assertEqual(evaluate.call_count, 3)
            self.assertTrue((output / "final_holdout").is_dir())

    def test_evaluation_resume_skips_saved_games(self):
        config = {"eval_seed": 71000, "eval_pairs": 1,
                  "routine_s": .1, "nodes": 20, "mcts_simulations": 10}
        fake = {"scores": [10, 5], "winners": [0],
                "timeouts": [0, 0], "illegal": [0, 0],
                "tampered": [0, 0], "truncated": False}
        (Path.cwd() / "results").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=Path.cwd() / "results") as folder:
            directory = Path(folder)
            with patch("tools.learn_from_teachers._new_agent",
                       return_value=object()), \
                 patch("tools.learn_from_teachers.play_game",
                       return_value=fake) as play:
                first = _evaluate(config, 0, directory, "old.pt", "new.pt",
                                  time.monotonic()+60)
                second = _evaluate(config, 0, directory, "old.pt", "new.pt",
                                   time.monotonic()+60)
            self.assertEqual(first, second)
            self.assertEqual(play.call_count, 8)

    def test_configuration_is_frozen_and_seeds_are_disjoint(self):
        (Path.cwd() / "results").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=Path.cwd() / "results") as folder:
            out = Path(folder) / "run"
            _freeze_config(out, {"cycles": 2})
            _freeze_config(out, {"cycles": 2})
            with self.assertRaises(ValueError):
                _freeze_config(out, {"cycles": 3})
        with self.assertRaises(ValueError):
            _check_seed_ranges({"train_seed": 100, "train_pairs": 2,
                                "eval_seed": 103, "eval_pairs": 2,
                                "cycles": 2})


if __name__ == "__main__":
    unittest.main()
