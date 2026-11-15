"""Resumeable v2 PPO: learner games against mixed opponents, separate champion."""

import argparse
import json
import time
from pathlib import Path

import torch

from tools.learn_from_teachers import (BASELINE, _check_seed_ranges,
                                       _evaluate, _freeze_config)
from tools.teacher_competition import make_agent, time_limit_for
from training.mixed_opponent_ppo import collect_student_game, train_on_policy
from training.teacher_decisions import _atomic_json
from training.teacher_student import load_network


OPPONENTS = ("PPO", "SearchLite", "TradeBuilding")
TEACHER_CONFIG = {"routine_s": 0.9, "nodes": 1500,
                  "mcts_simulations": 2000}


def collection_schedule(config, cycle):
    return [(opponent, config["train_seed"] +
             cycle * config["train_pairs"] + offset, seat)
            for offset in range(config["train_pairs"])
            for opponent in OPPONENTS for seat in (0, 1)]


def run(config, out_dir, *, max_hours):
    if (config["cycles"] < 1 or config["train_pairs"] < 1 or
            config["eval_pairs"] < 1 or config["epochs"] < 1 or
            config["batch_size"] < 1 or config["learning_rate"] <= 0 or
            max_hours <= 0):
        raise ValueError("all budgets and learning parameters must be positive")
    _check_seed_ranges(config)
    out_dir = Path(out_dir).resolve()
    _freeze_config(out_dir, config)
    deadline = time.monotonic() + max_hours * 3600
    best = BASELINE
    latest = BASELINE
    severe_regressions = 0
    for cycle in range(config["cycles"]):
        directory = out_dir / f"cycle_{cycle+1:03d}"
        directory.mkdir(parents=True, exist_ok=True)
        decision_path = directory / "decision.json"
        candidate = directory / "student.pt"
        if decision_path.exists():
            decision = json.loads(decision_path.read_text(encoding="utf-8"))
            if decision["source"] != str(latest):
                raise ValueError(f"resume source mismatch in {decision_path}")
            best = candidate if decision["accepted"] else best
            latest = best if decision["rolled_back"] else candidate
            severe_regressions = decision["consecutive_regressions"]
            continue
        if not candidate.exists():
            net = load_network(latest)
            net.eval()
            with torch.no_grad():
                net.get_action_and_value(torch.zeros(1, 225),
                                         torch.ones(1, 200))
            games_dir = directory / "games"
            schedule = collection_schedule(config, cycle)
            for index, (opponent_name, seed, seat) in enumerate(schedule):
                if time.monotonic() >= deadline:
                    return {"status": "paused", "phase": "collect",
                            "cycle": cycle+1}
                torch.manual_seed(seed * 2 + seat)
                opponent = make_agent(opponent_name, TEACHER_CONFIG, seed)
                if opponent_name == "PPO":
                    import numpy as np
                    opponent.act(np.zeros(225, dtype=np.float32),
                                 np.ones(200, dtype=np.uint8))
                meta = collect_student_game(
                    net, opponent, seed=seed, seat=seat,
                    opponent_name=opponent_name,
                    out_stem=games_dir / f"game_{index:05d}",
                    opponent_limit=time_limit_for(opponent_name, TEACHER_CONFIG))
                print(f"cycle={cycle+1} collect={index+1}/{len(schedule)} "
                      f"vs={opponent_name} seed={seed} seat={seat} "
                      f"valid={meta['valid']} reward={meta['reward']:+.0f}",
                      flush=True)
            info = train_on_policy(
                latest, games_dir, candidate,
                seed=config["train_seed"]+cycle,
                learning_rate=config["learning_rate"],
                epochs=config["epochs"], batch_size=config["batch_size"])
            print(f"cycle={cycle+1} trained={candidate} "
                  f"games={info['valid_games']} steps={info['decisions']} "
                  f"kl={info['approx_kl']:.4f}", flush=True)
        if time.monotonic() >= deadline:
            return {"status": "paused", "phase": "evaluate",
                    "cycle": cycle+1}
        evaluation_config = {**config, **TEACHER_CONFIG}
        summary = _evaluate(evaluation_config, cycle, directory, best,
                            candidate, deadline)
        if summary is None:
            return {"status": "paused", "phase": "evaluate",
                    "cycle": cycle+1}
        head = summary["Previous"]
        accepted = (all(row["valid"] for row in summary.values()) and
                    head["score_rate"] > 0.55)
        severe_regressions = (severe_regressions + 1 if
                              head["score_rate"] < 0.30 else 0)
        rolled_back = severe_regressions >= 2
        decision = {"source": str(latest), "candidate": str(candidate),
                    "accepted": accepted, "rolled_back": rolled_back,
                    "consecutive_regressions": 0 if rolled_back else severe_regressions,
                    "evaluation": summary}
        _atomic_json(decision_path, decision)
        if accepted:
            best = candidate
        latest = best if rolled_back else candidate
        if rolled_back:
            severe_regressions = 0
        _atomic_json(out_dir / "progress.json", {
            "status": "running", "completed_cycles": cycle+1,
            "latest_checkpoint": str(latest), "best_checkpoint": str(best)})
        print(f"cycle={cycle+1} accepted={accepted} rollback={rolled_back} "
              f"vs_previous={head['score_rate']:.3f} "
              f"vs_PPO={summary['PPO']['score_rate']:.3f} "
              f"vs_Search1500={summary['Search1500']['score_rate']:.3f}",
              flush=True)
    if config["final_pairs"]:
        final = out_dir / "final_holdout"
        final.mkdir(exist_ok=True)
        evaluation_config = {**config, **TEACHER_CONFIG}
        summary = _evaluate(evaluation_config, config["cycles"], final, best, best,
                            deadline, final=True)
        if summary is None:
            return {"status": "paused", "phase": "final_holdout"}
        print(f"final_holdout={summary}", flush=True)
    result = {"status": "completed", "latest_checkpoint": str(latest),
              "best_checkpoint": str(best)}
    _atomic_json(out_dir / "progress.json", result)
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="results/mixed_opponent_ppo_v2")
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--train-pairs", type=int, default=8)
    parser.add_argument("--eval-pairs", type=int, default=10)
    parser.add_argument("--final-pairs", type=int, default=0)
    parser.add_argument("--train-seed", type=int, default=90000)
    parser.add_argument("--eval-seed", type=int, default=100000)
    parser.add_argument("--final-seed", type=int, default=200000)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--max-hours", type=float, default=12)
    args = parser.parse_args()
    config = vars(args)
    out_dir = config.pop("out_dir")
    max_hours = config.pop("max_hours")
    return config, out_dir, max_hours


if __name__ == "__main__":
    settings, output, hours = parse_args()
    print(run(settings, output, max_hours=hours), flush=True)
