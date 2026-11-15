"""Resumable mixed-teacher collection, student training, and holdout evaluation."""

import argparse
import json
import os
import time
from itertools import combinations
from pathlib import Path

import numpy as np

from agents.ppo_agent import PpoAgent
from tools.teacher_competition import make_agent, time_limit_for
from tournament.match import play_game
from training.teacher_decisions import _atomic_json, collect_game
from training.teacher_student import train_student


TEACHERS = ("Search1500", "Round@0.5", "MacroMCTS@1",
            "PPO", "TradeBuilding")
ACTOR_WEIGHTS = {"Search1500": 1.0, "Round": 1.0, "MacroMCTS": 1.0,
                 "PPO": 0.25, "TradeBuilding": 0.25}
BASELINE = Path(__file__).resolve().parents[1] / (
    "training/checkpoints/ppo_baseline_2p.pt")


def training_schedule(config, cycle, *, include_student=False):
    """Each pairing gets both seats on every development seed."""
    pairs = list(combinations(TEACHERS, 2))
    if cycle > 0 and include_student:
        pairs += [("Student", name) for name in TEACHERS[:3]]
    return [{"first": a if seat == 0 else b,
             "second": b if seat == 0 else a,
             "seed": config["train_seed"] + cycle * config["train_pairs"] + offset}
            for offset in range(config["train_pairs"])
            for a, b in pairs for seat in (0, 1)]


def evaluation_schedule(config, cycle, *, final=False):
    opponents = (("Search1500", "PPO", "TradeBuilding") if final else
                 ("Previous", "Search1500", "PPO", "TradeBuilding"))
    seed_start = (config["final_seed"] if final else
                  config["eval_seed"] + cycle * config["eval_pairs"])
    pairs = config["final_pairs"] if final else config["eval_pairs"]
    return [{"first": "Candidate" if seat == 0 else opponent,
             "second": opponent if seat == 0 else "Candidate",
             "opponent": opponent,
             "seed": seed_start + offset}
            for offset in range(pairs)
            for opponent in opponents for seat in (0, 1)]


def _freeze_config(out_dir, config):
    path = out_dir / "config.json"
    if path.is_file():
        if json.loads(path.read_text(encoding="utf-8")) != config:
            raise ValueError("settings changed; reuse the original command or choose a new out-dir")
    else:
        if out_dir.exists() and any(out_dir.iterdir()):
            raise FileExistsError("output directory has files but no config.json")
        _atomic_json(path, config)


def _teacher_config(config):
    return {"routine_s": config["routine_s"], "nodes": config["nodes"],
            "mcts_simulations": config["mcts_simulations"]}


def _new_agent(name, config, seed, best_path=None, candidate_path=None):
    if name in ("Student", "Previous", "Candidate"):
        path = candidate_path if name == "Candidate" else best_path
        agent = PpoAgent(path)
        # Warm PyTorch once before starting the real 0.1-second match clock.
        agent.act(np.zeros(225, dtype=np.float32),
                  np.ones(200, dtype=np.uint8))
        return agent
    return make_agent(name, _teacher_config(config), seed)


def _limit(name, config):
    return 0.1 if name in ("Student", "Previous", "Candidate") else (
        time_limit_for(name, _teacher_config(config)))


def _check_seed_ranges(config):
    train = range(config["train_seed"],
                  config["train_seed"] + config["cycles"] * config["train_pairs"])
    evaluation = range(config["eval_seed"],
                       config["eval_seed"] + config["cycles"] * config["eval_pairs"])
    if train.start < evaluation.stop and evaluation.start < train.stop:
        raise ValueError("training and evaluation seed ranges overlap")
    if config.get("final_pairs", 0):
        final = range(config["final_seed"],
                      config["final_seed"] + config["final_pairs"])
        for other in (train, evaluation):
            if final.start < other.stop and other.start < final.stop:
                raise ValueError("final seed range overlaps a previous range")


def _collect(config, cycle, cycle_dir, best_path, deadline):
    # The unmodified baseline is already in TEACHERS as PPO. Repeating it under
    # the Student label would duplicate its three search-teacher matchups.
    include_student = Path(best_path).resolve() != BASELINE.resolve()
    schedule = training_schedule(config, cycle, include_student=include_student)
    directory = cycle_dir / "games"
    directory.mkdir(parents=True, exist_ok=True)
    for index, item in enumerate(schedule):
        stem = directory / f"game_{index:05d}"
        if stem.with_suffix(".json").is_file():
            saved = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
            if saved["seed"] != item["seed"] or saved["players"] != [
                    item["first"], item["second"]]:
                raise ValueError(f"saved collection game disagrees with schedule: {stem}")
            continue
        if time.monotonic() >= deadline:
            return False
        first = _new_agent(item["first"], config, item["seed"], best_path)
        second = _new_agent(item["second"], config, item["seed"], best_path)
        meta = collect_game((first, item["first"]), (second, item["second"]),
                            seed=item["seed"], out_stem=stem,
                            limits=[_limit(item["first"], config),
                                    _limit(item["second"], config)])
        print(f"cycle={cycle+1} collect={index+1}/{len(schedule)} "
              f"{item['first']} vs {item['second']} seed={item['seed']} "
              f"valid={meta['valid']} decisions={meta['decisions']}", flush=True)
        _atomic_json(cycle_dir / "progress.json",
                     {"phase": "collect", "completed": index+1,
                      "total": len(schedule)})
    return True


def _evaluate(config, cycle, cycle_dir, best_path, candidate_path, deadline,
              *, final=False):
    schedule = evaluation_schedule(config, cycle, final=final)
    directory = cycle_dir / "evaluation"
    directory.mkdir(parents=True, exist_ok=True)
    for index, item in enumerate(schedule):
        path = directory / f"game_{index:05d}.json"
        if path.is_file():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if any(saved[key] != item[key] for key in item):
                raise ValueError(f"saved evaluation game disagrees with schedule: {path}")
            continue
        if time.monotonic() >= deadline:
            return None
        agents = [_new_agent(item["first"], config, item["seed"], best_path,
                             candidate_path),
                  _new_agent(item["second"], config, item["seed"], best_path,
                             candidate_path)]
        result = play_game(agents, seed=item["seed"],
                           time_limit_s=[_limit(item["first"], config),
                                         _limit(item["second"], config)])
        candidate_seat = 0 if item["first"] == "Candidate" else 1
        valid = not (result["truncated"] or any(
            result[key][seat] for key in ("timeouts", "illegal", "tampered")
            for seat in (0, 1)))
        record = dict(item, valid=valid, scores=result["scores"],
                      winners=result["winners"], timeouts=result["timeouts"],
                      illegal=result["illegal"], tampered=result["tampered"],
                      truncated=result["truncated"],
                      score=(0.5 if len(result["winners"]) > 1 else
                             float(candidate_seat in result["winners"])),
                      margin=result["scores"][candidate_seat] -
                      result["scores"][1-candidate_seat])
        _atomic_json(path, record)
        print(f"cycle={'final' if final else cycle+1} eval={index+1}/{len(schedule)} "
              f"Candidate vs {item['opponent']} seed={item['seed']} "
              f"score={record['score']} valid={valid}", flush=True)
        _atomic_json(cycle_dir / "progress.json",
                     {"phase": "evaluate", "completed": index+1,
                      "total": len(schedule)})
    records = [json.loads(path.read_text(encoding="utf-8"))
               for path in sorted(directory.glob("game_*.json"))]
    summary = {}
    opponents = (("Search1500", "PPO", "TradeBuilding") if final else
                 ("Previous", "Search1500", "PPO", "TradeBuilding"))
    for opponent in opponents:
        rows = [row for row in records if row["opponent"] == opponent]
        paired = []
        for seed in sorted({row["seed"] for row in rows}):
            pair = [row for row in rows if row["seed"] == seed]
            if len(pair) == 2:
                paired.append(sum(row["score"] for row in pair) / 2)
        ci = None
        if len(paired) > 1:
            rng = np.random.default_rng(0)
            values = np.asarray(paired)
            choices = rng.integers(0, len(values), size=(2000, len(values)))
            bounds = np.quantile(values[choices].mean(axis=1), [.025, .975])
            ci = [float(bounds[0]), float(bounds[1])]
        summary[opponent] = {
            "games": len(rows),
            "pairs": len(paired),
            "score_rate": sum(row["score"] for row in rows) / len(rows),
            "mean_margin": sum(row["margin"] for row in rows) / len(rows),
            "paired_ci95": ci,
            "faulty_games": sum(not row["valid"] for row in rows),
            "valid": all(row["valid"] for row in rows),
        }
    _atomic_json(cycle_dir / "evaluation_summary.json", summary)
    return summary


def run(config, out_dir, *, max_hours=12):
    _check_seed_ranges(config)
    if config["cycles"] < 1 or config["train_pairs"] < 1 or config["eval_pairs"] < 1:
        raise ValueError("cycles and seed pairs must be positive")
    if config.get("final_pairs", 0) < 0:
        raise ValueError("final pairs cannot be negative")
    if config["epochs"] < 1 or config["batch_size"] < 1 or max_hours <= 0:
        raise ValueError("epochs, batch size, and max-hours must be positive")
    if (config["learning_rate"] <= 0 or config["max_samples"] < 1
            or config["ppo_steps"] < 0 or config["ppo_envs"] < 1
            or config["ppo_rollout"] < 1 or config["routine_s"] <= 0
            or config["nodes"] < 1 or config["mcts_simulations"] < 1
            or any(value < 0 for value in config["actor_weights"].values())
            or not any(value > 0 for value in config["actor_weights"].values())):
        raise ValueError("learning and search budgets must be valid")
    out_dir = Path(out_dir).resolve()
    _freeze_config(out_dir, config)
    deadline = time.monotonic() + 3600 * max_hours
    best_path = BASELINE
    for cycle in range(config["cycles"]):
        cycle_dir = out_dir / f"cycle_{cycle+1:03d}"
        cycle_dir.mkdir(parents=True, exist_ok=True)
        decision_path = cycle_dir / "decision.json"
        if decision_path.is_file():
            decision = json.loads(decision_path.read_text(encoding="utf-8"))
            if decision["accepted"]:
                best_path = cycle_dir / "candidate.pt"
            continue
        if not _collect(config, cycle, cycle_dir, best_path, deadline):
            return {"status": "paused", "cycle": cycle+1, "phase": "collect"}
        if time.monotonic() >= deadline:
            return {"status": "paused", "cycle": cycle+1, "phase": "train_pending"}
        candidate = cycle_dir / "candidate.pt"
        game_dirs = [out_dir / f"cycle_{number+1:03d}" / "games"
                     for number in range(cycle+1)]
        info = train_student(best_path, game_dirs, candidate,
                             weights=config["actor_weights"],
                             epochs=config["epochs"],
                             batch_size=config["batch_size"],
                             learning_rate=config["learning_rate"],
                             max_samples=config["max_samples"],
                             ppo_steps=config["ppo_steps"],
                             ppo_envs=config["ppo_envs"],
                             ppo_rollout=config["ppo_rollout"],
                             seed=config["train_seed"]+cycle)
        print(f"cycle={cycle+1} student_saved={candidate} "
              f"samples={info['samples']} ppo_updates={info['ppo_updates']}",
              flush=True)
        summary = _evaluate(config, cycle, cycle_dir, best_path, candidate, deadline)
        if summary is None:
            return {"status": "paused", "cycle": cycle+1, "phase": "evaluate"}
        head_to_head = summary["Previous"]
        accepted = all(row["valid"] for row in summary.values()) and (
            head_to_head["score_rate"] > 0.55)
        decision = {"accepted": accepted, "previous": str(best_path),
                    "candidate": str(candidate), "head_to_head": head_to_head,
                    "evaluation": summary}
        _atomic_json(decision_path, decision)
        print(f"cycle={cycle+1} accepted={accepted} "
              f"candidate_vs_previous={head_to_head['score_rate']:.3f} "
              f"candidate_vs_Search1500={summary['Search1500']['score_rate']:.3f} "
              f"candidate_vs_PPO={summary['PPO']['score_rate']:.3f} "
              f"candidate_vs_TradeBuilding={summary['TradeBuilding']['score_rate']:.3f}",
              flush=True)
        if accepted:
            best_path = candidate
        _atomic_json(out_dir / "progress.json",
                     {"status": "running", "completed_cycles": cycle+1,
                      "total_cycles": config["cycles"],
                      "best_checkpoint": str(best_path)})
    if config.get("final_pairs", 0):
        final_dir = out_dir / "final_holdout"
        final_dir.mkdir(exist_ok=True)
        final_summary = _evaluate(config, config["cycles"], final_dir,
                                  best_path, best_path, deadline, final=True)
        if final_summary is None:
            return {"status": "paused", "phase": "final_holdout",
                    "best_checkpoint": str(best_path)}
        print(f"final_holdout={final_summary}", flush=True)
    result = {"status": "completed", "completed_cycles": config["cycles"],
              "best_checkpoint": str(best_path)}
    _atomic_json(out_dir / "progress.json", result)
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="results/diverse_teacher_learning")
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--train-pairs", type=int, default=2)
    parser.add_argument("--train-seed", type=int, default=61000)
    parser.add_argument("--eval-pairs", type=int, default=10)
    parser.add_argument("--eval-seed", type=int, default=71000)
    parser.add_argument("--final-pairs", type=int, default=20)
    parser.add_argument("--final-seed", type=int, default=81000)
    parser.add_argument("--routine-s", type=float, default=0.9)
    parser.add_argument("--nodes", type=int, default=1500)
    parser.add_argument("--mcts-simulations", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-samples", type=int, default=100000)
    parser.add_argument("--ppo-steps", type=int, default=2048)
    parser.add_argument("--ppo-envs", type=int, default=2)
    parser.add_argument("--ppo-rollout", type=int, default=256)
    parser.add_argument("--max-hours", type=float, default=12)
    parser.add_argument("--search-actor-weight", type=float, default=1.0)
    parser.add_argument("--round-actor-weight", type=float, default=1.0)
    parser.add_argument("--mcts-actor-weight", type=float, default=1.0)
    parser.add_argument("--ppo-actor-weight", type=float, default=0.25)
    parser.add_argument("--trade-actor-weight", type=float, default=0.25)
    args = parser.parse_args()
    config = vars(args).copy()
    out_dir = config.pop("out_dir")
    max_hours = config.pop("max_hours")
    config["actor_weights"] = {
        "Search1500": config.pop("search_actor_weight"),
        "Round": config.pop("round_actor_weight"),
        "MacroMCTS": config.pop("mcts_actor_weight"),
        "PPO": config.pop("ppo_actor_weight"),
        "TradeBuilding": config.pop("trade_actor_weight"),
    }
    return config, out_dir, max_hours


if __name__ == "__main__":
    settings, directory, hours = parse_args()
    print(run(settings, directory, max_hours=hours), flush=True)
