"""Cost-aware mixed-opponent PPO from Cycle 3, with paired champion evaluation.

Run from the repository root with ``python -u -m tools.learn_from_opponents_v3``.
Every finished game and checkpoint is saved; rerun the same command to resume.
This is an offline trainer. The final competition agent remains a 0.1s PPO.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from agents.ppo_agent import PpoAgent
from tools.teacher_competition import (_atomic_json, _load_config, make_agent,
                                       time_limit_for)
from tournament.match import play_game
from training.mixed_opponent_ppo import collect_student_game, train_on_policy
from training.teacher_student import load_network


ROOT = Path(__file__).resolve().parents[1]
START = ROOT / "results/mixed_opponent_ppo_v2/cycle_003/student.pt"
PAST = (ROOT / "results/mixed_opponent_ppo_v2/cycle_001/student.pt",
        ROOT / "results/mixed_opponent_ppo_v2/cycle_002/student.pt")
CORE = ("PPO", "SearchLite", "Search1500", "Round@0.5",
        "MacroMCTS@0.5")
EVAL_OPPONENTS = CORE + ("TradeBuilding",)
SEARCH_CONFIG = {"routine_s": 0.9, "nodes": 1500,
                 "mcts_simulations": 2000}


def training_schedule(config, cycle):
    """Paired seats; 40 core + 4 trade + 4 past-student games by default."""
    start = config["train_seed"] + cycle * config["core_pairs"]
    items = []
    for opponent in CORE:
        for offset in range(config["core_pairs"]):
            for seat in (0, 1):
                items.append({"opponent": opponent, "seed": start+offset,
                              "seat": seat})
    for offset in range(config["trade_pairs"]):
        for seat in (0, 1):
            items.append({"opponent": "TradeBuilding", "seed": start+offset,
                          "seat": seat})
    for offset in range(config["past_pairs"]):
        for seat in (0, 1):
            items.append({"opponent": f"PastCycle{offset % 2 + 1}",
                          "seed": start+offset, "seat": seat})
    return items


def evaluation_schedule(config, cycle):
    start = config["eval_seed"] + cycle * config["eval_pairs"]
    return [{"model": model, "opponent": opponent,
             "seed": start+offset, "seat": seat}
            for offset in range(config["eval_pairs"])
            for opponent in EVAL_OPPONENTS
            for model in ("Candidate", "Champion")
            for seat in (0, 1)]


def _opponent(name, seed):
    if name.startswith("PastCycle"):
        agent = PpoAgent(PAST[int(name[-1])-1])
    else:
        agent = make_agent(name, SEARCH_CONFIG, seed)
    if isinstance(agent, PpoAgent):
        agent.act(np.zeros(225, dtype=np.float32),
                  np.ones(200, dtype=np.uint8))
    return agent


def _limit(name):
    return 0.1 if name.startswith("PastCycle") else time_limit_for(
        name, SEARCH_CONFIG)


def _collect(config, cycle, directory, latest, deadline):
    net = load_network(latest)
    net.eval()
    with torch.no_grad():
        net.get_action_and_value(torch.zeros(1, 225), torch.ones(1, 200))
    schedule = training_schedule(config, cycle)
    game_dir = directory / "games"
    for index, item in enumerate(schedule):
        if time.monotonic() >= deadline:
            return False
        seed, seat, name = item["seed"], item["seat"], item["opponent"]
        torch.manual_seed(seed * 2 + seat)
        meta = collect_student_game(
            net, _opponent(name, seed), seed=seed, seat=seat,
            opponent_name=name, out_stem=game_dir / f"game_{index:05d}",
            opponent_limit=_limit(name))
        print(f"cycle={cycle+1} train={index+1}/{len(schedule)} "
              f"vs={name} seed={seed} seat={seat} "
              f"valid={meta['valid']} reward={meta['reward']:+.0f}",
              flush=True)
        _atomic_json(directory / "progress.json", {
            "phase": "collect", "completed": index+1,
            "total": len(schedule)})
    return True


def _evaluate(config, cycle, directory, candidate, champion, deadline):
    schedule = evaluation_schedule(config, cycle)
    game_dir = directory / "evaluation"
    game_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for index, item in enumerate(schedule):
        path = game_dir / f"game_{index:05d}.json"
        if path.exists():
            row = json.loads(path.read_text(encoding="utf-8"))
            if any(row[key] != value for key, value in item.items()):
                raise ValueError(f"saved evaluation differs from schedule: {path}")
        else:
            if time.monotonic() >= deadline:
                return None
            model_path = candidate if item["model"] == "Candidate" else champion
            student = PpoAgent(model_path)
            student.act(np.zeros(225, dtype=np.float32),
                        np.ones(200, dtype=np.uint8))
            other = _opponent(item["opponent"], item["seed"])
            seat = item["seat"]
            agents = [student, other] if seat == 0 else [other, student]
            limits = ([0.1, _limit(item["opponent"])] if seat == 0 else
                      [_limit(item["opponent"]), 0.1])
            result = play_game(agents, seed=item["seed"],
                               time_limit_s=limits)
            valid = not result["truncated"] and not any(
                result[key][p] for key in ("timeouts", "illegal", "tampered")
                for p in (0, 1))
            row = {**item, "valid": valid,
                   "score": (0.5 if len(result["winners"]) > 1 else
                             float(seat in result["winners"])),
                   "margin": result["scores"][seat] -
                             result["scores"][1-seat],
                   "scores": result["scores"],
                   "timeouts": result["timeouts"],
                   "illegal": result["illegal"],
                   "tampered": result["tampered"],
                   "truncated": result["truncated"]}
            _atomic_json(path, row)
            print(f"cycle={cycle+1} eval={index+1}/{len(schedule)} "
                  f"{item['model']} vs {item['opponent']} "
                  f"score={row['score']} valid={valid}", flush=True)
        records.append(row)
        _atomic_json(directory / "progress.json", {
            "phase": "evaluate", "completed": index+1,
            "total": len(schedule)})
    summary = {"games": len(records), "valid": all(x["valid"] for x in records),
               "opponents": {}}
    for opponent in EVAL_OPPONENTS:
        summary["opponents"][opponent] = {}
        for model in ("Candidate", "Champion"):
            rows = [x for x in records if x["opponent"] == opponent
                    and x["model"] == model]
            summary["opponents"][opponent][model] = {
                "games": len(rows),
                "score_rate": sum(x["score"] for x in rows) / len(rows),
                "mean_margin": sum(x["margin"] for x in rows) / len(rows)}
    core_deltas = [summary["opponents"][name]["Candidate"]["score_rate"] -
                   summary["opponents"][name]["Champion"]["score_rate"]
                   for name in CORE]
    summary["core_score"] = {
        model: sum(summary["opponents"][name][model]["score_rate"]
                   for name in CORE) / len(CORE)
        for model in ("Candidate", "Champion")}
    summary["core_delta"] = sum(core_deltas) / len(core_deltas)
    summary["worst_core_delta"] = min(core_deltas)
    seed_deltas = []
    for seed in sorted({x["seed"] for x in records}):
        candidate_scores = [x["score"] for x in records if x["seed"] == seed
                            and x["opponent"] in CORE
                            and x["model"] == "Candidate"]
        champion_scores = [x["score"] for x in records if x["seed"] == seed
                           and x["opponent"] in CORE
                           and x["model"] == "Champion"]
        seed_deltas.append(float(np.mean(candidate_scores) -
                                 np.mean(champion_scores)))
    if len(seed_deltas) > 1:
        rng = np.random.default_rng(0)
        values = np.asarray(seed_deltas)
        choices = rng.integers(0, len(values), size=(5000, len(values)))
        summary["core_paired_ci95"] = np.quantile(
            values[choices].mean(axis=1), [.025, .975]).tolist()
    else:
        summary["core_paired_ci95"] = None
    summary["trade_delta"] = (
        summary["opponents"]["TradeBuilding"]["Candidate"]["score_rate"] -
        summary["opponents"]["TradeBuilding"]["Champion"]["score_rate"])
    _atomic_json(directory / "evaluation_summary.json", summary)
    return summary


def _check_config(config):
    for key in ("cycles", "core_pairs", "trade_pairs", "past_pairs",
                "eval_pairs", "epochs", "batch_size"):
        if config[key] < 1:
            raise ValueError(f"{key} must be positive")
    if config["learning_rate"] <= 0:
        raise ValueError("learning_rate must be positive")
    if max(config["trade_pairs"], config["past_pairs"]) > config["core_pairs"]:
        raise ValueError("trade_pairs and past_pairs cannot exceed core_pairs")
    train = range(config["train_seed"],
                  config["train_seed"] + config["cycles"] *
                  config["core_pairs"])
    evaluation = range(config["eval_seed"],
                       config["eval_seed"] + config["cycles"] *
                       config["eval_pairs"])
    if train.start < evaluation.stop and evaluation.start < train.stop:
        raise ValueError("training and evaluation seed ranges overlap")


def run(config, out_dir, *, max_hours):
    _check_config(config)
    if max_hours <= 0:
        raise ValueError("max_hours must be positive")
    for path in (START, *PAST):
        if not path.is_file():
            raise FileNotFoundError(path)
    out_dir = Path(out_dir).resolve()
    _load_config(out_dir, config)
    deadline = time.monotonic() + max_hours * 3600
    champion = latest = START
    regressions = 0
    for cycle in range(config["cycles"]):
        directory = out_dir / f"cycle_{cycle+1:03d}"
        directory.mkdir(parents=True, exist_ok=True)
        decision_path = directory / "decision.json"
        candidate = directory / "student.pt"
        if decision_path.exists():
            decision = json.loads(decision_path.read_text(encoding="utf-8"))
            if (decision["source"] != str(latest) or
                    decision["champion_before"] != str(champion)):
                raise ValueError(f"resume checkpoint mismatch: {decision_path}")
            champion = candidate if decision["accepted"] else champion
            latest = champion if decision["rolled_back"] else candidate
            regressions = decision["consecutive_regressions"]
            continue
        if not candidate.exists():
            if not _collect(config, cycle, directory, latest, deadline):
                return {"status": "paused", "cycle": cycle+1,
                        "phase": "collect"}
            if time.monotonic() >= deadline:
                return {"status": "paused", "cycle": cycle+1,
                        "phase": "train_pending"}
            info = train_on_policy(
                latest, directory / "games", candidate,
                seed=config["train_seed"] + cycle,
                learning_rate=config["learning_rate"],
                epochs=config["epochs"], batch_size=config["batch_size"])
            print(f"cycle={cycle+1} trained={candidate} "
                  f"valid_games={info['valid_games']} "
                  f"decisions={info['decisions']} "
                  f"approx_kl={info['approx_kl']:.4f}", flush=True)
        if time.monotonic() >= deadline:
            return {"status": "paused", "cycle": cycle+1,
                    "phase": "evaluate"}
        summary = _evaluate(config, cycle, directory, candidate, champion,
                            deadline)
        if summary is None:
            return {"status": "paused", "cycle": cycle+1,
                    "phase": "evaluate"}
        # The easy TradeBuilding matchup cannot compensate for a core decline.
        accepted = (summary["valid"] and summary["core_delta"] > 0.02 and
                    summary["worst_core_delta"] >= -0.25 and
                    summary["trade_delta"] >= -0.25)
        regressions = (regressions + 1 if summary["core_delta"] < -0.15 else 0)
        rolled_back = regressions >= 2
        decision = {"source": str(latest), "champion_before": str(champion),
                    "candidate": str(candidate), "accepted": accepted,
                    "rolled_back": rolled_back,
                    "consecutive_regressions": 0 if rolled_back else regressions,
                    "evaluation": summary}
        _atomic_json(decision_path, decision)
        if accepted:
            champion = candidate
        latest = champion if rolled_back else candidate
        if rolled_back:
            regressions = 0
        _atomic_json(out_dir / "progress.json", {
            "status": "running", "completed_cycles": cycle+1,
            "latest_checkpoint": str(latest),
            "champion_checkpoint": str(champion)})
        print(f"cycle={cycle+1} accepted={accepted} "
              f"rollback={rolled_back} core_delta={summary['core_delta']:+.3f} "
              f"worst_core_delta={summary['worst_core_delta']:+.3f} "
              f"trade_delta={summary['trade_delta']:+.3f} "
              f"core_ci95={summary['core_paired_ci95']}", flush=True)
    result = {"status": "completed", "completed_cycles": config["cycles"],
              "latest_checkpoint": str(latest),
              "champion_checkpoint": str(champion)}
    _atomic_json(out_dir / "progress.json", result)
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="results/mixed_opponent_ppo_v3")
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--core-pairs", type=int, default=4)
    parser.add_argument("--trade-pairs", type=int, default=2)
    parser.add_argument("--past-pairs", type=int, default=2)
    parser.add_argument("--eval-pairs", type=int, default=4)
    parser.add_argument("--train-seed", type=int, default=400000)
    parser.add_argument("--eval-seed", type=int, default=500000)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-hours", type=float, default=12)
    args = parser.parse_args()
    config = vars(args)
    output = config.pop("out_dir")
    hours = config.pop("max_hours")
    return config, output, hours


if __name__ == "__main__":
    settings, output, hours = parse_args()
    print(run(settings, output, max_hours=hours), flush=True)
