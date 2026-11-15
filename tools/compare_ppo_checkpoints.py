"""Compare baseline and three PPO checkpoints on identical new two-player seeds.

Every model plays both seats against each opponent on every seed. Games are
saved one at a time, and the exact same command resumes an interrupted run.
This is evaluation only: no checkpoint is updated or trained.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from agents.ppo_agent import PpoAgent
from tools.teacher_competition import (_atomic_json, _load_config, make_agent,
                                       summarize_games, time_limit_for)
from tournament.match import play_game


ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "Baseline": ROOT / "training/checkpoints/ppo_baseline_2p.pt",
    **{f"Cycle{i}": ROOT / f"results/mixed_opponent_ppo_v2/cycle_{i:03d}/student.pt"
       for i in (1, 2, 3)},
}
OPPONENTS = ("PPO", "SearchLite", "Search1500", "TradeBuilding")
SEARCH_CONFIG = {"routine_s": 0.9, "nodes": 1500,
                 "mcts_simulations": 2000}


def make_schedule(config):
    return [
        {"focal": model, "opponent": opponent,
         "seed": config["seed"] + offset, "seat": seat}
        for offset in range(config["pairs"])
        for opponent in config["opponents"]
        for model in config["models"]
        for seat in (0, 1)
    ]


def _warm(agent):
    agent.act(np.zeros(225, dtype=np.float32),
              np.ones(200, dtype=np.uint8))


def _play(item):
    seat = item["seat"]
    model = PpoAgent(MODELS[item["focal"]])
    _warm(model)
    other = make_agent(item["opponent"], SEARCH_CONFIG, item["seed"])
    if isinstance(other, PpoAgent):
        _warm(other)
    agents = [model, other] if seat == 0 else [other, model]
    other_limit = time_limit_for(item["opponent"], SEARCH_CONFIG)
    limits = [0.1, other_limit] if seat == 0 else [other_limit, 0.1]
    return play_game(agents, seed=item["seed"], time_limit_s=limits)


def _record(item, result, elapsed):
    seat = item["seat"]
    return {**item,
            "score": (0.5 if len(result["winners"]) > 1 else
                      float(seat in result["winners"])),
            "margin": result["scores"][seat] - result["scores"][1-seat],
            "scores": result["scores"], "winners": result["winners"],
            "steps": result["steps"], "elapsed_s": elapsed,
            "timeouts": result["timeouts"][seat],
            "illegal": result["illegal"][seat],
            "tampered": result["tampered"][seat],
            "opponent_timeouts": result["timeouts"][1-seat],
            "opponent_illegal": result["illegal"][1-seat],
            "opponent_tampered": result["tampered"][1-seat],
            "truncated": result["truncated"]}


def run(config, out_dir, *, max_hours):
    if config["pairs"] < 1 or max_hours <= 0:
        raise ValueError("pairs and max-hours must be positive")
    for name in config["models"]:
        if not MODELS[name].is_file():
            raise FileNotFoundError(MODELS[name])
    out_dir = Path(out_dir).resolve()
    _load_config(out_dir, config)
    schedule = make_schedule(config)
    directory = out_dir / "games"
    directory.mkdir(exist_ok=True)
    deadline = time.monotonic() + 3600 * max_hours
    records = []
    for index, item in enumerate(schedule):
        path = directory / f"game_{index:05d}.json"
        if path.is_file():
            record = json.loads(path.read_text(encoding="utf-8"))
            if any(record[key] != value for key, value in item.items()):
                raise ValueError(f"saved game disagrees with schedule: {path}")
        else:
            if time.monotonic() >= deadline:
                break
            started = time.perf_counter()
            result = _play(item)
            record = _record(item, result, time.perf_counter() - started)
            _atomic_json(path, record)
            print(f"game={index+1}/{len(schedule)} {item['focal']} vs "
                  f"{item['opponent']} seed={item['seed']} seat={item['seat']} "
                  f"score={record['score']} margin={record['margin']:+d} "
                  f"wall_s={record['elapsed_s']:.1f}", flush=True)
        records.append(record)
        _atomic_json(out_dir / "progress.json", {
            "status": "running", "completed": len(records),
            "total": len(schedule)})
    summary = {"status": ("completed" if len(records) == len(schedule)
                           else "paused"),
               "completed": len(records), "total": len(schedule),
               "matchups": summarize_games(records)}
    _atomic_json(out_dir / "summary.json", summary)
    _atomic_json(out_dir / "progress.json", {
        "status": summary["status"], "completed": len(records),
        "total": len(schedule)})
    print(f"status={summary['status']} completed={len(records)}/{len(schedule)} "
          f"summary={out_dir / 'summary.json'}", flush=True)
    for matchup, row in summary["matchups"].items():
        print(f"{matchup}: pairs={row['pairs']} "
              f"score={row['score_rate']:.3f} "
              f"margin={row['mean_margin']:+.1f} "
              f"valid={row['valid']} ci95={row['paired_ci95']}", flush=True)
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="results/checkpoint_comparison_v2")
    parser.add_argument("--seed", type=int, default=300000)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--max-hours", type=float, default=12)
    args = parser.parse_args()
    config = {"seed": args.seed, "pairs": args.pairs,
              "models": list(MODELS), "opponents": list(OPPONENTS)}
    return config, args.out_dir, args.max_hours


if __name__ == "__main__":
    settings, output, hours = parse_args()
    run(settings, output, max_hours=hours)
