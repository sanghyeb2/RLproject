"""Resumable, paired-seat competition for offline two-player search teachers.

Budget mode screens RoundSearch and MacroMCTS against Search1500 and an
alpha-beta comparator given the same role clock. Final mode compares the three
chosen search methods and external baselines on untouched seeds. Every finished
game is saved before the next starts; rerun the exact command to resume.
"""

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from agents.macro_mcts_agent import MacroMctsAgent
from agents.ppo_agent import PpoAgent
from agents.role_budget_search_agent import RoleBudgetSearchAgent
from agents.round_search_agent import RoundSearchAgent
from agents.search_agent import SearchAgent, SearchLiteAgent
from agents.trade_building_agent import TradeBuildingAgent
from tournament.match import play_game


def budget_label(prefix, value):
    return f"{prefix}@{value:g}"


def make_schedule(config):
    """Return immutable-game descriptors, always paired on seed and seat."""
    mode = config["mode"]
    matchups = []
    if mode == "budget":
        for budget in config["budgets"]:
            round_name = budget_label("Round", budget)
            mcts_name = budget_label("MacroMCTS", budget)
            timed_name = budget_label("SearchTimed", budget)
            matchups.extend([
                (round_name, "Search1500"), (round_name, timed_name),
                (mcts_name, "Search1500"), (mcts_name, timed_name),
            ])
    elif mode == "final":
        contenders = ["Search1500",
                      budget_label("Round", config["round_budget"]),
                      budget_label("MacroMCTS", config["mcts_budget"])]
        for index, first in enumerate(contenders):
            for second in contenders[index + 1:]:
                matchups.append((first, second))
        for first in contenders:
            for external in config["external"]:
                if first != external:
                    matchups.append((first, external))
    else:
        raise ValueError("mode must be budget or final")
    schedule = []
    for focal, opponent in matchups:
        for offset in range(config["pairs"]):
            for seat in (0, 1):
                schedule.append({"focal": focal, "opponent": opponent,
                                 "seed": config["seed"] + offset, "seat": seat})
    return schedule


def make_agent(name, config, seed):
    if name == "Search1500":
        return SearchAgent(seed=seed)
    if name == "SearchLite":
        return SearchLiteAgent(seed=seed)
    if name == "PPO":
        return PpoAgent(Path(__file__).resolve().parents[1] /
                        "training/checkpoints/ppo_baseline_2p.pt")
    if name == "TradeBuilding":
        return TradeBuildingAgent()
    prefix, budget_text = name.split("@", 1)
    budget = float(budget_text)
    common = {"role_time_limit_s": budget, "time_limit_s": config["routine_s"],
              "node_budget": config["nodes"], "seed": seed}
    if prefix == "Round":
        return RoundSearchAgent(**common)
    if prefix == "MacroMCTS":
        return MacroMctsAgent(**common,
                              max_simulations=config["mcts_simulations"])
    if prefix == "SearchTimed":
        return RoleBudgetSearchAgent(**common)
    raise ValueError(f"unknown agent: {name}")


def time_limit_for(name, config):
    if "@" in name:
        budget = float(name.split("@", 1)[1])
        return max(budget, config["routine_s"]) + 0.5
    return 1.5


def summarize_games(records):
    grouped = defaultdict(list)
    for record in records:
        grouped[f"{record['focal']} vs {record['opponent']}"].append(record)
    summary = {}
    for matchup, games in grouped.items():
        seats_by_seed = defaultdict(set)
        scores_by_seed = defaultdict(list)
        for game in games:
            seats_by_seed[game["seed"]].add(game["seat"])
            scores_by_seed[game["seed"]].append(game["score"])
        pair_scores = np.asarray([
            sum(scores_by_seed[seed]) / 2
            for seed, seats in seats_by_seed.items() if seats == {0, 1}
        ], dtype=float)
        if len(pair_scores) > 1:
            rng = np.random.default_rng(0)
            indices = rng.integers(0, len(pair_scores), size=(2000, len(pair_scores)))
            ci = np.quantile(pair_scores[indices].mean(axis=1), [0.025, 0.975])
            paired_ci95 = [float(ci[0]), float(ci[1])]
        else:
            paired_ci95 = None
        summary[matchup] = {
            "games": len(games),
            "pairs": sum(seats == {0, 1} for seats in seats_by_seed.values()),
            "score_rate": sum(game["score"] for game in games) / len(games),
            "mean_margin": sum(game["margin"] for game in games) / len(games),
            "timeouts": sum(game["timeouts"] for game in games),
            "illegal": sum(game["illegal"] for game in games),
            "tampered": sum(game["tampered"] for game in games),
            "truncated": sum(bool(game["truncated"]) for game in games),
            "opponent_timeouts": sum(game.get("opponent_timeouts", 0) for game in games),
            "opponent_illegal": sum(game.get("opponent_illegal", 0) for game in games),
            "opponent_tampered": sum(game.get("opponent_tampered", 0) for game in games),
            "valid": all(not (game["timeouts"] or game["illegal"]
                              or game["tampered"] or game["truncated"]
                              or game.get("opponent_timeouts", 0)
                              or game.get("opponent_illegal", 0)
                              or game.get("opponent_tampered", 0)) for game in games),
            "paired_ci95": paired_ci95,
        }
    return summary


def select_best_budgets(summary, budgets, pairs):
    """Pick development winners only; never inspect holdout game results."""
    chosen = []
    for prefix in ("Round", "MacroMCTS"):
        options = []
        for budget in budgets:
            name = budget_label(prefix, budget)
            keys = (f"{name} vs Search1500",
                    f"{name} vs {budget_label('SearchTimed', budget)}")
            rows = [summary["matchups"].get(key) for key in keys]
            if any(row is None or not row["valid"] or row["games"] != 2 * pairs
                   for row in rows):
                continue
            score = sum(row["score_rate"] for row in rows) / 2
            margin = sum(row["mean_margin"] for row in rows) / 2
            options.append((score, margin, -budget, budget))
        if not options:
            raise ValueError(f"no complete fault-free development result for {prefix}")
        chosen.append(max(options)[-1])
    return tuple(chosen)


def _atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    os.replace(temporary, path)


def _load_config(out_dir, config):
    path = out_dir / "config.json"
    if path.is_file():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous != config:
            raise ValueError("run settings changed; use the original settings or a new out-dir")
        return
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError("output directory has files but no config.json")
    _atomic_json(path, config)


def run(config, out_dir, *, max_hours=12.0):
    if config["pairs"] < 1 or max_hours <= 0:
        raise ValueError("pairs and max-hours must be positive")
    if config["routine_s"] <= 0 or config["nodes"] < 1:
        raise ValueError("routine budget and node count must be positive")
    if config["mcts_simulations"] < 1:
        raise ValueError("MCTS simulation cap must be positive")
    if (any(value <= 0 for value in config["budgets"])
            or config["round_budget"] <= 0 or config["mcts_budget"] <= 0):
        raise ValueError("role budgets must be positive")
    out_dir = Path(out_dir).resolve()
    _load_config(out_dir, config)
    schedule = make_schedule(config)
    started = time.monotonic()
    game_dir = out_dir / "games"
    game_dir.mkdir(exist_ok=True)
    records = []
    for index, item in enumerate(schedule):
        path = game_dir / f"game_{index:05d}.json"
        if path.is_file():
            record = json.loads(path.read_text(encoding="utf-8"))
            if any(record[key] != item[key] for key in item):
                raise ValueError(f"saved game does not match schedule: {path}")
            records.append(record)
            continue
        if time.monotonic() - started >= max_hours * 3600:
            break
        seat = item["seat"]
        limits = ([time_limit_for(item["focal"], config),
                   time_limit_for(item["opponent"], config)] if seat == 0 else
                  [time_limit_for(item["opponent"], config),
                   time_limit_for(item["focal"], config)])
        game_started = time.perf_counter()
        for attempt in (1, 2):
            focal = make_agent(item["focal"], config, item["seed"])
            other = make_agent(item["opponent"], config, item["seed"])
            players = [focal, other] if seat == 0 else [other, focal]
            result = play_game(players, seed=item["seed"], time_limit_s=limits)
            faulty = (result["truncated"]
                      or any(result[key][s] for key in
                             ("timeouts", "illegal", "tampered") for s in (0, 1)))
            if not faulty or attempt == 2:
                break
            print(f"retrying game={index+1} seed={item['seed']} after a fault",
                  flush=True)
        record = dict(item)
        record.update({
            "score": 0.5 if len(result["winners"]) > 1
                     else float(seat in result["winners"]),
            "margin": result["scores"][seat] - result["scores"][1 - seat],
            "scores": result["scores"], "winners": result["winners"],
            "steps": result["steps"], "elapsed_s": time.perf_counter() - game_started,
            "timeouts": result["timeouts"][seat],
            "illegal": result["illegal"][seat],
            "tampered": result["tampered"][seat],
            "opponent_timeouts": result["timeouts"][1 - seat],
            "opponent_illegal": result["illegal"][1 - seat],
            "opponent_tampered": result["tampered"][1 - seat],
            "truncated": result["truncated"],
            "attempts": attempt,
        })
        _atomic_json(path, record)
        records.append(record)
        print(f"game={index+1}/{len(schedule)} {item['focal']} vs {item['opponent']} "
              f"seed={item['seed']} seat={seat} score={record['score']} "
              f"margin={record['margin']} faults="
              f"{record['timeouts']+record['illegal']+record['tampered']} "
              f"wall_s={record['elapsed_s']:.1f}", flush=True)
        _atomic_json(out_dir / "progress.json", {
            "completed": len(records), "total": len(schedule),
            "status": "running", "last_game": index + 1,
        })
    completed = len(records)
    summary = {"completed": completed, "total": len(schedule),
               "status": "completed" if completed == len(schedule) else "paused",
               "matchups": summarize_games(records)}
    _atomic_json(out_dir / "summary.json", summary)
    _atomic_json(out_dir / "progress.json", {
        "completed": completed, "total": len(schedule),
        "status": summary["status"],
    })
    print(f"status={summary['status']} completed={completed}/{len(schedule)} "
          f"summary={out_dir / 'summary.json'}", flush=True)
    for matchup, row in summary["matchups"].items():
        print(f"{matchup}: games={row['games']} pairs={row['pairs']} "
              f"score={row['score_rate']:.3f} "
              f"mean_margin={row['mean_margin']:+.1f} valid={row['valid']} "
              f"paired_ci95={row['paired_ci95']}", flush=True)
    return summary


def run_all(config, out_dir, *, max_hours=12.0):
    """Screen budgets, select each searcher's best, then run fresh-seed holdout."""
    if config["mode"] != "all":
        raise ValueError("run_all requires mode=all")
    if config["final_pairs"] < 1:
        raise ValueError("final pairs must be positive")
    development_range = range(config["seed"], config["seed"] + config["pairs"])
    holdout_range = range(config["final_seed"],
                          config["final_seed"] + config["final_pairs"])
    if (development_range.start < holdout_range.stop
            and holdout_range.start < development_range.stop):
        raise ValueError("development and holdout seed ranges overlap")
    if max_hours <= 0:
        raise ValueError("max-hours must be positive")
    out_dir = Path(out_dir).resolve()
    _load_config(out_dir, config)
    started = time.monotonic()
    development = dict(config, mode="budget")
    budget_result = run(development, out_dir / "budget", max_hours=max_hours)
    if budget_result["status"] != "completed":
        return {"status": "budget_paused", "budget": budget_result}
    round_budget, mcts_budget = select_best_budgets(
        budget_result, config["budgets"], config["pairs"])
    selection = {"round_budget": round_budget, "mcts_budget": mcts_budget,
                 "development_seed": config["seed"],
                 "holdout_seed": config["final_seed"]}
    selection_path = out_dir / "selection.json"
    if selection_path.is_file():
        previous = json.loads(selection_path.read_text(encoding="utf-8"))
        if previous != selection:
            raise ValueError("saved finalist selection changed")
    else:
        _atomic_json(selection_path, selection)
    print(f"selected Round@{round_budget:g}, MacroMCTS@{mcts_budget:g} "
          f"from development games; holdout starts at seed {config['final_seed']}",
          flush=True)
    remaining = max_hours - (time.monotonic() - started) / 3600
    if remaining <= 0:
        return {"status": "final_pending", "selection": selection,
                "budget": budget_result}
    final_config = dict(config, mode="final", pairs=config["final_pairs"],
                        seed=config["final_seed"], round_budget=round_budget,
                        mcts_budget=mcts_budget)
    final_result = run(final_config, out_dir / "final", max_hours=remaining)
    return {"status": final_result["status"], "selection": selection,
            "budget": budget_result, "final": final_result}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("budget", "final", "all"), required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=41000)
    parser.add_argument("--final-pairs", type=int, default=30)
    parser.add_argument("--final-seed", type=int, default=51000)
    parser.add_argument("--budgets", default="0.5,1,2.5")
    parser.add_argument("--round-budget", type=float, default=2.5)
    parser.add_argument("--mcts-budget", type=float, default=2.5)
    parser.add_argument("--external", default="PPO,TradeBuilding")
    parser.add_argument("--routine-s", type=float, default=0.9)
    parser.add_argument("--nodes", type=int, default=1500)
    parser.add_argument("--mcts-simulations", type=int, default=2000)
    parser.add_argument("--max-hours", type=float, default=12.0)
    args = parser.parse_args()
    try:
        budgets = [float(value) for value in args.budgets.split(",")]
    except ValueError:
        parser.error("--budgets must be comma-separated numbers")
    external = [value.strip() for value in args.external.split(",") if value.strip()]
    if not budgets or any(value <= 0 for value in budgets):
        parser.error("--budgets must contain positive numbers")
    if any(name not in {"PPO", "TradeBuilding", "SearchLite"}
           for name in external) or len(set(external)) != len(external):
        parser.error("--external must list distinct PPO,TradeBuilding,SearchLite names")
    config = {"mode": args.mode, "budgets": budgets, "pairs": args.pairs,
              "seed": args.seed, "round_budget": args.round_budget,
              "mcts_budget": args.mcts_budget, "external": external,
              "routine_s": args.routine_s, "nodes": args.nodes,
              "mcts_simulations": args.mcts_simulations}
    if args.mode == "all":
        config["final_pairs"] = args.final_pairs
        config["final_seed"] = args.final_seed
    return config, args.out_dir, args.max_hours


if __name__ == "__main__":
    config, out_dir, max_hours = parse_args()
    if config["mode"] == "all":
        run_all(config, out_dir, max_hours=max_hours)
    else:
        run(config, out_dir, max_hours=max_hours)
