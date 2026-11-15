"""Paired-seat, offline evaluation of the round-aware Puerto Rico teacher.

Example: python -m tools.eval_round_search --opponent Search --pairs 2
The teacher has seconds per move and is not a 0.1 s submission agent.
"""

import argparse
import time

import torch

from agents.action_value_agent import ActionValueAgent
from agents.ppo_agent import PpoAgent
from agents.round_search_agent import RoundSearchAgent
from agents.search_agent import SearchAgent, SearchLiteAgent
from agents.trade_building_agent import TradeBuildingAgent
from tournament.match import play_game


def opponent_factory(name):
    return {
        "PPO": lambda: PpoAgent("training/checkpoints/ppo_baseline_2p.pt"),
        "Search": SearchAgent,
        "SearchLite": SearchLiteAgent,
        "TradeBuilding": TradeBuildingAgent,
        "ActionValue": ActionValueAgent,
    }[name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opponent", choices=("PPO", "Search", "SearchLite",
                                                "TradeBuilding", "ActionValue"),
                        default="Search")
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=32001)
    parser.add_argument("--role-s", type=float, default=2.5)
    parser.add_argument("--routine-s", type=float, default=0.9)
    parser.add_argument("--nodes", type=int, default=1500)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    torch.set_num_threads(1)
    wins = 0.0
    margins = []
    faults = {"timeouts": 0, "illegal": 0, "tampered": 0}
    start = time.perf_counter()
    for offset in range(args.pairs):
        seed = args.seed + offset
        for seat in (0, 1):
            game_start = time.perf_counter()
            teacher = RoundSearchAgent(role_time_limit_s=args.role_s,
                                       time_limit_s=args.routine_s,
                                       node_budget=args.nodes, seed=seed)
            opponent = opponent_factory(args.opponent)()
            players = [teacher, opponent] if seat == 0 else [opponent, teacher]
            teacher_limit = max(args.role_s, args.routine_s) + 0.5
            limits = [teacher_limit, 1.5] if seat == 0 else [1.5, teacher_limit]
            result = play_game(players, seed=seed, time_limit_s=limits)
            wins += (0.5 if len(result["winners"]) > 1 else
                     float(seat in result["winners"]))
            margin = result["scores"][seat] - result["scores"][1 - seat]
            margins.append(margin)
            for key in faults:
                faults[key] += result[key][seat]
            print(f"seed={seed} seat={seat} margin={margin} "
                  f"win={seat in result['winners']} steps={result['steps']} "
                  f"timeouts={result['timeouts'][seat]} "
                  f"illegal={result['illegal'][seat]} "
                  f"tampered={result['tampered'][seat]} "
                  f"truncated={result['truncated']} "
                  f"wall_s={time.perf_counter()-game_start:.1f}", flush=True)
    print(f"summary opponent={args.opponent} score={wins}/{2*args.pairs} "
          f"mean_margin={sum(margins)/len(margins):.2f} "
          f"faults={faults} wall_s={time.perf_counter()-start:.1f}", flush=True)


if __name__ == "__main__":
    main()
