"""Long, resumable on-policy PPO training against a diverse opponent league.

All game seeds are drawn from system entropy, persisted before play, and never
reused for training, development evaluation, or final holdout. The student's
policy stays frozen while a full update batch is collected. Search opponents
are offline only; the submitted PPO still has a 0.1-second action budget.
"""

import argparse
import json
import multiprocessing as mp
import secrets
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from agents.ppo_agent import PpoAgent
from tools.teacher_competition import _atomic_json, _load_config, make_agent, time_limit_for
from tools.training_gain_monitor import evaluation_gain
from tournament.match import play_game
from training.mixed_opponent_ppo import collect_student_game, train_on_policy
from training.teacher_student import load_network


ROOT = Path(__file__).resolve().parents[1]
V3_PROGRESS = ROOT / "results/mixed_opponent_ppo_v3/progress.json"
V2_PAST = (ROOT / "results/mixed_opponent_ppo_v2/cycle_001/student.pt",
           ROOT / "results/mixed_opponent_ppo_v2/cycle_002/student.pt")
CORE = ("PPO", "SearchLite", "Search1500", "Round@0.5", "MacroMCTS@0.5")
ALL_OPPONENTS = CORE + ("TradeBuilding",)
PAIRS_PER_OPPONENT = {"PPO": 12, "SearchLite": 10, "Search1500": 12,
                      "Round@0.5": 12, "MacroMCTS@0.5": 12,
                      "Past": 4, "TradeBuilding": 2}
SEARCH_CONFIG = {"routine_s": 0.9, "nodes": 1500,
                 "mcts_simulations": 2000}
EXPECTED_GAMES = 2 * sum(PAIRS_PER_OPPONENT.values())
MAX_EXTRA_PAIRS = 10


def resolve_start(spec):
    if spec == "v3-champion":
        if not V3_PROGRESS.is_file():
            raise FileNotFoundError("v3 progress is missing; finish v3 or pass --start-checkpoint")
        record = json.loads(V3_PROGRESS.read_text(encoding="utf-8"))
        if record.get("status") != "completed":
            raise ValueError("v3 is still running; finish it or pass --start-checkpoint")
        path = Path(record["champion_checkpoint"])
    else:
        path = Path(spec).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.resolve()


def used_seeds(out_dir):
    result = set()
    for path in Path(out_dir).glob("update_*/train_schedule.json"):
        schedule = json.loads(path.read_text(encoding="utf-8"))
        result.update(item["seed"] for item in schedule["games"])
        result.add(schedule["update_seed"])
    for path in Path(out_dir).glob("update_*/eval_schedule.json"):
        result.update(item["seed"] for item in json.loads(
            path.read_text(encoding="utf-8"))["games"])
    path = Path(out_dir) / "final_holdout/schedule.json"
    if path.is_file():
        result.update(item["seed"] for item in json.loads(
            path.read_text(encoding="utf-8"))["games"])
    return result


def new_seed(used, *, bits=62):
    while True:
        seed = secrets.randbits(bits)
        if seed not in used:
            used.add(seed)
            return seed


def _past_pool(champion, start):
    paths = list(V2_PAST) + [start, champion]
    result = []
    for path in paths:
        path = Path(path).resolve()
        if path not in result:
            result.append(path)
    return result


def past_snapshot_pool(out_dir, update, start, external_checkpoints):
    """Frozen older policies plus this run's five-update milestones."""
    pool = []
    for checkpoint in external_checkpoints:
        path = Path(checkpoint).resolve()
        if path not in pool:
            pool.append(path)
    for number in range(5, update - 4, 5):
        path = (Path(out_dir) / f"update_{number:03d}/student.pt").resolve()
        if path.is_file() and path not in pool:
            pool.append(path)
    return pool or [Path(start).resolve()]


def train_schedule(out_dir, update, latest, champion, start, *, train_pairs=None,
                   past_pairs=0, past_checkpoints=(), recent_pairs=0):
    """Persist random paired games before any game starts."""
    pair_counts = PAIRS_PER_OPPONENT if train_pairs is None else train_pairs
    expected = 2 * (sum(pair_counts.values()) + past_pairs + recent_pairs)
    path = Path(out_dir) / f"update_{update:03d}/train_schedule.json"
    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["source_checkpoint"] != str(latest):
            raise ValueError(f"training source differs from saved schedule: {path}")
        if saved["expected_valid_games"] != expected:
            raise ValueError(f"training pair count differs from saved schedule: {path}")
        return saved
    used = used_seeds(out_dir)
    rng = secrets.SystemRandom()
    pool = _past_pool(champion, start)
    pairs = []
    for opponent, count in pair_counts.items():
        for _ in range(count):
            model_path = str(rng.choice(pool)) if opponent == "Past" else None
            pairs.append({"opponent": opponent, "opponent_checkpoint": model_path,
                          "seed": new_seed(used)})
    if past_pairs:
        past_pool = past_snapshot_pool(out_dir, update, start,
                                       past_checkpoints)
        selected = rng.sample(past_pool, min(past_pairs, len(past_pool)))
        selected.extend(rng.choice(past_pool)
                        for _ in range(past_pairs - len(selected)))
        for checkpoint in selected:
            pairs.append({"opponent": "Past",
                          "opponent_checkpoint": str(checkpoint),
                          "seed": new_seed(used)})
    for _ in range(recent_pairs):
        pairs.append({"opponent": "Past",
                      "opponent_checkpoint": str(latest),
                      "seed": new_seed(used)})
    rng.shuffle(pairs)
    games = [{**pair, "seat": seat} for pair in pairs for seat in (0, 1)]
    saved = {"source_checkpoint": str(latest),
             "update_seed": new_seed(used, bits=32), "games": games,
             "expected_valid_games": expected}
    _atomic_json(path, saved)
    return saved


def eval_schedule(out_dir, update, candidate, champion, pairs,
                  past_checkpoints=()):
    past_paths = [str(Path(path).resolve()) for path in past_checkpoints]
    path = Path(out_dir) / f"update_{update:03d}/eval_schedule.json"
    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if (saved["candidate"] != str(candidate) or
                saved["champion"] != str(champion) or
                saved["pairs"] != pairs or
                saved.get("past_checkpoints", []) != past_paths):
            raise ValueError(f"evaluation settings differ from saved schedule: {path}")
        return saved
    used = used_seeds(out_dir)
    games = []
    for _ in range(pairs):
        seed = new_seed(used)
        for opponent in ALL_OPPONENTS:
            for model in ("Candidate", "Champion"):
                for seat in (0, 1):
                    games.append({"seed": seed, "opponent": opponent,
                                  "model": model, "seat": seat})
        for number, checkpoint in enumerate(past_paths, 1):
            for model in ("Candidate", "Champion"):
                for seat in (0, 1):
                    games.append({"seed": seed, "opponent": f"Past:{number}",
                                  "opponent_checkpoint": checkpoint,
                                  "model": model, "seat": seat})
    saved = {"candidate": str(candidate), "champion": str(champion),
             "pairs": pairs, "past_checkpoints": past_paths,
             "games": games}
    _atomic_json(path, saved)
    return saved


def make_opponent(item):
    if item["opponent"] == "Past" or item["opponent"].startswith("Past:"):
        agent = PpoAgent(item["opponent_checkpoint"])
    else:
        agent = make_agent(item["opponent"], SEARCH_CONFIG, item["seed"])
    if isinstance(agent, PpoAgent):
        agent.act(np.zeros(225, dtype=np.float32),
                  np.ones(200, dtype=np.uint8))
    return agent


def opponent_limit(name):
    return 0.1 if name == "Past" or name.startswith("Past:") else time_limit_for(name, SEARCH_CONFIG)


def _game_stem(directory, index):
    return Path(directory) / "games" / f"game_{index:05d}"


_WORKER_NET = None


def _init_collect_worker(checkpoint):
    global _WORKER_NET
    _WORKER_NET = load_network(checkpoint)
    _WORKER_NET.eval()
    with torch.no_grad():
        _WORKER_NET.get_action_and_value(torch.zeros(1, 225),
                                         torch.ones(1, 200))


def _collect_worker(index, item, stem):
    if _WORKER_NET is None:
        raise RuntimeError("collection worker has no policy")
    seed, seat = item["seed"], item["seat"]
    torch.manual_seed(seed * 2 + seat)
    meta = collect_student_game(
        _WORKER_NET, make_opponent(item), seed=seed, seat=seat,
        opponent_name=item["opponent"], out_stem=stem,
        opponent_limit=opponent_limit(item["opponent"]))
    return index, meta


def _saved_training_meta(stem, item):
    meta_path = stem.with_suffix(".json")
    if not meta_path.is_file():
        return None
    if not stem.with_suffix(".npz").is_file():
        raise FileNotFoundError(stem.with_suffix(".npz"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if (meta["seed"], meta["seat"], meta["opponent"]) != (
            item["seed"], item["seat"], item["opponent"]):
        raise ValueError(f"saved game differs from schedule: {meta_path}")
    return meta


def collect_update(out_dir, update, latest, champion, start, deadline,
                   *, workers=1, train_pairs=None, past_pairs=0,
                   past_checkpoints=(), recent_pairs=0):
    directory = Path(out_dir) / f"update_{update:03d}"
    schedule = train_schedule(out_dir, update, latest, champion, start,
                              train_pairs=train_pairs, past_pairs=past_pairs,
                              past_checkpoints=past_checkpoints,
                              recent_pairs=recent_pairs)
    expected = schedule["expected_valid_games"]
    if workers == 1:
        net = load_network(latest)
        net.eval()
        with torch.no_grad():
            net.get_action_and_value(torch.zeros(1, 225),
                                     torch.ones(1, 200))
    while True:
        games = schedule["games"]
        pending = []
        for index, item in enumerate(games):
            stem = _game_stem(directory, index)
            if _saved_training_meta(stem, item) is None:
                pending.append((index, item, stem))
        completed = len(games) - len(pending)
        if workers == 1:
            for index, item, stem in pending:
                if time.monotonic() >= deadline:
                    return None
                torch.manual_seed(item["seed"] * 2 + item["seat"])
                meta = collect_student_game(
                    net, make_opponent(item), seed=item["seed"],
                    seat=item["seat"], opponent_name=item["opponent"],
                    out_stem=stem,
                    opponent_limit=opponent_limit(item["opponent"]))
                completed += 1
                print(f"update={update} train={completed}/{len(games)} "
                      f"vs={item['opponent']} seat={item['seat']} "
                      f"valid={meta['valid']} reward={meta['reward']:+.0f}",
                      flush=True)
                _atomic_json(directory / "progress.json", {
                    "phase": "collect", "completed": completed,
                    "total": len(games)})
        elif pending:
            with ProcessPoolExecutor(max_workers=workers,
                                     mp_context=mp.get_context("spawn"),
                                     initializer=_init_collect_worker,
                                     initargs=(str(latest),)) as pool:
                for offset in range(0, len(pending), workers * 2):
                    if time.monotonic() >= deadline:
                        return None
                    chunk = pending[offset:offset + workers * 2]
                    futures = {pool.submit(_collect_worker, *entry): entry
                               for entry in chunk}
                    for future in as_completed(futures):
                        index, meta = future.result()
                        item = games[index]
                        completed += 1
                        print(f"update={update} train={completed}/{len(games)} "
                              f"vs={item['opponent']} seat={item['seat']} "
                              f"valid={meta['valid']} reward={meta['reward']:+.0f}",
                              flush=True)
                        _atomic_json(directory / "progress.json", {
                            "phase": "collect", "completed": completed,
                            "total": len(games)})
        metas = [json.loads(_game_stem(directory, i).with_suffix(".json")
                            .read_text(encoding="utf-8"))
                 for i in range(len(games))]
        valid = sum(bool(meta["valid"]) for meta in metas)
        if valid >= expected:
            return {"valid_games": valid, "scheduled_games": len(games)}
        extra_pairs = (len(games) - expected) // 2
        if extra_pairs >= MAX_EXTRA_PAIRS:
            raise RuntimeError(f"too many invalid games in update {update}")
        invalid_items = [item for item, meta in zip(games, metas)
                         if not meta["valid"]]
        bad = invalid_items[extra_pairs % len(invalid_items)]
        used = used_seeds(out_dir)
        pair = {"seed": new_seed(used), "opponent": bad["opponent"],
                "opponent_checkpoint": bad["opponent_checkpoint"]}
        schedule["games"].extend({**pair, "seat": seat} for seat in (0, 1))
        _atomic_json(directory / "train_schedule.json", schedule)
        print(f"update={update} appended_replacement_pair "
              f"valid={valid}/{expected}", flush=True)


def _play_evaluation(item, model_path):
    student = PpoAgent(model_path)
    student.act(np.zeros(225, dtype=np.float32),
                np.ones(200, dtype=np.uint8))
    other = make_opponent(item)
    seat = item["seat"]
    agents = [student, other] if seat == 0 else [other, student]
    limits = ([0.1, opponent_limit(item["opponent"])] if seat == 0 else
              [opponent_limit(item["opponent"]), 0.1])
    result = play_game(agents, seed=item["seed"], time_limit_s=limits)
    valid = not result["truncated"] and not any(
        result[key][p] for key in ("timeouts", "illegal", "tampered")
        for p in (0, 1))
    return {**item, "valid": valid,
            "score": (0.5 if len(result["winners"]) > 1 else
                      float(seat in result["winners"])),
            "margin": result["scores"][seat] -
                      result["scores"][1-seat],
            "scores": result["scores"],
            "timeouts": result["timeouts"],
            "illegal": result["illegal"],
            "tampered": result["tampered"],
            "truncated": result["truncated"]}


def summarize_evaluation(records, labels):
    summary = {"games": len(records),
               "valid": all(row["valid"] for row in records),
               "opponents": {}, "core_score": {}}
    extra_opponents = sorted({row["opponent"] for row in records}
                             - set(ALL_OPPONENTS))
    for opponent in (*ALL_OPPONENTS, *extra_opponents):
        summary["opponents"][opponent] = {}
        for model in labels:
            rows = [row for row in records if row["opponent"] == opponent
                    and row["model"] == model]
            seed_means = [np.mean([row["score"] for row in rows
                                   if row["seed"] == seed])
                          for seed in sorted({row["seed"] for row in rows})]
            if len(seed_means) > 1:
                rng = np.random.default_rng(0)
                values = np.asarray(seed_means)
                choices = rng.integers(0, len(values),
                                       size=(5000, len(values)))
                ci = np.quantile(values[choices].mean(axis=1),
                                 [.025, .975]).tolist()
            else:
                ci = None
            summary["opponents"][opponent][model] = {
                "games": len(rows),
                "score_rate": sum(row["score"] for row in rows) / len(rows),
                "mean_margin": sum(row["margin"] for row in rows) / len(rows),
                "faulty_games": sum(not row["valid"] for row in rows),
                "paired_ci95": ci}
    for model in labels:
        summary["core_score"][model] = sum(
            summary["opponents"][name][model]["score_rate"]
            for name in CORE) / len(CORE)
    if len(labels) == 2:
        first, second = labels
        deltas = [summary["opponents"][name][first]["score_rate"] -
                  summary["opponents"][name][second]["score_rate"]
                  for name in CORE]
        summary["core_delta"] = sum(deltas) / len(deltas)
        summary["worst_core_delta"] = min(deltas)
        summary["trade_delta"] = (
            summary["opponents"]["TradeBuilding"][first]["score_rate"] -
            summary["opponents"]["TradeBuilding"][second]["score_rate"])
        by_seed = []
        for seed in sorted({row["seed"] for row in records}):
            scores = {model: [row["score"] for row in records
                              if row["seed"] == seed and
                              row["opponent"] in CORE and
                              row["model"] == model]
                      for model in labels}
            by_seed.append(float(np.mean(scores[first]) -
                                 np.mean(scores[second])))
        if len(by_seed) > 1:
            rng = np.random.default_rng(0)
            values = np.asarray(by_seed)
            choices = rng.integers(0, len(values),
                                   size=(5000, len(values)))
            summary["core_paired_ci95"] = np.quantile(
                values[choices].mean(axis=1), [.025, .975]).tolist()
        else:
            summary["core_paired_ci95"] = None
    return summary


def _eval_worker(index, item, model_path):
    return index, _play_evaluation(item, model_path)


def _evaluation_games(schedule, game_dir, model_paths, progress_path,
                      deadline, workers, label, phase):
    games = schedule["games"]
    records = [None] * len(games)
    pending = []
    for index, item in enumerate(games):
        path = game_dir / f"game_{index:05d}.json"
        if path.is_file():
            row = json.loads(path.read_text(encoding="utf-8"))
            if any(row[key] != value for key, value in item.items()):
                raise ValueError(f"saved evaluation differs from schedule: {path}")
            records[index] = row
        else:
            pending.append((index, item, str(model_paths[item["model"]])))
    completed = len(games) - len(pending)

    def save(index, row):
        nonlocal completed
        _atomic_json(game_dir / f"game_{index:05d}.json", row)
        records[index] = row
        completed += 1
        item = games[index]
        print(f"{label}={completed}/{len(games)} "
              f"{item['model']} vs {item['opponent']} "
              f"score={row['score']} valid={row['valid']}", flush=True)
        _atomic_json(progress_path, {"phase": phase, "completed": completed,
                                     "total": len(games)})

    if workers == 1:
        for entry in pending:
            if time.monotonic() >= deadline:
                return None
            save(*_eval_worker(*entry))
    elif pending:
        with ProcessPoolExecutor(max_workers=workers,
                                 mp_context=mp.get_context("spawn")) as pool:
            for offset in range(0, len(pending), workers * 2):
                if time.monotonic() >= deadline:
                    return None
                chunk = pending[offset:offset + workers * 2]
                futures = [pool.submit(_eval_worker, *entry) for entry in chunk]
                for future in as_completed(futures):
                    save(*future.result())
    return records


def evaluate_update(out_dir, update, candidate, champion, pairs, deadline,
                    *, workers=1, past_checkpoints=()):
    directory = Path(out_dir) / f"update_{update:03d}"
    schedule = eval_schedule(out_dir, update, candidate, champion, pairs,
                             past_checkpoints=past_checkpoints)
    game_dir = directory / "evaluation"
    game_dir.mkdir(parents=True, exist_ok=True)
    records = _evaluation_games(
        schedule, game_dir, {"Candidate": candidate, "Champion": champion},
        directory / "progress.json", deadline, workers,
        f"update={update} eval", "evaluate")
    if records is None:
        return None
    summary = summarize_evaluation(records, ("Candidate", "Champion"))
    _atomic_json(directory / "evaluation_summary.json", summary)
    return summary


def final_schedule(out_dir, start, champion, latest, pairs):
    path = Path(out_dir) / "final_holdout/schedule.json"
    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["pairs"] != pairs or saved["models"] != {
                "Start": str(start), "Champion": str(champion),
                "Latest": str(latest)}:
            raise ValueError("final holdout models or pairs changed")
        return saved
    used = used_seeds(out_dir)
    models = {"Start": str(start), "Champion": str(champion),
              "Latest": str(latest)}
    # Compare distinct checkpoints only; a champion may also be the latest.
    distinct = {}
    for label, checkpoint in models.items():
        if checkpoint not in distinct.values():
            distinct[label] = checkpoint
    games = []
    for _ in range(pairs):
        seed = new_seed(used)
        for opponent in ALL_OPPONENTS:
            for model in distinct:
                for seat in (0, 1):
                    games.append({"seed": seed, "opponent": opponent,
                                  "model": model, "seat": seat})
    saved = {"pairs": pairs, "models": models, "distinct_models": distinct,
             "games": games}
    _atomic_json(path, saved)
    return saved


def evaluate_final(out_dir, start, champion, latest, pairs, deadline,
                   *, workers=1):
    directory = Path(out_dir) / "final_holdout"
    schedule = final_schedule(out_dir, start, champion, latest, pairs)
    game_dir = directory / "games"
    game_dir.mkdir(parents=True, exist_ok=True)
    records = _evaluation_games(
        schedule, game_dir, schedule["distinct_models"],
        directory / "progress.json", deadline, workers,
        "final", "final_holdout")
    if records is None:
        return None
    summary = summarize_evaluation(records, tuple(schedule["distinct_models"]))
    summary["models"] = schedule["distinct_models"]
    _atomic_json(directory / "summary.json", summary)
    return summary


def _check_settings(settings):
    for key in ("updates", "eval_every", "eval_pairs", "epochs",
                "batch_size", "final_pairs"):
        minimum = 0 if key == "final_pairs" else 1
        if settings[key] < minimum:
            raise ValueError(f"{key} must be at least {minimum}")
    if settings["learning_rate"] <= 0 or settings["max_kl"] <= 0:
        raise ValueError("learning_rate and max_kl must be positive")
    score_shaping = settings.get("score_shaping", 0.0)
    if not np.isfinite(score_shaping) or score_shaping < 0:
        raise ValueError("score_shaping must be finite and nonnegative")
    train_pairs = settings.get("train_pairs")
    past_pairs = settings.get("past_pairs", 0)
    if type(past_pairs) is not int or past_pairs < 0:
        raise ValueError("past_pairs must be a nonnegative integer")
    recent_pairs = settings.get("recent_pairs", 0)
    if type(recent_pairs) is not int or recent_pairs < 0:
        raise ValueError("recent_pairs must be a nonnegative integer")
    if any(not Path(path).is_file()
           for path in settings.get("past_checkpoints", ())):
        raise FileNotFoundError("a past checkpoint is missing")
    if any(not Path(path).is_file()
           for path in settings.get("eval_past_checkpoints", ())):
        raise FileNotFoundError("an evaluation past checkpoint is missing")
    if settings.get("league_acceptance") and not settings.get(
            "eval_past_checkpoints"):
        raise ValueError("league acceptance requires eval_past_checkpoints")
    if settings.get("ppo_league_acceptance") and not settings.get(
            "eval_past_checkpoints"):
        raise ValueError("PPO league acceptance requires eval_past_checkpoints")
    if settings.get("league_acceptance") and settings.get(
            "ppo_league_acceptance"):
        raise ValueError("choose only one league acceptance rule")
    if train_pairs is not None:
        if (not isinstance(train_pairs, dict) or not train_pairs or
                any(name not in ALL_OPPONENTS or
                    type(count) is not int or count < 1
                    for name, count in train_pairs.items())):
            raise ValueError("train_pairs must contain known opponents with positive pair counts")
    elif EXPECTED_GAMES != 2 * sum(PAIRS_PER_OPPONENT.values()):
        raise ValueError("expected game count differs from opponent schedule")


def accept_candidate(summary, train_pairs=None, *, league_acceptance=False,
                     ppo_league_acceptance=False):
    if not summary["valid"]:
        return False
    if ppo_league_acceptance:
        names = ["PPO"] + [name for name in summary["opponents"]
                           if name.startswith("Past:")]
        gains = [summary["opponents"][name]["Candidate"]["score_rate"] -
                 summary["opponents"][name]["Champion"]["score_rate"]
                 for name in names]
        return bool(len(names) > 1 and np.mean(gains) > 0.03
                    and min(gains) >= -0.10
                    and summary["core_delta"] >= -0.05
                    and summary["worst_core_delta"] >= -0.15
                    and summary["trade_delta"] >= -0.20)
    if league_acceptance:
        historical = [values for name, values in summary["opponents"].items()
                      if name.startswith("Past:")]
        return bool(historical and summary["core_delta"] > 0.03
                    and summary["worst_core_delta"] >= -0.10
                    and summary["trade_delta"] >= -0.15
                    and all(values["Candidate"]["score_rate"] -
                            values["Champion"]["score_rate"] >= -0.10
                            for values in historical))
    if train_pairs is None:
        return (summary["core_delta"] > 0.03
                and summary["worst_core_delta"] >= -0.20
                and summary["trade_delta"] >= -0.25)
    target_deltas = [
        summary["opponents"][name]["Candidate"]["score_rate"] -
        summary["opponents"][name]["Champion"]["score_rate"]
        for name in train_pairs]
    return bool(np.mean(target_deltas) > 0.03
                and min(target_deltas) >= 0
                and summary["core_delta"] >= 0
                and summary["worst_core_delta"] >= -0.20
                and summary["trade_delta"] >= -0.25)


def record_champion_history(out_dir, start):
    """Preserve every promoted champion and recover any missed ledger writes."""
    root = Path(out_dir)
    path = root / "champion_history.json"
    if path.is_file():
        champions = json.loads(path.read_text(encoding="utf-8"))["champions"]
        if not champions or champions[0] != {
                "update": 0, "checkpoint": str(start)}:
            raise ValueError(f"champion history has a different start: {path}")
    else:
        champions = [{"update": 0, "checkpoint": str(start)}]
    known = {entry["update"]: entry["checkpoint"] for entry in champions}
    changed = not path.is_file()
    for path in sorted(root.glob("update_*/decision.json")):
        decision = json.loads(path.read_text(encoding="utf-8"))
        if decision.get("accepted"):
            number = decision["update"]
            checkpoint = decision["champion_after"]
            if number in known and known[number] != checkpoint:
                raise ValueError(f"champion history conflicts with {path}")
            if number not in known:
                champions.append({"update": number,
                                  "checkpoint": checkpoint})
                known[number] = checkpoint
                changed = True
    ledger_path = root / "champion_history.json"
    if changed:
        _atomic_json(ledger_path, {"champions": champions})
    return {"champions": champions}


def run(settings, out_dir, *, max_hours, workers=1):
    _check_settings(settings)
    if max_hours <= 0:
        raise ValueError("max_hours must be positive")
    if workers < 1:
        raise ValueError("workers must be positive")
    start = Path(settings["start_checkpoint"])
    if not start.is_file():
        raise FileNotFoundError(start)
    for path in V2_PAST:
        if not path.is_file():
            raise FileNotFoundError(path)
    out_dir = Path(out_dir).resolve()
    _load_config(out_dir, settings)
    record_champion_history(out_dir, start)
    deadline = time.monotonic() + 3600 * max_hours
    latest = champion = start
    for update in range(1, settings["updates"] + 1):
        directory = out_dir / f"update_{update:03d}"
        directory.mkdir(parents=True, exist_ok=True)
        decision_path = directory / "decision.json"
        candidate = directory / "student.pt"
        if decision_path.is_file():
            decision = json.loads(decision_path.read_text(encoding="utf-8"))
            if (decision["source"] != str(latest) or
                    decision["champion_before"] != str(champion)):
                raise ValueError(f"resume checkpoint mismatch: {decision_path}")
            latest = Path(decision["latest_after"])
            champion = Path(decision["champion_after"])
            continue
        if not candidate.is_file():
            collected = collect_update(out_dir, update, latest, champion,
                                       start, deadline, workers=workers,
                                       train_pairs=settings.get("train_pairs"),
                                       past_pairs=settings.get("past_pairs", 0),
                                       recent_pairs=settings.get("recent_pairs", 0),
                                       past_checkpoints=settings.get(
                                           "past_checkpoints", ()))
            if collected is None:
                return {"status": "paused", "update": update,
                        "phase": "collect"}
            if time.monotonic() >= deadline:
                return {"status": "paused", "update": update,
                        "phase": "train_pending"}
            schedule = train_schedule(
                out_dir, update, latest, champion, start,
                train_pairs=settings.get("train_pairs"),
                past_pairs=settings.get("past_pairs", 0),
                recent_pairs=settings.get("recent_pairs", 0),
                past_checkpoints=settings.get("past_checkpoints", ()))
            info = train_on_policy(
                latest, directory / "games", candidate,
                seed=schedule["update_seed"] % (2**32),
                learning_rate=settings["learning_rate"],
                epochs=settings["epochs"],
                batch_size=settings["batch_size"],
                score_shaping=settings.get("score_shaping", 0.0))
        else:
            if not (directory / "train_schedule.json").is_file():
                raise ValueError(f"candidate without schedule: {candidate}")
            blob = torch.load(candidate, map_location="cpu", weights_only=False)
            info = blob["metadata"]
            if info["source"] != str(latest):
                raise ValueError(f"candidate source mismatch: {candidate}")
        print(f"update={update} trained={candidate} "
              f"valid_games={info['valid_games']} "
              f"decisions={info['decisions']} "
              f"approx_kl={info['approx_kl']:.4f}", flush=True)
        champion_before = champion
        accepted = False
        summary = None
        if info["approx_kl"] > settings["max_kl"]:
            status = "kl_rollback"
            new_latest = champion
        elif update % settings["eval_every"] == 0:
            if time.monotonic() >= deadline:
                return {"status": "paused", "update": update,
                        "phase": "evaluate"}
            summary = evaluate_update(
                out_dir, update, candidate, champion,
                settings["eval_pairs"], deadline, workers=workers,
                past_checkpoints=settings.get("eval_past_checkpoints", ()))
            if summary is None:
                return {"status": "paused", "update": update,
                        "phase": "evaluate"}
            gain = evaluation_gain(summary, settings.get("train_pairs"))
            target_text = (f" target={gain['target']:+.3f}"
                           if gain["target"] is not None else "")
            opponent_text = " ".join(
                f"{name}={gain['by_opponent'][name]:+.3f}"
                for name in (settings.get("train_pairs") or {}))
            history_names = [name for name in gain["by_opponent"]
                             if name.startswith("Past:")]
            history_text = " ".join(
                f"{name}={gain['by_opponent'][name]:+.3f}"
                for name in history_names)
            ppo_text = (f" ppo_league={np.mean([gain['by_opponent'][name] for name in ['PPO', *history_names]]):+.3f}"
                        if settings.get("ppo_league_acceptance") else "")
            print(f"update={update} eval_gain core={gain['core']:+.3f}"
                  f"{target_text}{ppo_text} {opponent_text} {history_text} "
                  f"ci95={gain['ci95']}", flush=True)
            accepted = accept_candidate(
                summary, settings.get("train_pairs"),
                league_acceptance=settings.get("league_acceptance", False),
                ppo_league_acceptance=settings.get(
                    "ppo_league_acceptance", False))
            status = "accepted" if accepted else "rejected"
            if accepted:
                champion = candidate
            # In a continuation run, selection and training are independent:
            # preserve the champion while exploring the latest policy further.
            if settings.get("continue_on_reject"):
                new_latest = candidate
            else:
                new_latest = (champion if summary["core_delta"] < -0.10
                              or not summary["valid"]
                              or (settings.get("train_pairs") and not accepted)
                              else candidate)
            print(f"update={update} {status} "
                  f"core_delta={summary['core_delta']:+.3f} "
                  f"worst={summary['worst_core_delta']:+.3f} "
                  f"ci95={summary['core_paired_ci95']}", flush=True)
        else:
            status = "trained_pending_milestone"
            new_latest = candidate
        decision = {"update": update, "source": str(latest),
                    "candidate": str(candidate),
                    "champion_before": str(champion_before),
                    "champion_after": str(champion),
                    "latest_after": str(new_latest),
                    "status": status, "accepted": accepted,
                    "train": info, "evaluation": summary}
        _atomic_json(decision_path, decision)
        record_champion_history(out_dir, start)
        if accepted:
            print(f"update={update} champion_recorded={champion} "
                  f"history={out_dir / 'champion_history.json'}", flush=True)
        latest = new_latest
        _atomic_json(out_dir / "progress.json", {
            "status": "running", "completed_updates": update,
            "total_updates": settings["updates"],
            "latest_checkpoint": str(latest),
            "champion_checkpoint": str(champion)})
    if settings["final_pairs"]:
        final = evaluate_final(out_dir, start, champion, latest,
                               settings["final_pairs"], deadline,
                               workers=workers)
        if final is None:
            return {"status": "paused", "phase": "final_holdout",
                    "champion_checkpoint": str(champion)}
    result = {"status": "completed", "completed_updates": settings["updates"],
              "latest_checkpoint": str(latest),
              "champion_checkpoint": str(champion),
              "final_summary": str(out_dir / "final_holdout/summary.json")
              if settings["final_pairs"] else None}
    _atomic_json(out_dir / "progress.json", result)
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="results/long_train_ppo")
    parser.add_argument("--start-checkpoint", default="v3-champion")
    parser.add_argument("--updates", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--eval-pairs", type=int, default=6)
    parser.add_argument("--final-pairs", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-kl", type=float, default=0.03)
    parser.add_argument("--score-shaping", type=float, default=0.0,
                        help="bounded public VP-lead potential; 0 keeps sparse rewards")
    parser.add_argument("--max-hours", type=float, default=168)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--train-pairs", nargs="+", metavar="NAME=PAIRS",
                        help="override training opponents; evaluation still uses the full league")
    parser.add_argument("--continue-on-reject", action="store_true",
                        help="keep training the latest policy after a failed evaluation")
    parser.add_argument("--past-pairs", type=int, default=0,
                        help="extra paired games against frozen older PPO checkpoints")
    parser.add_argument("--recent-pairs", type=int, default=0,
                        help="extra paired games against the latest frozen PPO")
    parser.add_argument("--past-checkpoints", nargs="+", metavar="PATH",
                        help="initial pool of older PPO checkpoints")
    parser.add_argument("--eval-past-checkpoints", nargs="+", metavar="PATH",
                        help="frozen historical PPOs in every evaluation")
    parser.add_argument("--league-acceptance", action="store_true",
                        help="accept aggregate core gain with bounded per-opponent losses")
    parser.add_argument("--ppo-league-acceptance", action="store_true",
                        help="accept PPO-league gain with bounded search losses")
    args = parser.parse_args()
    settings = vars(args)
    out_dir = settings.pop("out_dir")
    max_hours = settings.pop("max_hours")
    workers = settings.pop("workers")
    pair_args = settings.pop("train_pairs")
    if settings["past_pairs"]:
        settings["past_checkpoints"] = [
            str(Path(path).resolve())
            for path in (settings["past_checkpoints"] or ())]
    else:
        settings.pop("past_pairs")
        settings.pop("past_checkpoints")
    if not settings["recent_pairs"]:
        settings.pop("recent_pairs")
    if settings["eval_past_checkpoints"]:
        settings["eval_past_checkpoints"] = [
            str(Path(path).resolve())
            for path in settings["eval_past_checkpoints"]]
    else:
        settings.pop("eval_past_checkpoints")
    if not settings["league_acceptance"]:
        settings.pop("league_acceptance")
    if not settings["ppo_league_acceptance"]:
        settings.pop("ppo_league_acceptance")
    if not settings["continue_on_reject"]:
        settings.pop("continue_on_reject")
    if settings["score_shaping"] == 0:
        settings.pop("score_shaping")
    if pair_args is not None:
        pairs = {}
        for item in pair_args:
            name, separator, count = item.partition("=")
            if not separator or name in pairs:
                parser.error(f"invalid or repeated --train-pairs entry: {item}")
            try:
                pairs[name] = int(count)
            except ValueError:
                parser.error(f"invalid --train-pairs count: {item}")
        settings["train_pairs"] = pairs
        try:
            _check_settings(settings)
        except ValueError as exc:
            parser.error(str(exc))
    settings["start_checkpoint"] = str(resolve_start(
        settings["start_checkpoint"]))
    return settings, out_dir, max_hours, workers


if __name__ == "__main__":
    config, output, hours, workers = parse_args()
    print(run(config, output, max_hours=hours, workers=workers), flush=True)
