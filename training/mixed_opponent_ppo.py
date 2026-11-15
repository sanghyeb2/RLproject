"""On-policy two-player PPO experience against a fixed opponent population."""

import json
import os
from pathlib import Path

import numpy as np
import torch

from agents.base import Agent
from puerto_rico.observation import egocentric_view
from tournament.match import play_game
from training.teacher_decisions import _atomic_json
from training.train_ppo import compute_gae, ppo_update
from training.teacher_student import load_network, save_network
from training.reward_shaping import shaped_rewards


class SamplingStudent(Agent):
    """Sample from the current policy and retain only this seat's decisions."""

    name = "SamplingStudent"

    def __init__(self, net):
        self.net = net
        self.decisions = []

    def on_game_start(self, forward_model=None):
        self.decisions = []

    def act(self, observation, action_mask):
        obs = egocentric_view(np.asarray(observation, dtype=np.float32))
        mask = np.asarray(action_mask, dtype=np.float32)
        with torch.no_grad():
            action, logp, _, value = self.net.get_action_and_value(
                torch.as_tensor(obs).unsqueeze(0),
                torch.as_tensor(mask).unsqueeze(0))
        row = (obs.copy(), int(action.item()), float(logp.item()),
               float(value.item()), mask.copy())
        self.decisions.append(row)
        return row[1]


def collect_student_game(net, opponent, *, seed, seat, opponent_name,
                         out_stem, student_limit=0.1, opponent_limit=1.5):
    """Save one complete game atomically; invalid games never enter PPO."""
    stem = Path(out_stem)
    meta_path = stem.with_suffix(".json")
    data_path = stem.with_suffix(".npz")
    if meta_path.exists():
        if not data_path.exists():
            raise FileNotFoundError(data_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (meta["seed"], meta["seat"], meta["opponent"]) != (
                seed, seat, opponent_name):
            raise ValueError(f"saved game disagrees with schedule: {meta_path}")
        return meta
    student = SamplingStudent(net)
    players = [student, opponent] if seat == 0 else [opponent, student]
    limits = ([student_limit, opponent_limit] if seat == 0 else
              [opponent_limit, student_limit])
    result = play_game(players, seed=seed, time_limit_s=limits)
    valid = bool(student.decisions) and not result["truncated"] and not any(
        result[key][p] for key in ("timeouts", "illegal", "tampered")
        for p in (0, 1))
    rows = student.decisions
    arrays = {
        "observation": np.stack([r[0] for r in rows]).astype(np.float32),
        "action": np.asarray([r[1] for r in rows], dtype=np.int64),
        "logp": np.asarray([r[2] for r in rows], dtype=np.float32),
        "value": np.asarray([r[3] for r in rows], dtype=np.float32),
        "mask": np.stack([r[4] for r in rows]).astype(np.float32),
    }
    stem.parent.mkdir(parents=True, exist_ok=True)
    temp = data_path.with_suffix(".npz.tmp")
    with temp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temp, data_path)
    meta = {"seed": seed, "seat": seat, "opponent": opponent_name,
            "valid": valid, "decisions": len(rows),
            "scores": result["scores"], "winners": result["winners"],
            "reward": 1.0 if seat in result["winners"] else -1.0,
            "timeouts": result["timeouts"], "illegal": result["illegal"],
            "tampered": result["tampered"],
            "truncated": result["truncated"]}
    _atomic_json(meta_path, meta)
    return meta


def load_on_policy_games(game_dir, *, score_shaping=0.0):
    """Compute GAE along each student's own complete trajectory."""
    parts = {key: [] for key in ("observation", "action", "logp", "mask",
                                    "advantage", "return")}
    valid_games = 0
    for meta_path in sorted(Path(game_dir).glob("game_*.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not meta["valid"]:
            continue
        with np.load(meta_path.with_suffix(".npz"), allow_pickle=False) as data:
            values = data["value"]
            rewards = shaped_rewards(data["observation"], meta["reward"],
                                     score_shaping)
            done = np.zeros(len(values), dtype=np.float32)
            done[-1] = 1.0
            advantage, returns = compute_gae(rewards, values, done,
                                             0.0, 1.0, 0.95)
            for key in ("observation", "action", "logp", "mask"):
                parts[key].append(data[key].copy())
            parts["advantage"].append(advantage)
            parts["return"].append(returns)
        valid_games += 1
    if not valid_games:
        raise ValueError("no valid on-policy games")
    return {key: np.concatenate(value) for key, value in parts.items()}, valid_games


def train_on_policy(input_checkpoint, game_dir, output_checkpoint, *,
                    seed, learning_rate=3e-5, epochs=4, batch_size=256,
                    score_shaping=0.0):
    """Update once from the latest policy's games; never replay old cycles."""
    output_checkpoint = Path(output_checkpoint)
    if output_checkpoint.exists():
        blob = torch.load(output_checkpoint, map_location="cpu", weights_only=False)
        return blob["metadata"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    data, games = load_on_policy_games(game_dir,
                                      score_shaping=score_shaping)
    net = load_network(input_checkpoint)
    net.train()
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
    losses = ppo_update(net, optimizer, data["observation"], data["action"],
                        data["logp"], data["advantage"], data["return"],
                        data["mask"], 0.2, 0.01, 0.5, epochs, batch_size,
                        "cpu", 0.5)
    net.eval()
    metadata = {"source": str(input_checkpoint), "valid_games": games,
                "score_shaping": score_shaping,
                "decisions": len(data["action"]),
                "policy_loss": losses[0], "value_loss": losses[1],
                "entropy": losses[2], "approx_kl": losses[3],
                "clip_fraction": losses[4]}
    save_network(net, output_checkpoint, metadata=metadata)
    return metadata
