"""Distil mixed teacher decisions, then fine-tune with on-policy PPO."""

import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from agents.ppo_agent import PpoNetwork
from training.train_ppo import (EnvRunner, collect_rollout, compute_gae_per_seat,
                                make_env, ppo_update)


def source_weight(source, weights):
    if source.startswith("Round@"):
        return weights["Round"]
    if source.startswith("MacroMCTS@"):
        return weights["MacroMCTS"]
    if source == "Search1500":
        return weights["Search1500"]
    return weights.get(source, 0.0)


def load_dataset(game_dir, weights, max_samples=100000):
    """Read only complete, fault-free game pairs; keep all seats for critic."""
    parts = {key: [] for key in ("observation", "mask", "target", "outcome",
                                "actor_weight")}
    valid_games = 0
    directories = game_dir if isinstance(game_dir, (list, tuple)) else [game_dir]
    paths = [path for directory in directories
             for path in Path(directory).glob("game_*.json")]
    for meta_path in sorted(paths):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not meta["valid"]:
            continue
        data_path = meta_path.with_suffix(".npz")
        if not data_path.exists():
            raise FileNotFoundError(data_path)
        with np.load(data_path, allow_pickle=False) as data:
            for key in ("observation", "mask", "target", "outcome"):
                parts[key].append(data[key])
            parts["actor_weight"].append(np.asarray(
                [source_weight(str(source), weights) for source in data["source"]],
                dtype=np.float32))
        valid_games += 1
    if not valid_games:
        raise ValueError("no valid teacher games to train from")
    merged = {key: np.concatenate(chunks) for key, chunks in parts.items()}
    n = len(merged["outcome"])
    if n > max_samples:
        rng = np.random.default_rng(0)
        take = np.sort(rng.choice(n, max_samples, replace=False))
        merged = {key: value[take] for key, value in merged.items()}
    if not np.any(merged["actor_weight"] > 0):
        raise ValueError("all actor weights are zero")
    return merged, valid_games


def distillation_loss(net, observation, mask, target, outcome, actor_weight,
                      value_coef=0.5):
    mask = mask.float()
    target = target.float() * mask
    target = target / target.sum(dim=1, keepdim=True).clamp_min(1e-8)
    logits = net.actor_logits(observation)
    masked = logits.masked_fill(mask <= 0.5, -1e8)
    cross_entropy = -(target * F.log_softmax(masked, dim=-1)).sum(dim=-1)
    actor = (cross_entropy * actor_weight).sum() / actor_weight.sum().clamp_min(1)
    critic = F.mse_loss(net.get_value(observation).squeeze(-1), outcome)
    return actor + value_coef * critic, actor.detach(), critic.detach()


def load_network(checkpoint):
    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = blob["model_state"] if "model_state" in blob else blob
    width = int(state["embed.0.weight"].shape[1])
    if width != 225:
        raise ValueError(f"expected a two-player checkpoint, got obs width {width}")
    net = PpoNetwork(obs_dim=width, action_dim=200)
    net.load_state_dict(state)
    return net


def save_network(net, path, *, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"model_state": net.state_dict(),
                "args": {"egocentric": True, "num_players": 2},
                "metadata": metadata}, temp)
    os.replace(temp, path)


def train_student(input_checkpoint, game_dir, output_checkpoint, *,
                  weights, epochs=2, batch_size=256, learning_rate=1e-4,
                  max_samples=100000, ppo_steps=2048, ppo_envs=2,
                  ppo_rollout=256, seed=0):
    """One atomic cycle. Re-running an existing output checkpoint is a no-op."""
    output_checkpoint = Path(output_checkpoint)
    if output_checkpoint.is_file():
        return torch.load(output_checkpoint, map_location="cpu",
                          weights_only=False)["metadata"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    data, valid_games = load_dataset(game_dir, weights, max_samples)
    net = load_network(input_checkpoint)
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
    n = len(data["outcome"])
    actor_loss = critic_loss = 0.0
    net.train()
    for _ in range(epochs):
        for ids in np.array_split(np.random.permutation(n),
                                  max(1, math.ceil(n / batch_size))):
            tensors = [torch.as_tensor(data[key][ids]) for key in
                       ("observation", "mask", "target", "outcome", "actor_weight")]
            loss, actor, critic = distillation_loss(net, *tensors)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            optimizer.step()
            actor_loss, critic_loss = float(actor), float(critic)
    ppo_updates = 0
    if ppo_steps:
        runners = [EnvRunner(make_env(num_players=2), n_players=2)
                   for _ in range(ppo_envs)]
        optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
        steps_per_update = ppo_envs * ppo_rollout
        ppo_updates = math.ceil(ppo_steps / steps_per_update)
        for update in range(ppo_updates):
            net.eval()
            buffers = [collect_rollout(runner, net, ppo_rollout, "cpu")
                       for runner in runners]
            adv_parts = []
            ret_parts = []
            for buf in buffers:
                adv, ret = compute_gae_per_seat(
                    buf[4], buf[3], buf[5], buf[7], buf[8],
                    2, 1.0, 0.95)
                adv_parts.append(adv)
                ret_parts.append(ret)
            merged = [np.concatenate([buf[i] for buf in buffers])
                      for i in (0, 1, 2, 6)]
            net.train()
            ppo_update(net, optimizer, merged[0], merged[1], merged[2],
                       np.concatenate(adv_parts), np.concatenate(ret_parts),
                       merged[3], 0.2, 0.01, 0.5, 4, batch_size,
                       "cpu", 0.5)
            print(f"ppo_update={update+1}/{ppo_updates}", flush=True)
    net.eval()
    metadata = {"valid_games": valid_games, "samples": n,
                "actor_samples": int(np.count_nonzero(data["actor_weight"])),
                "distill_actor_loss": actor_loss,
                "distill_critic_loss": critic_loss,
                "ppo_updates": ppo_updates,
                "ppo_steps": ppo_updates * ppo_envs * ppo_rollout,
                "input_checkpoint": str(input_checkpoint)}
    save_network(net, output_checkpoint, metadata=metadata)
    return metadata
