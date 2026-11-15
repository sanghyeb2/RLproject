"""Capture actual decisions from existing agents without changing game rules."""

import json
import os
from pathlib import Path

import numpy as np
import torch

from agents.base import Agent
from agents.ppo_agent import PpoAgent
from puerto_rico.observation import ACTION_DIM, egocentric_view
from tournament.match import play_game


def policy_target(agent, legal, action, observation=None):
    """Return a legal probability target and its provenance."""
    target = np.zeros(ACTION_DIM, dtype=np.float32)
    stats = getattr(agent, "last_role_stats", {}) or {}
    visits = stats.get("root_visits")
    if visits and sum(max(0, visits.get(a, 0)) for a in legal) > 0:
        for a in legal:
            target[a] = max(0, visits.get(a, 0))
        target /= target.sum()
        return target, "mcts_visits"
    values = stats.get("mean_values")
    if values and all(a in values for a in legal):
        numbers = np.asarray([values[a] for a in legal], dtype=np.float64)
        scale = max(float(np.std(numbers)), 1.0)
        logits = np.clip((numbers - np.max(numbers)) / scale, -30, 0)
        probs = np.exp(logits)
        target[legal] = (probs / probs.sum()).astype(np.float32)
        return target, "round_values"
    if isinstance(agent, PpoAgent) and observation is not None:
        net, ego = agent._nets[len(observation)]
        network_obs = egocentric_view(observation) if ego else observation
        with torch.no_grad():
            tensor = torch.as_tensor(network_obs, dtype=torch.float32,
                                     device=agent.device).unsqueeze(0)
            logits = net.actor_logits(tensor).squeeze(0).cpu().numpy()
        scores = logits[legal].astype(np.float64)
        probs = np.exp(scores - np.max(scores))
        target[legal] = (probs / probs.sum()).astype(np.float32)
        return target, "ppo_probs"
    if action not in legal:
        raise ValueError("teacher returned an illegal action")
    target[action] = 1.0
    return target, "chosen_action"


class RecordingAgent(Agent):
    """Wrap an agent; record the information available at its own decisions."""

    def __init__(self, agent, source):
        self.agent = agent
        self.source = source
        self.name = source
        self.decisions = []

    def on_game_start(self, forward_model=None):
        self.decisions = []
        self.agent.on_game_start(forward_model)

    def act(self, observation, action_mask):
        obs = np.asarray(observation, dtype=np.float32)
        mask = np.asarray(action_mask, dtype=np.uint8)
        legal = np.flatnonzero(mask).tolist()
        action = int(self.agent.act(obs, mask))
        if self.source == "Student":
            target = np.zeros(ACTION_DIM, dtype=np.float32)
            target[action] = 1.0
            kind = "student_action"
        else:
            target, kind = policy_target(self.agent, legal, action, obs)
        self.decisions.append({
            "observation": egocentric_view(obs),
            "mask": mask.copy(),
            "action": action,
            "target": target,
            "kind": kind,
            "source": self.source,
        })
        return action


def _atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def collect_game(first, second, *, seed, out_stem, limits):
    """Save a paired-game unit as compressed decisions and terminal metadata."""
    out_stem = Path(out_stem)
    meta_path = out_stem.with_suffix(".json")
    data_path = out_stem.with_suffix(".npz")
    if meta_path.exists():
        if not data_path.exists():
            raise FileNotFoundError(f"metadata without decision file: {data_path}")
        return json.loads(meta_path.read_text(encoding="utf-8"))
    if data_path.exists():
        data_path.unlink()  # Interrupted after data write but before metadata commit.
    wrappers = [RecordingAgent(first[0], first[1]),
                RecordingAgent(second[0], second[1])]
    result = play_game(wrappers, seed=seed, time_limit_s=limits)
    invalid = bool(result["truncated"] or any(
        result[key][seat] for key in ("timeouts", "illegal", "tampered")
        for seat in (0, 1)))
    rows = [(seat, item) for seat, wrapper in enumerate(wrappers)
            for item in wrapper.decisions]
    arrays = {
        "observation": np.stack([x["observation"] for _, x in rows]).astype(np.float32),
        "mask": np.stack([x["mask"] for _, x in rows]).astype(np.uint8),
        "target": np.stack([x["target"] for _, x in rows]).astype(np.float32),
        "action": np.asarray([x["action"] for _, x in rows], dtype=np.int16),
        "seat": np.asarray([seat for seat, _ in rows], dtype=np.uint8),
        "outcome": np.asarray([
            0 if len(result["winners"]) > 1 else
            (1 if seat in result["winners"] else -1) for seat, _ in rows
        ], dtype=np.float32),
        "kind": np.asarray([x["kind"] for _, x in rows], dtype="U16"),
        "source": np.asarray([x["source"] for _, x in rows], dtype="U24"),
    }
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    temp_path = data_path.with_suffix(".npz.tmp")
    with temp_path.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temp_path, data_path)
    meta = {
        "seed": seed, "players": [first[1], second[1]],
        "scores": result["scores"], "winners": result["winners"],
        "steps": result["steps"], "decisions": len(rows),
        "timeouts": result["timeouts"], "illegal": result["illegal"],
        "tampered": result["tampered"], "truncated": result["truncated"],
        "valid": not invalid,
    }
    _atomic_json(meta_path, meta)
    return meta
