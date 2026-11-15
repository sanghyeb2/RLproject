"""Public-score potential for offline PPO training in the two-player track."""

import numpy as np

from puerto_rico.constants import BUILDING_DATA, BuildingType
from puerto_rico.observation import GLOBAL_DIM, PER_PLAYER_DIM


_BUILDING_VP = np.asarray(
    [BUILDING_DATA[BuildingType(i)][1] for i in range(23)],
    dtype=np.float32,
)


def public_score(observation, player_index):
    """Current rulebook VP from an egocentric public observation."""
    obs = np.asarray(observation, dtype=np.float32)
    if obs.shape != (GLOBAL_DIM + 2 * PER_PLAYER_DIM,):
        raise ValueError("score shaping requires a 225-dimensional 2p observation")
    if player_index not in (0, 1):
        raise ValueError("player_index must be 0 or 1")
    base = GLOBAL_DIM + player_index * PER_PLAYER_DIM
    workers = obs[base:base + 23]
    has = obs[base + 30:base + 53]
    score = float(obs[base + 72] + np.dot(has, _BUILDING_VP))

    if workers[BuildingType.GUILDHALL] > 0:
        score += float(has[0:2].sum() + 2 * has[2:6].sum())
    if workers[BuildingType.RESIDENCE] > 0:
        filled_island = 12 - int(obs[base + 53])
        score += max(4, filled_island - 5)
    if workers[BuildingType.FORTRESS] > 0:
        colonists = (obs[base + 71] +
                     obs[base + 60:base + 66].sum() + workers.sum())
        score += int(colonists) // 3
    if workers[BuildingType.CUSTOMS_HOUSE] > 0:
        score += int(obs[base + 72]) // 4
    if workers[BuildingType.CITY_HALL] > 0:
        score += float(has[6:23].sum())
    return score


def score_potential(observation, scale):
    """Bounded public VP lead. Terminal potential is handled by shaped_rewards."""
    if scale < 0 or not np.isfinite(scale):
        raise ValueError("score-shaping scale must be finite and nonnegative")
    lead = public_score(observation, 0) - public_score(observation, 1)
    return float(scale * np.tanh(lead / 20.0))


def shaped_rewards(observations, terminal_reward, scale):
    """Potential differences between the student's decisions, ending at zero."""
    if scale < 0 or not np.isfinite(scale):
        raise ValueError("score-shaping scale must be finite and nonnegative")
    if len(observations) == 0:
        raise ValueError("a trajectory needs at least one observation")
    rewards = np.zeros(len(observations), dtype=np.float32)
    rewards[-1] = terminal_reward
    if scale:
        potentials = np.asarray(
            [score_potential(obs, scale) for obs in observations],
            dtype=np.float32,
        )
        rewards += np.diff(np.append(potentials, np.float32(0.0)))
    return rewards
