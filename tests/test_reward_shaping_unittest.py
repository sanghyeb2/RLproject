"""Checks for score-based potential shaping used only during PPO training."""

import unittest
import json
import tempfile
from pathlib import Path

import numpy as np

from puerto_rico import egocentric_view, flatten_observation, make_env
from puerto_rico.constants import BuildingType, TileType
from training.reward_shaping import public_score, score_potential, shaped_rewards
from training.mixed_opponent_ppo import load_on_policy_games


class RewardShapingTests(unittest.TestCase):
    def test_public_scores_match_engine_including_large_buildings(self):
        env = make_env(seed=17, num_players=2)
        game = env.game
        left, right = game.players
        left.vp_chips = 9
        right.vp_chips = 4
        for kind in (BuildingType.GUILDHALL, BuildingType.RESIDENCE,
                     BuildingType.FORTRESS, BuildingType.CUSTOMS_HOUSE,
                     BuildingType.CITY_HALL, BuildingType.SMALL_INDIGO_PLANT,
                     BuildingType.SMALL_MARKET):
            left.build_building(kind)
        for building in left.city_board:
            if building.building_type in (BuildingType.GUILDHALL,
                                          BuildingType.RESIDENCE,
                                          BuildingType.FORTRESS,
                                          BuildingType.CUSTOMS_HOUSE,
                                          BuildingType.CITY_HALL):
                building.colonists = 1
        left.unplaced_colonists = 4
        for _ in range(10):
            left.place_plantation(TileType.CORN_PLANTATION)
        left.island_board[0].is_occupied = True
        right.build_building(BuildingType.SUGAR_MILL)
        right.place_plantation(TileType.SUGAR_PLANTATION)
        flat = flatten_observation(env.observe("player_0")["observation"])
        for seat in (0, 1):
            view = egocentric_view(flat, self_idx=seat)
            self.assertEqual(public_score(view, 0), game.get_scores()[seat][0])
            self.assertEqual(public_score(view, 1), game.get_scores()[1 - seat][0])

    def test_shaping_telescopes_to_terminal_win_or_loss(self):
        observations = np.zeros((3, 225), dtype=np.float32)
        observations[1, 79 + 72] = 5
        observations[2, 79 + 72] = 10
        for outcome in (1.0, -1.0):
            rewards = shaped_rewards(observations, outcome, 0.25)
            potentials = [score_potential(obs, 0.25)
                          for obs in observations]
            np.testing.assert_allclose(
                rewards, [potentials[1] - potentials[0],
                          potentials[2] - potentials[1],
                          outcome - potentials[2]], atol=1e-7)
            self.assertAlmostEqual(float(rewards.sum()), outcome)
            np.testing.assert_array_equal(
                shaped_rewards(observations, outcome, 0.0),
                [0.0, 0.0, outcome])

    def test_training_loader_uses_intermediate_reward_without_changing_game(self):
        with tempfile.TemporaryDirectory() as tmp:
            stem = Path(tmp) / "game_00000"
            observations = np.zeros((2, 225), dtype=np.float32)
            observations[1, 79 + 72] = 5
            np.savez(stem.with_suffix(".npz"), observation=observations,
                     action=np.zeros(2, dtype=np.int64),
                     logp=np.zeros(2, dtype=np.float32),
                     value=np.zeros(2, dtype=np.float32),
                     mask=np.ones((2, 200), dtype=np.float32))
            stem.with_suffix(".json").write_text(
                json.dumps({"valid": True, "reward": 1.0}),
                encoding="utf-8")
            sparse, _ = load_on_policy_games(tmp)
            shaped, _ = load_on_policy_games(tmp, score_shaping=0.25)
            first_reward = score_potential(observations[1], 0.25)
            self.assertAlmostEqual(float(sparse["advantage"][0]), 0.95)
            self.assertAlmostEqual(float(shaped["advantage"][0]),
                                   first_reward + 0.95 * (1 - first_reward),
                                   places=6)
            self.assertAlmostEqual(float(shaped["return"][-1]),
                                   1 - first_reward, places=6)


if __name__ == "__main__":
    unittest.main()
