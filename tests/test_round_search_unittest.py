"""Behavior checks for the offline, round-aware two-player teacher."""

import time
import unittest

import numpy as np

from puerto_rico import ForwardModel, make_env
from puerto_rico.observation import flatten_observation

from agents.round_search_agent import RoundSearchAgent, _RoleTimeUp


def current_decision(env):
    raw = env.observe(env.agent_selection)
    return flatten_observation(raw["observation"]), np.asarray(raw["action_mask"])


class RoundSearchTests(unittest.TestCase):
    def test_role_rollout_reaches_next_round_and_checks_opponent(self):
        model = ForwardModel(make_env(seed=11, num_players=2))
        agent = RoundSearchAgent(role_time_limit_s=1.0)
        start_round = model.game.round_number
        player = model.current_player()
        world = model.clone()
        result, responses = agent._simulate_role(
            world, 6, player, time.perf_counter() + 10.0
        )
        self.assertTrue(result.is_terminal() or result.game.round_number > start_round)
        self.assertGreaterEqual(responses, 1)
        self.assertEqual(model.game.round_number, start_round)

    def test_role_search_returns_legal_action_without_mutating_live_game(self):
        env = make_env(seed=7, num_players=2)
        model = ForwardModel(env)
        agent = RoundSearchAgent(role_time_limit_s=0.25)
        agent.on_game_start(model)
        observation, mask = current_decision(env)
        before = observation.copy(), mask.copy(), model.game.round_number
        action = agent.act(observation, mask)
        self.assertEqual(mask[action], 1)
        self.assertLess(action, 8)
        self.assertTrue(np.array_equal(model.observation(), before[0]))
        self.assertTrue(np.array_equal(model.action_mask(), before[1]))
        self.assertEqual(model.game.round_number, before[2])
        self.assertGreater(agent.last_role_stats["worlds"], 0)

    def test_interrupted_candidate_batch_is_not_counted(self):
        class InterruptedAgent(RoundSearchAgent):
            calls = 0

            def _simulate_role(self, world, role, player, deadline):
                self.calls += 1
                if self.calls == 2:
                    raise _RoleTimeUp
                return world.clone(), 0

        model = ForwardModel(make_env(seed=4, num_players=2))
        agent = InterruptedAgent(role_time_limit_s=1.0)
        agent.on_game_start(model)
        action = agent.act(model.observation(), model.action_mask())
        self.assertIn(action, model.legal_actions())
        self.assertEqual(agent.last_role_stats["worlds"], 0)
        self.assertEqual(agent.last_role_stats["mean_values"], {})

    def test_non_role_decision_uses_original_search_policy(self):
        model = ForwardModel(make_env(seed=9, num_players=2))
        model.step(0)  # Settler phase: plantation choice follows role selection.
        agent = RoundSearchAgent(role_time_limit_s=0.25,
                                 time_limit_s=0.15, node_budget=100)
        agent.on_game_start(model)
        action = agent.act(model.observation(), model.action_mask())
        self.assertIn(action, model.legal_actions())
        self.assertEqual(agent.last_role_stats, {})
        self.assertGreater(agent.last_nodes, 0)

    def test_invalid_role_budget_is_rejected(self):
        with self.assertRaises(ValueError):
            RoundSearchAgent(role_time_limit_s=0)


if __name__ == "__main__":
    unittest.main()
