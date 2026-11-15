"""Tests for the matched-budget search and macro-role MCTS teachers."""

import time
import unittest
from unittest.mock import patch

import numpy as np

from agents.macro_mcts_agent import MacroMctsAgent, _RoleNode
from agents.role_budget_search_agent import RoleBudgetSearchAgent
from agents.search_agent import SearchAgent
from puerto_rico import ForwardModel, make_env


class TeacherSearchTests(unittest.TestCase):
    def test_role_budget_search_restores_routine_limits(self):
        agent = RoleBudgetSearchAgent(role_time_limit_s=2.0,
                                      time_limit_s=0.2, node_budget=100)
        seen = []

        def record(self, observation, mask):
            seen.append((self.time_limit_s, self.node_budget))
            return int(np.flatnonzero(mask)[0])

        with patch.object(SearchAgent, "act", record):
            role_mask = np.zeros(200, dtype=np.int8)
            role_mask[[0, 1]] = 1
            agent.act(None, role_mask)
            routine_mask = np.zeros(200, dtype=np.int8)
            routine_mask[[8, 15]] = 1
            agent.act(None, routine_mask)
        self.assertEqual(seen, [(2.0, None), (0.2, 100)])
        self.assertEqual((agent.time_limit_s, agent.node_budget), (0.2, 100))

    def test_opponent_role_node_prefers_lower_root_value(self):
        agent = MacroMctsAgent(role_time_limit_s=0.1)
        opponent = _RoleNode(actor=1)
        opponent.visits = 20
        opponent.children = {0: _RoleNode(actor=0), 1: _RoleNode(actor=0)}
        opponent.children[0].visits = opponent.children[1].visits = 10
        opponent.children[0].value_sum = 8.0
        opponent.children[1].value_sum = -8.0
        self.assertEqual(agent._select_role(opponent, [0, 1], root_player=0), 1)
        opponent.actor = 0
        self.assertEqual(agent._select_role(opponent, [0, 1], root_player=0), 0)

    def test_macro_rollout_reaches_next_round(self):
        model = ForwardModel(make_env(seed=13, num_players=2))
        start_round = model.game.round_number
        world = model.clone()
        world.step(6)
        agent = MacroMctsAgent(role_time_limit_s=0.1)
        agent._rollout_to_round_end(world, start_round, time.perf_counter() + 10.0)
        self.assertTrue(world.is_terminal() or world.game.round_number > start_round)
        self.assertEqual(model.game.round_number, start_round)

    def test_macro_search_returns_legal_role_without_mutating_live_state(self):
        model = ForwardModel(make_env(seed=17, num_players=2))
        agent = MacroMctsAgent(role_time_limit_s=0.15, max_simulations=200)
        agent.on_game_start(model)
        observation = model.observation()
        mask = model.action_mask()
        before = observation.copy()
        action = agent.act(observation, mask)
        self.assertEqual(mask[action], 1)
        self.assertLess(action, 8)
        self.assertTrue(np.array_equal(model.observation(), before))
        self.assertGreater(agent.last_role_stats["simulations"], 0)


if __name__ == "__main__":
    unittest.main()
