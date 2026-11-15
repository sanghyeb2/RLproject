"""Offline MCTS over Puerto Rico role choices rather than primitive actions.

Each tree edge resolves a whole role phase with a scripted policy. The tree
searches the root role and the next role choice (usually the opponent's), then
rolls forward to the end of the round. A fresh legal plantation determinization
is sampled for each simulation, while public role-action histories share stats.
"""

import math
import time

import numpy as np

from agents.round_search_agent import RoundSearchAgent, _RoleTimeUp


class _RoleNode:
    __slots__ = ("actor", "children", "visits", "value_sum")

    def __init__(self, actor):
        self.actor = actor
        self.children = {}
        self.visits = 0
        self.value_sum = 0.0  # Normalized value from the root player's view.


class MacroMctsAgent(RoundSearchAgent):
    """UCT for role picks, Search1500 for all non-role decisions."""

    name = "MacroMCTS"

    def __init__(self, *, role_time_limit_s=2.5, time_limit_s=0.9,
                 node_budget=1500, max_simulations=2000, role_depth=2,
                 exploration=1.4, seed=0):
        super().__init__(role_time_limit_s=role_time_limit_s,
                         time_limit_s=time_limit_s, node_budget=node_budget,
                         seed=seed)
        if max_simulations < 1 or role_depth < 1 or exploration <= 0:
            raise ValueError("MCTS limits and exploration must be positive")
        self.max_simulations = int(max_simulations)
        self.role_depth = int(role_depth)
        self.exploration = float(exploration)

    def _select_role(self, node, legal, root_player, preferred=None):
        ordered = preferred if preferred is not None else legal
        for role in ordered:
            if role not in node.children or node.children[role].visits == 0:
                return int(role)
        sign = 1.0 if node.actor == root_player else -1.0
        log_parent = math.log(max(2, node.visits + 1))
        return int(max(ordered, key=lambda role:
                   sign * node.children[role].value_sum / node.children[role].visits
                   + self.exploration * math.sqrt(log_parent / node.children[role].visits)))

    def _rollout_to_round_end(self, model, starting_round, deadline):
        steps = 0
        while not model.is_terminal() and model.game.round_number == starting_round:
            if time.perf_counter() >= deadline:
                raise _RoleTimeUp
            if steps >= self.max_round_steps:
                raise RuntimeError("MCTS rollout did not reach the next round")
            model.step(self._script_action(model))
            steps += 1

    def _simulate_once(self, world, root, root_player, deadline):
        model = world
        starting_round = model.game.round_number
        path = [root]
        node = root
        role_decisions = 0
        while (role_decisions < self.role_depth and not model.is_terminal()
               and model.game.round_number == starting_round
               and self._is_role_node(model)):
            if time.perf_counter() >= deadline:
                raise _RoleTimeUp
            legal = model.legal_actions()
            preferred = self._reactive_order(model.game, legal,
                                             model.current_player())
            role = self._select_role(node, legal, root_player, preferred)
            model.step(role)
            self._advance_phase(model, deadline)
            child = node.children.get(role)
            if child is None:
                child = _RoleNode(model.current_player())
                node.children[role] = child
            node = child
            path.append(node)
            role_decisions += 1
        self._rollout_to_round_end(model, starting_round, deadline)
        raw_value = self._round_value(model, root_player)
        value = math.tanh(raw_value / 20.0)
        for visited in path:
            visited.visits += 1
            visited.value_sum += value

    def _choose_role(self, legal):
        started = time.perf_counter()
        deadline = started + self.role_time_limit_s
        root_player = self._model.current_player()
        root = _RoleNode(root_player)
        ordered = self._reactive_order(self._model.game, legal, root_player)
        simulations = 0
        while simulations < self.max_simulations and time.perf_counter() < deadline:
            world = self._model.clone()
            try:
                self._simulate_once(world, root, root_player, deadline)
            except _RoleTimeUp:
                break
            simulations += 1
        chosen = (max(ordered, key=lambda role:
                      (root.children[role].visits if role in root.children else 0,
                       root.children[role].value_sum / root.children[role].visits
                       if role in root.children and root.children[role].visits else -1.0))
                  if simulations else ordered[0])
        self.last_role_stats = {
            "simulations": simulations,
            "root_visits": {role: root.children[role].visits
                            if role in root.children else 0 for role in ordered},
            "elapsed_s": time.perf_counter() - started,
        }
        return int(chosen)
