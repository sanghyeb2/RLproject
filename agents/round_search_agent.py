"""Offline two-player teacher with round-aware role search.

Role choices are compared after scripted play through the current round.
Other decisions use the original SearchAgent alpha-beta policy. This agent is
for teacher experiments; its search budgets do not fit the 0.1 s submission cap.
"""

import time

import numpy as np

from agents.eval2p import evaluate_state
from agents.search_agent import SearchAgent


class _RoleTimeUp(Exception):
    pass


class RoundSearchAgent(SearchAgent):
    """Search role choices over complete rounds, including an opponent reply.

    Every complete comparison batch samples one hidden plantation order and
    evaluates *all* legal roles in that same world. Incomplete batches are
    discarded so the wall-clock cap cannot favor roles considered first.
    """

    name = "RoundSearch"

    def __init__(self, *, role_time_limit_s=2.5, max_worlds=256,
                 max_round_steps=300, time_limit_s=0.9, node_budget=1500,
                 seed=0):
        super().__init__(time_limit_s=time_limit_s, node_budget=node_budget,
                         seed=seed)
        if role_time_limit_s <= 0 or max_worlds < 1 or max_round_steps < 1:
            raise ValueError("role budget, world count, and step cap must be positive")
        self.role_time_limit_s = float(role_time_limit_s)
        self.max_worlds = int(max_worlds)
        self.max_round_steps = int(max_round_steps)
        self.last_role_stats = {}

    @staticmethod
    def _is_role_node(model):
        legal = model.legal_actions()
        return bool(legal) and all(0 <= action < 8 for action in legal)

    def _script_action(self, model):
        legal = model.legal_actions()
        if not legal:
            return 15
        if len(legal) == 1:
            return int(legal[0])
        game = model.game
        player = model.current_player()
        return int(max(legal, key=lambda action:
                       self.h._estimate_action_value(game, player, action, 0.0)))

    def _round_value(self, model, player):
        opponent = 1 - player
        if model.is_terminal():
            scores = model.scores()
            winners = model.winners()
            margin = scores[player][0] - scores[opponent][0]
            if len(winners) > 1:
                return 0.0
            return (100.0 if player in winners else -100.0) + 0.1 * margin
        return evaluate_state(model.game, player, opponent, self.h)

    def _advance_phase(self, model, deadline):
        """Script phase choices until another role can be picked or game ends."""
        steps = 0
        while not model.is_terminal() and not self._is_role_node(model):
            if time.perf_counter() >= deadline:
                raise _RoleTimeUp
            if steps >= self.max_round_steps:
                raise RuntimeError("scripted phase did not reach a role boundary")
            model.step(self._script_action(model))
            steps += 1

    def _choose_counter_role(self, model, opponent, deadline):
        """Let the opponent inspect the immediate result of each available role."""
        legal = model.legal_actions()
        if not legal or not all(0 <= action < 8 for action in legal):
            raise ValueError("counter-role search requires a role decision")
        best = int(legal[0])
        best_value = float("-inf")
        for role in legal:
            if time.perf_counter() >= deadline:
                raise _RoleTimeUp
            branch = model.clone()
            branch.step(int(role))
            self._advance_phase(branch, deadline)
            value = self._round_value(branch, opponent)
            if value > best_value:
                best_value, best = value, int(role)
        return best

    def _simulate_role(self, world, role, player, deadline):
        """Return a simulated state at the next round and reply-search count."""
        sim = world.clone()
        starting_round = sim.game.round_number
        sim.step(int(role))
        replies = 0
        steps = 0
        while not sim.is_terminal() and sim.game.round_number == starting_round:
            if time.perf_counter() >= deadline:
                raise _RoleTimeUp
            if steps >= self.max_round_steps:
                raise RuntimeError("scripted rollout did not reach the next round")
            if (replies == 0 and self._is_role_node(sim)
                    and sim.current_player() != player):
                action = self._choose_counter_role(sim, 1 - player, deadline)
                replies += 1
            else:
                action = self._script_action(sim)
            sim.step(action)
            steps += 1
        return sim, replies

    def _choose_role(self, legal):
        started = time.perf_counter()
        deadline = started + self.role_time_limit_s
        player = self._model.current_player()
        ordered = self._reactive_order(self._model.game, legal, player)
        fallback = int(ordered[0])
        sums = {action: 0.0 for action in ordered}
        completed = 0
        opponent_replies = 0
        while completed < self.max_worlds and time.perf_counter() < deadline:
            world = self._model.clone()  # New hidden order for this whole batch.
            batch = {}
            batch_replies = 0
            try:
                for action in ordered:
                    if time.perf_counter() >= deadline:
                        raise _RoleTimeUp
                    result, replies = self._simulate_role(world, action, player, deadline)
                    batch[action] = self._round_value(result, player)
                    batch_replies += replies
            except _RoleTimeUp:
                break  # Never include an incomplete batch.
            for action, value in batch.items():
                sums[action] += value
            completed += 1
            opponent_replies += batch_replies
        chosen = (max(ordered, key=lambda action: sums[action])
                  if completed else fallback)
        self.last_role_stats = {
            "worlds": completed,
            "opponent_replies": opponent_replies,
            "mean_values": {action: sums[action] / completed for action in ordered}
                           if completed else {},
            "elapsed_s": time.perf_counter() - started,
        }
        return int(chosen)

    def act(self, observation, action_mask):
        self.last_role_stats = {}
        legal = np.flatnonzero(np.asarray(action_mask) > 0.5).tolist()
        if (self._model is not None and len(self._model.game.players) == 2
                and len(legal) > 1 and all(action < 8 for action in legal)):
            return self._choose_role(legal)
        return super().act(observation, action_mask)
