"""Alpha-beta comparator with extra time only at role decisions (offline)."""

import numpy as np

from agents.search_agent import SearchAgent


class RoleBudgetSearchAgent(SearchAgent):
    """Match the role-search clock while keeping Search1500 routine decisions."""

    name = "RoleBudgetSearch"

    def __init__(self, *, role_time_limit_s=2.5, time_limit_s=0.9,
                 node_budget=1500, seed=0):
        if role_time_limit_s <= 0:
            raise ValueError("role time limit must be positive")
        super().__init__(time_limit_s=time_limit_s, node_budget=node_budget,
                         seed=seed)
        self.role_time_limit_s = float(role_time_limit_s)

    def act(self, observation, action_mask):
        legal = np.flatnonzero(np.asarray(action_mask) > 0.5)
        if len(legal) < 2 or not np.all(legal < 8):
            return super().act(observation, action_mask)
        routine_limit, routine_nodes = self.time_limit_s, self.node_budget
        try:
            self.time_limit_s = self.role_time_limit_s
            self.node_budget = None
            return super().act(observation, action_mask)
        finally:
            self.time_limit_s, self.node_budget = routine_limit, routine_nodes
