# Puerto Rico Round Search Implementation Plan

> **For agentic workers:** Implement this plan task by task in the current workspace; the user requested direct implementation.

**Goal:** Build an offline two-player teacher that evaluates role choices through the end of the current round without PPO.

**Architecture:** Extend the existing Search1500 agent. Keep its alpha-beta policy for non-role decisions. At role decisions, compare every legal role on the same sampled hidden plantation order, script phase actions with the two-player ActionValue heuristic, explicitly inspect the first opponent role response, and evaluate at the round boundary. Repeat complete candidate batches until a wall-clock budget expires.

**Tech Stack:** Python, NumPy, existing `ForwardModel`, existing `SearchAgent` and `TwoPlayerActionValue`, unittest.

**Spec:** The user's Stage 2 request in this chat; research rationale in the preceding answer.

## Global Constraints

- Offline teacher only; the competition submission still has 0.1 s per action.
- Two-player game only; never read the real face-down plantation order.
- Search must not mutate the live forward model.
- Keep original baseline agents unchanged.
- Matchups must use paired seeds and both seats, with no timeout or illegal actions.

## Review Focus

- A partial candidate batch at the time limit must not bias the role comparison.
- The same sampled hidden order must be shared across all candidate roles in one batch.
- Search must stop at the next round, not after an arbitrary number of primitive actions.
- The opponent response must be chosen from legal roles, while forced phase actions stay legal.
- End states use actual winner and VP margin; ongoing states use the two-player heuristic margin.

---

### Task 1: Round-aware role search

**Files:** Create `agents/round_search_agent.py`; create `tests/test_round_search_unittest.py`.

**Interfaces:** `RoundSearchAgent(SearchAgent)`, with `act`, `_advance_phase`, `_simulate_role`, `_choose_counter_role`, `_round_value`, and `last_role_stats`.

- [x] Write tests for legal role choice, live state purity, round-boundary rollout, legal opponent reply, and non-role fallback.
- [x] Run tests to observe the expected missing-module failure.
- [x] Implement the time-capped role search and scripted rollout.
- [x] Run tests until they pass.

### Task 2: Reproducible teacher comparison

**Files:** Create `tools/eval_round_search.py`; create `docs/ROUND_SEARCH.md`.

**Interfaces:** CLI arguments for opponent, pairs, seed, role/routine budgets; printed per-game scores, faults, time, and summary.

- [x] Add a paired-seat CLI for the bundled opponents.
- [x] Run a paired-seat pilot against Search1500 and PPO, labeling sample limits.
- [x] Record settings and results without claiming strength before an adequate holdout.
