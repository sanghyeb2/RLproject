# Teacher Search Competition Implementation Plan

> **For agentic workers:** Execute this plan in the current workspace; the user requested direct implementation and unattended PowerShell runs.

**Goal:** Compare the original Search1500, matched-budget round search, and game-specific macro MCTS on paired two-player seeds without retraining PPO.

**Architecture:** Keep all original baselines intact. Add a role-budget alpha-beta comparator, and an MCTS that searches role picks as macro actions through each phase while scripting primitive choices. Add a crash-resumable sequential tournament runner with development-budget and holdout modes.

**Tech Stack:** Python 3.11, existing Puerto Rico `ForwardModel`, `SearchAgent`, `RoundSearchAgent`, NumPy, unittest, JSON.

**Spec:** User's Stage 3 request and `docs/ROUND_SEARCH.md`.

## Global Constraints

- Offline teacher evaluations may use seconds per move; final entry must later meet 0.1 s.
- Two-player games only; sample plantation order through live `ForwardModel.clone()`.
- Evaluate each matchup on the same seed with each agent in both seats.
- Save each completed game atomically, resume without replaying completed games, and reject changed run settings.
- Distinct development and holdout seed ranges; do not pick finalists on holdout results.

## Review Focus

- MCTS opponent nodes minimize root value, even though turns do not alternate after every primitive action.
- Tree statistics share only public role-action histories across sampled hidden orders.
- MCTS rollouts reach the next round or terminal; terminal ties use actual result.
- A timeout, illegal move, tampering, or truncation is recorded and cannot silently count as proof of strength.
- Interrupted runs resume from the first incomplete game without duplicating completed records.

---

### Task 1: Role-budget alpha-beta comparator

**Files:** Create `agents/role_budget_search_agent.py`; test in `tests/test_teacher_search_unittest.py`.

- [x] Write a failing test proving the role budget is used only for role picks and routine settings are restored.
- [x] Implement `RoleBudgetSearchAgent` without modifying `SearchAgent`.
- [x] Verify tests pass.

### Task 2: Macro-action MCTS teacher

**Files:** Create `agents/macro_mcts_agent.py`; extend `tests/test_teacher_search_unittest.py`.

- [x] Write failing tests for role-node root decisions, legal search, live-state purity, and opponent-node value direction.
- [x] Implement UCT over role decisions, scripted phase transitions, and end-of-round evaluation.
- [x] Verify tests pass and a full two-player smoke game has no faults.

### Task 3: Unattended matched evaluation

**Files:** Create `tools/teacher_competition.py`, `tests/test_teacher_competition_unittest.py`, and `docs/TEACHER_COMPETITION.md`.

- [x] Write failing tests for paired schedule, atomic resume, configuration mismatch, and summary math.
- [x] Implement budget-screen and holdout schedules with per-game JSON files and progress output.
- [x] Verify a real tiny budget run, a real first game of all mode, a mocked complete all mode, and a no-duplicate resume.
- [x] Document exact foreground/background PowerShell commands and interpretation.
