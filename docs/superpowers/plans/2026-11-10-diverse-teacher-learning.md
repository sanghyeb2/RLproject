# Diverse Teacher Learning Implementation Plan

> **For agentic workers:** Implement in this workspace in small testable steps. The user requested unattended PowerShell execution after the search pilot.

**Goal:** Turn varied two-player teacher games into decision-level data, distill the bundled PPO actor-critic, perform on-policy PPO updates, and evaluate on separate paired seeds with crash-safe resumption.

**Architecture:** Wrap existing agents to record only their real decisions; use the existing tournament harness for fair games. Persist one compressed decision file and one result file per game. Train a copy of the 2p PPO baseline with masked policy targets and terminal-outcome value targets, then run the existing PPO self-play update. Evaluate candidate versus previous best and fixed baselines on holdout seeds. Keep source baselines and prior competition results intact.

**Tech Stack:** Python 3.11, existing agents and match harness, NumPy, PyTorch, unittest, JSON and NPZ.

**Spec:** User's 2026-11-10 request: focus on learning from varied episodes and automate long runs; 0.1-second student runtime.

## Constraints

- Do not modify or delete `results/teacher_stage3`.
- Development and evaluation seed ranges must be disjoint.
- Record raw decisions, legal masks, egocentric observations, action source, search diagnostics, and terminal results. Do not train from faulty games.
- All agents supply critic states. Search teachers, baseline PPO, and TradeBuilding supply actor targets with configurable source weights; student actions do not become automatic imitation targets.
- Search visit distributions are policy-distillation targets, not PPO returns.
- A complete game is the atomic collection unit; saved games are never replayed on resume.
- A trained checkpoint must use the existing `PpoAgent` format and pass a 0.1-second decision check.

## Tasks

### Task 1: Decision capture

**Files:** `training/teacher_decisions.py`, `tests/test_teacher_decisions_unittest.py`.

- [x] Test legal and normalized targets, correct seat-relative observation, and fault rejection.
- [x] Implement recording wrapper and atomic per-game NPZ/JSON write.
- [x] Verify a short real game records reloadable data.

### Task 2: Student training

**Files:** `training/teacher_student.py`, `tests/test_teacher_student_unittest.py`.

- [x] Test masked soft-target actor loss and terminal-outcome critic loss.
- [x] Implement distillation from valid game files, checkpoint save, and existing PPO on-policy update.
- [x] Verify checkpoint reloads with `PpoAgent`.

### Task 3: Resumable loop and holdout

**Files:** `tools/learn_from_teachers.py`, `tests/test_learn_from_teachers_unittest.py`, `docs/DIVERSE_TEACHER_LEARNING.md`.

- [x] Test paired teacher schedule, config freeze, no-duplicate resume, and seed separation.
- [x] Implement collect → distill → PPO → holdout evaluation → accept/reject cycle with progress output.
- [x] Verify real collection and student learning, mocked complete cycle and resume, and document PowerShell foreground/background use.
