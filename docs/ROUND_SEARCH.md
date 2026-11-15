# Round-aware Puerto Rico search teacher

`agents/round_search_agent.py` is an experimental **offline two-player teacher**.
It contains no PPO model and is not an entrant for the official 0.1 s limit.

## Decision method

- **Role choice:** For each sampled hidden plantation order, compare *every*
  legal role using that same order. Resolve the selected role and all following
  roles until the current round ends. At the first opponent role choice, inspect
  every legal counter-role by playing its phase with a fast scripted policy and
  selecting the resulting state the opponent values most. Script the rest of
  the round with `TwoPlayerActionValue`.
- **Round boundary:** Score ongoing states by the existing two-player margin
  heuristic, which includes confirmed VP, held goods, doubloons, active
  production, infrastructure, and occupied large-building bonuses. A terminal
  state uses the actual winner and VP margin.
- **Time limit:** Complete comparisons of all roles are accumulated. If time
  expires mid-batch, discard that batch; if none completes, use the static
  role heuristic. Each batch uses a fresh hidden plantation order from the
  legal `ForwardModel.clone()` API. Default role budget is 2.5 s, at most 256
  complete worlds.
- **Other choices:** Use the original `SearchAgent` alpha-beta policy with its
  standard 1500-node and 0.9 s budgets. This isolates the new experiment to
  role selection.

This is **not MCTS**: role choices are repeatedly compared by sampled
round-length rollouts, with a one-step opponent reply search. The next
experiment should compare it with Search1500, not presume superiority.

## Run

The current Windows `.venv` needs the system Python packages on `PYTHONPATH`:

```powershell
$env:PYTHONPATH = 'C:\Users\user\AppData\Local\Programs\Python\Python311\Lib\site-packages'
& .\.venv\Scripts\python.exe -m unittest tests.test_round_search_unittest -v
& .\.venv\Scripts\python.exe -u -m tools.eval_round_search --opponent Search --pairs 2 --seed 32001
```

`--pairs 2` uses two seeds in both seats (four games). Opponents: `Search`,
`SearchLite`, `PPO`, `TradeBuilding`, `ActionValue`. Budgets can be adjusted with
`--role-s`, `--routine-s`, and `--nodes`.

## Initial smoke (10 November 2026)

Default 2.5 s role search, 0.9 s / 1500-node other search. Same seed is used
for both seats. These samples verify functionality, **not strength**.

| Opponent | Seeds | Wins/games | VP margins | Teacher faults |
|---|---|---:|---|---:|
| Search1500 | 32001–32002 | 3/4 | +9, +4, -1, +11 | 0 |
| PPO | 32001 | 1/2 | -2, +33 | 0 |

The results are too small to demonstrate teacher improvement. Before producing
student training data, use separate development and holdout seed sets, both
seats, and compare against PPO, Search1500, and other strong baselines. Record
win rate, VP margin, and faults for each configuration. A second ablation
should compare the opponent-response lookahead with a purely scripted reply.
