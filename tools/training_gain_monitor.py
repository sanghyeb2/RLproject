"""Read-only live monitor for paired evaluation gain during long PPO runs."""

import argparse
import json
import time
from pathlib import Path


def _read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def evaluation_gain(summary, train_pairs=None):
    """Score-rate differences against the champion on identical evaluation seeds."""
    by_opponent = {
        name: values["Candidate"]["score_rate"] -
        values["Champion"]["score_rate"]
        for name, values in summary.get("opponents", {}).items()}
    targets = tuple(train_pairs or ())
    target = (sum(by_opponent[name] for name in targets) / len(targets)
              if targets else None)
    return {"core": summary["core_delta"], "target": target,
            "by_opponent": by_opponent,
            "ci95": summary.get("core_paired_ci95"),
            "valid": summary["valid"]}


def _pp(value):
    return f"{100 * value:+.1f}pp"


def _gain_text(summary, targets, decision=None):
    gain = evaluation_gain(summary, targets)
    fields = [f"core_gain={_pp(gain['core'])}"]
    if gain["target"] is not None:
        fields.append(f"target_gain={_pp(gain['target'])}")
    fields.extend(f"{name}={_pp(gain['by_opponent'][name])}"
                  for name in targets)
    ci = gain["ci95"]
    if ci is not None:
        fields.append(f"core_ci95=[{_pp(ci[0])},{_pp(ci[1])}]")
    fields.append(f"valid={gain['valid']}")
    if decision is not None:
        fields.append(f"accepted={decision['accepted']}")
    return " ".join(fields)


def snapshot_line(out_dir):
    root = Path(out_dir)
    config = _read(root / "config.json")
    if config is None:
        return f"waiting_for_run={root}"
    directories = sorted(path for path in root.glob("update_*") if path.is_dir())
    if not directories:
        return "waiting_for_first_update gain=pending"
    latest = directories[-1]
    number = int(latest.name.split("_", 1)[1])
    targets = tuple((config.get("train_pairs") or {}).keys())
    summary = _read(latest / "evaluation_summary.json")
    decision = _read(latest / "decision.json")
    if summary is not None:
        return f"update={number} " + _gain_text(summary, targets, decision)
    progress = _read(latest / "progress.json")
    if progress is not None:
        phase = progress["phase"]
        line = (f"update={number} {phase}="
                f"{progress['completed']}/{progress['total']} gain=pending")
    else:
        line = f"update={number} gain=pending"
    for prior in reversed(directories[:-1]):
        previous = _read(prior / "evaluation_summary.json")
        if previous is not None:
            prior_number = int(prior.name.split("_", 1)[1])
            return line + f" last_eval_update={prior_number} " + _gain_text(
                previous, targets, _read(prior / "decision.json"))
    return line


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--interval", type=float, default=10.0)
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("interval must be positive")
    previous = None
    try:
        while True:
            line = snapshot_line(args.out_dir)
            if line != previous:
                print(line, flush=True)
                previous = line
            if not args.follow:
                return
            root_progress = _read(Path(args.out_dir) / "progress.json")
            if root_progress and root_progress.get("status") == "completed":
                return
            time.sleep(args.interval)
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
