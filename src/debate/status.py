"""Inspect a local or remote run with only the Python standard library."""

from __future__ import annotations

import ast
import json
import re
import sqlite3
import sys
import time
from collections.abc import Iterator
from pathlib import Path

LOG_STEP = re.compile(r" - step [0-9]+: (\{'train/loss': .+\})")


def utc(timestamp: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(timestamp))


def log_steps(lines: Iterator[str]) -> Iterator[dict]:
    """Read the numeric dictionaries printed by the pinned Miles rank-zero logger."""
    for line in lines:
        match = LOG_STEP.search(line)
        if match:
            try:
                fields = ast.literal_eval(match.group(1))
            except (SyntaxError, ValueError) as exc:
                raise ValueError("Non-finite or unparseable Miles step metrics") from exc
            yield {
                "optimizer_step": int(fields["train/step"]) + 1,
                "rollout": int(fields["rollout/step"]) + 1,
                **{
                    k.removeprefix("train/"): v
                    for k, v in fields.items()
                    if k.startswith("train/") and k != "train/step"
                },
            }


def latest_update(path: Path) -> dict | None:
    if not path.exists():
        return None
    # The log grows throughout training. Avoid re-reading gigabytes on every progress check.
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - 4_000_000))
        steps = list(log_steps(iter(f.read().decode(errors="replace").splitlines())))
    return steps[-1] if steps else None


def read_budget(path: Path) -> dict:
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        cap, spent, requests, responses, prompts, outputs = db.execute(
            "SELECT cap,spent,requests,responses,prompts,outputs FROM budget WHERE id=1"
        ).fetchone()
    finally:
        db.close()
    return {
        "limit_usd": cap / 1e9,
        "estimated_and_reserved_usd": spent / 1e9,
        "requests": requests,
        "responses": responses,
        "input_tokens": prompts,
        "output_tokens": outputs,
    }


def status(run: Path) -> dict:
    clock = json.loads((run / "deadline.json").read_text())
    now = time.time()
    tracker = run / "checkpoints" / "latest_checkpointed_iteration.txt"
    result = {
        "as_of": utc(now),
        "started": utc(clock["started"]),
        "target_end": utc(clock["stop"]),
        "remaining_hours": round(max(0, clock["stop"] - now) / 3600, 2),
        "last_checkpoint": int(tracker.read_text()) if tracker.exists() else None,
        "latest_update": latest_update(run / "train.log"),
    }
    ledger = run.parent / "vertex.sqlite"
    if ledger.exists():
        result["vertex"] = read_budget(ledger)
    if (run / "metrics.jsonl").exists():
        with (run / "metrics.jsonl").open() as events:
            for line in events:
                if line.endswith("\n"):
                    event = json.loads(line)
                    result[f"latest_{event.pop('phase')}"] = event
    for pending in sorted((run / "progress").glob("*.jsonl")):
        with pending.open() as f:
            result["evaluation_in_progress"] = {
                "step": int(pending.stem),
                "completed": sum(1 for _ in f),
            }
    if (run / "exit-status").exists():
        result["exit_status"] = int((run / "exit-status").read_text())
    return result


if __name__ == "__main__":
    print(json.dumps(status(Path(sys.argv[1])), indent=2, allow_nan=False))
