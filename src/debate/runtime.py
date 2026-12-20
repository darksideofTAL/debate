"""One absolute deadline for the whole experiment, including any restarts."""

import json
import os
import time
from pathlib import Path


def deadline(directory: Path, hours: float) -> int:
    if not 0 < hours <= 72:
        raise ValueError("Choose a duration in (0, 72] hours")
    path = directory / "deadline.json"
    if not path.exists():
        now = int(time.time())
        with path.open("x") as f:
            json.dump({"started": now, "stop": now + int(hours * 3600)}, f)
    stop = int(json.loads(path.read_text())["stop"])
    if stop <= time.time():
        raise TimeoutError("This run has already reached its deadline")
    return stop


def finish_due() -> bool:
    root = Path(os.environ["RUN_DIR"])
    end = int(os.environ["DEBATE_STOP_AT"]) - int(os.getenv("FINAL_EVAL_SECONDS", "0"))
    return (root / "stop").exists() or time.time() >= end


def final_evaluation() -> bool:
    return (Path(os.environ["RUN_DIR"]) / "final_eval").exists()


def request_final_evaluation() -> bool:
    """Called only after a successful synchronous save at the final training boundary."""
    root = Path(os.environ["RUN_DIR"])
    if (root / "stop").exists() or int(os.getenv("FINAL_EVAL_SECONDS", "0")) == 0:
        return False
    (root / "final_eval").touch()
    return True


def pacing_delay(window: dict, *, now: float, spent: float, cap: float) -> float:
    """Smooth the judge allowance over training. Protect the initial and final comparisons."""
    # Leave 4% each for the two larger evaluations and 1% for retries near shutdown.
    start = window["started"]
    train_seconds = window["stop"] - start - int(os.getenv("FINAL_EVAL_SECONDS", "0"))
    progress = min(1.0, max(0.0, (spent / cap - 0.04) / 0.91))
    return max(0.0, start + train_seconds * progress - now)
