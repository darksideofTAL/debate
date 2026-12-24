"""One absolute deadline for the whole experiment, including any restarts."""

import os
import sqlite3
import time
from pathlib import Path


def finish_due() -> bool:
    root = Path(os.environ["RUN_DIR"])
    end = int(os.environ["DEBATE_STOP_AT"]) - int(os.getenv("FINAL_EVAL_SECONDS", "0"))
    if (root / "stop").exists() or time.time() >= end:
        return True
    # Finish at a checkpoint with headroom for retries. Each request also reserves its maximum.
    with sqlite3.connect("file:" + os.environ["LEDGER_PATH"] + "?mode=ro", uri=True) as db:
        remaining = db.execute("SELECT cap - spent FROM budget WHERE id=1").fetchone()[0]
    return remaining < 13 * 10**9


def final_evaluation() -> bool:
    return (Path(os.environ["RUN_DIR"]) / "final_eval").exists()


def request_final_evaluation() -> bool:
    """Called only after a successful synchronous save at the final training boundary."""
    root = Path(os.environ["RUN_DIR"])
    if (root / "stop").exists() or int(os.getenv("FINAL_EVAL_SECONDS", "0")) == 0:
        return False
    (root / "final_eval").touch()
    return True
