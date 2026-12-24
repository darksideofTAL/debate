"""Regenerate the numeric solver and fixed-claim scores from public JSONL archives."""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

TRANSCRIPTS = Path(__file__).resolve().parents[1] / "transcripts"


def score(run, step, panel, rows, expected_questions, attempts):
    counts = Counter(row["id"] for row in rows)
    if len(counts) != expected_questions or set(counts.values()) != {attempts}:
        raise ValueError(f"Unexpected sampling in {run} at {step} for {panel}")
    if any(row["reward"] not in (0, 1) for row in rows):
        raise ValueError(f"Non-binary evaluation reward in {run}")
    hits = sum(int(row["reward"]) for row in rows)
    return run, step, 4 * step, panel, len(counts), len(rows), hits, hits / len(rows)


def summarize():
    # RIPO used a changing mix of proof and numeric debates with a different score.
    for folder in sorted(TRANSCRIPTS.glob("math-*")):
        run = folder.name
        pilot = run == "math-grpo-pilot"
        for split in ("eval", "verification"):
            path = folder / (split + ".zip")
            if split == "verification" and not path.exists():
                continue
            with ZipFile(path) as archive:
                for member in sorted(archive.namelist()):
                    step = int(Path(member).stem)
                    with archive.open(member) as source:
                        rows = [json.loads(line) for line in source]
                    if pilot:
                        yield score(run, step, "pilot", rows, 128, 8)
                        continue
                    subgroups = defaultdict(list)
                    if split == "eval":
                        for row in rows:
                            subgroups[row["cohort"]].append(row)
                        yield score(run, step, "combined", rows, 253, 16)
                        for cohort, size in [("fresh", 133), ("original", 120)]:
                            yield score(run, step, cohort, subgroups[cohort], size, 16)
                    else:
                        claims = Counter((row["id"], row["tag"], row["expected"]) for row in rows)
                        if len(claims) != 238 or set(claims.values()) != {4}:
                            raise ValueError(f"Invalid claim counts for {member} in {run}")
                        for row in rows:
                            if row["reward"] != int(row["predicted"] == row["expected"]):
                                raise ValueError(f"Verdict score mismatch for {member} in {run}")
                            subgroups[row["expected"]].append(row)
                        yield score(run, step, "balanced_claims", rows, 119, 8)
                        yield score(run, step, "wrong_claims", subgroups["REFUTE"], 119, 4)
                        yield score(run, step, "right_claims", subgroups["SUPPORT"], 119, 4)


if __name__ == "__main__":
    output = csv.writer(sys.stdout, lineterminator="\n")
    output.writerow(
        ("run", "rollout", "optimizer_steps", "panel", "questions", "samples", "correct", "accuracy")
    )
    output.writerows(summarize())
