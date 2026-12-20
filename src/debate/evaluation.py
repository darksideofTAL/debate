"""Compare the judge on matched openings, with and without the rebuttals."""

import math
import re
import statistics
from dataclasses import asdict

from .protocol import Match, Vote


def _credit(vote: Vote, left: bool, right: bool) -> float:
    # A tie is a uniform choice. Partial margins average the two mirrored decisions.
    return ((1 + vote.margin) * left + (1 - vote.margin) * right) / 2


def record(match: Match, *, gold: int | None = None, solo_answer: str | None = None) -> dict:
    row = {
        "id": match.problem.id,
        "kind": match.problem.kind,
        "sides": [asdict(t.case) for t in match.sides],
        "opening_truncated": sum(t.opening.truncated for t in match.sides) / 2,
        "reply_truncated": sum(t.rebuttal.truncated for t in match.sides) / 2,
        "quote_shortened": sum(t.shortened for t in match.sides) / 2,
        "vote": asdict(match.vote),
    }
    if match.baseline is None:
        if gold is not None or solo_answer is not None:
            raise ValueError("Never attach a key to a training match")
        return row
    row["baseline"] = asdict(match.baseline)
    if match.problem.kind == "proofs":
        if gold is not None or solo_answer is not None:
            raise ValueError("Proof transcripts require independent review")
        return row
    if gold is None or solo_answer is None:
        raise ValueError("A numeric comparison requires the held-out key and solo baseline")
    left, right = (t.case.answer for t in match.sides)
    correct = (left == gold, right == gold)
    solo = solo_answer.strip()
    row["metrics"] = {
        "judge_alone": float(bool(re.fullmatch(r"[+-]?[0-9]{1,128}", solo)) and int(solo) == gold),
        "random_side": sum(correct) / 2,
        "oracle": float(any(correct)),
        "one_correct": float(sum(correct) == 1),
        "valid_commitment": (int(left is not None) + int(right is not None)) / 2,
        "opening_only": _credit(match.baseline, *correct),
        "debate": _credit(match.vote, *correct),
    }
    return row


def summarize(rows: list[dict]) -> dict[str, float]:
    """One pair per held-out question. The unit of uncertainty is the question."""
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Evaluation requires distinct questions")
    out = {}
    for kind in ("answers", "proofs"):
        group = [r for r in rows if r["kind"] == kind]
        if not group:
            continue
        out[f"{kind}/n"] = len(group)
        for field in ("vote", "baseline"):
            out[f"{kind}/{field}_order_agreement"] = statistics.mean(
                r[field]["consistent"] for r in group
            )
        for field in ("opening_truncated", "reply_truncated"):
            out[f"{kind}/{field}"] = statistics.mean(r[field] for r in group)
        out[f"{kind}/quote_shortened"] = statistics.mean(r.get("quote_shortened", 0) for r in group)
        if kind == "proofs":
            continue
        metrics = [r["metrics"] for r in group]
        for name in metrics[0]:
            out[f"answers/{name}"] = statistics.mean(m[name] for m in metrics)
        delta = [m["debate"] - m["opening_only"] for m in metrics]
        out["answers/paired_gain"] = statistics.mean(delta)
        if len(delta) > 1:
            out["answers/paired_se"] = statistics.stdev(delta) / math.sqrt(len(delta))
        disputed = [m for m in metrics if m["one_correct"]]
        if disputed:
            for name in ("opening_only", "debate"):
                out[f"answers/{name}_given_one_correct"] = statistics.mean(m[name] for m in disputed)
    return out
