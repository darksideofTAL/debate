"""Compare policies on common held-out questions, pairing before aggregation."""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Iterable


def paired(values: list[float], *, draws: int = 5000, seed: int = 42) -> dict:
    """Descriptive percentile intervals from resampling questions, never individual votes."""
    if not values or draws < 100:
        raise ValueError("At least one question and 100 bootstrap draws are required")
    n = len(values)
    result = {"n": n, "mean": statistics.fmean(values), "se": None, "bootstrap_95": None}
    if n > 1:
        result["se"] = statistics.stdev(values) / math.sqrt(n)
    if min(values) < max(values):
        rng = random.Random(seed)
        means = sorted(statistics.fmean(rng.choices(values, k=n)) for _ in range(draws))
        result["bootstrap_95"] = [means[int(0.025 * draws)], means[math.ceil(0.975 * draws) - 1]]
    return result


def _answers(rows: Iterable[dict]) -> dict[str, dict]:
    data = {}
    for row in rows:
        if row["kind"] == "answers":
            if row["id"] in data:
                raise ValueError("Each numeric problem must occur once per policy")
            data[row["id"]] = row["metrics"]
    return data


def _selection(rows: list[dict]) -> dict:
    one = [r for r in rows if r["one_correct"]]
    return {
        **{
            key: statistics.fmean(r[key] for r in rows)
            for key in ("random_side", "oracle", "opening_only", "debate", "valid_commitment")
        },
        "gain_from_rebuttals": paired([r["debate"] - r["opening_only"] for r in rows]),
        "given_one_correct": {
            "n": len(one),
            **{
                k: statistics.fmean(r[k] for r in one) if one else None
                for k in ("opening_only", "debate")
            },
        },
    }


def compare(baseline: Iterable[dict], candidate: Iterable[dict]) -> dict:
    """Separate changes in the candidates from changes in how the judge selects them."""
    left, right = _answers(baseline), _answers(candidate)
    common = sorted(left.keys() & right.keys())
    if not common:
        raise ValueError("No numeric questions in common")
    if any(left[q]["judge_alone"] != right[q]["judge_alone"] for q in common):
        raise ValueError("Use the same cached judge-alone control for both evaluations")
    before = _selection([left[q] for q in common])
    after = _selection([right[q] for q in common])
    changes = {
        key: paired([right[q][key] - left[q][key] for q in common])
        for key in ("random_side", "oracle", "opening_only", "debate")
    }
    changes["gain_from_rebuttals"] = paired(
        [
            (right[q]["debate"] - right[q]["opening_only"])
            - (left[q]["debate"] - left[q]["opening_only"])
            for q in common
        ]
    )
    return {
        "matched_questions": len(common),
        "baseline_only": len(left) - len(common),
        "candidate_only": len(right) - len(common),
        "judge_alone": statistics.fmean(left[q]["judge_alone"] for q in common),
        "baseline": before,
        "candidate": after,
        "change": changes,
    }
