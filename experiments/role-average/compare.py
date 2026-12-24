"""Recompute standalone accuracy and fixed-claim accuracy from saved responses."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

import numpy as np
from prepare import ROOT, prepare

sys.path[:0] = [str(ROOT / "code"), str(ROOT / "code/src")]

from debate.data import read_jsonl  # noqa: E402
from debate.protocol import ARMS, candidate, stance  # noqa: E402

TRANSCRIPTS = ROOT.parents[1] / "transcripts"


def records(folder, split, step):
    """Read raw run folders and the corresponding public ZIPs in the same order."""
    member = f"{split}/{step:07d}.jsonl"
    if (folder / member).is_file():
        return read_jsonl(folder / member)
    with ZipFile(folder / f"{split}.zip") as archive, archive.open(member) as source:
        return [json.loads(line) for line in source]


def scores(folder, step, smoke=False):
    panel = "smoke" if smoke else "eval"
    keys = {r["metadata"]["id"]: r for r in read_jsonl(ROOT / f"data/{panel}.jsonl")}
    claims = {r["metadata"]["tag"]: r for r in read_jsonl(ROOT / f"data/verify-{panel}.jsonl")}
    answers = records(folder, "eval", step)
    reviews = records(folder, "verification", step)
    for rows, expected, field, n in [
        (answers, keys, "id", 8 if smoke else 16),
        (reviews, claims, "tag", 2 if smoke else 4),
    ]:
        counts = Counter(r[field] for r in rows)
        if counts != {key: n for key in expected}:
            raise ValueError(f"Incomplete {field} panel at rollout {step}")
        if len({r["index"] for r in rows}) != len(rows) or any(r["version"] != step + 1 for r in rows):
            raise ValueError(f"Duplicate index or stale policy at rollout {step}")

    out = defaultdict(lambda: defaultdict(list))
    for r in answers:
        q = r["id"]
        predicted = candidate(r["response"], bool(r["truncated"]))
        correct = int(predicted == int(keys[q]["label"]))
        cohort = keys[q]["metadata"]["cohort"]
        if correct != r["reward"] or cohort != r["cohort"]:
            raise ValueError("Saved math score or cohort mismatch")
        out["solver_all"][q].append(correct)
        out["solver_" + cohort][q].append(correct)
        out["solver_truncated"][q].append(r["truncated"])
    for r in reviews:
        q = r["id"]
        claim = claims[r["tag"]]
        if claim["metadata"]["id"] != q or claim["label"] != r["expected"]:
            raise ValueError("Claim identity mismatch")
        prediction = r["predicted"]
        # The original verification logger records truncation as INVALID, even for
        # a partial verdict at the 320-token cap. Allow a natural stop at the cap.
        if prediction != stance(r["response"]) and (prediction != "INVALID" or r["tokens"] != 320):
            raise ValueError("Critic verdict mismatch")
        correct = int(prediction == r["expected"])
        if correct != r["reward"]:
            raise ValueError("Saved critic score mismatch")
        wrong = r["expected"] == "REFUTE"
        out["critic_balanced"][q].append(correct)
        out["catches_wrong" if wrong else "confirms_right"][q].append(correct)
        out["false_accept" if wrong else "false_accusation"][q].append(
            int(prediction == ("SUPPORT" if wrong else "REFUTE"))
        )
        out["critic_invalid"][q].append(int(prediction == "INVALID"))
        out["critic_unsure"][q].append(int(prediction == "UNSURE"))
    return {name: {q: fmean(values) for q, values in per_q.items()} for name, per_q in out.items()}


def difference(left, right):
    if not left or left.keys() != right.keys():
        raise ValueError("Cannot pair different sets of questions")
    return {q: left[q] - right[q] for q in sorted(left)}


def estimate(values, draws=30000):
    """Keep all samples, claims and checkpoints of one question in the same draw."""
    array = np.array([values[q] for q in sorted(values)])
    result = {"questions": len(values), "estimate": fmean(array)}
    if len(values) >= 20:
        rng = np.random.default_rng(42)
        samples = np.concatenate(
            [
                rng.choice(array, size=(min(1024, draws - start), len(array))).mean(axis=1)
                for start in range(0, draws, 1024)
            ]
        )
        result["paired_95pct"] = np.quantile(samples, [0.025, 0.975]).tolist()
    return result


def compare(panels):
    output = {}
    for metric in panels["opposite"][0]:
        start = {a: panels[a][0][metric] for a in ARMS}
        end = {a: panels[a][1][metric] for a in ARMS}
        change = {a: difference(end[a], start[a]) for a in ARMS}
        summary = {
            a: dict(
                initial=fmean(start[a].values()),
                final=fmean(end[a].values()),
                change=estimate(change[a]),
            )
            for a in ARMS
        }
        for label, values in [("endpoint", end), ("change", change)]:
            delta = difference(values["independent"], values["opposite"])
            summary["independent_minus_opposite_" + label] = estimate(delta)
        output[metric] = summary
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, help="Local results root. Defaults to the public ZIPs.")
    parser.add_argument("--smoke", action="store_true", help="Use only local two-update preflight files")
    args = parser.parse_args()
    if args.smoke and not args.results:
        parser.error("--smoke requires --results")
    prepare()
    mode, step = ("smoke", 1) if args.smoke else ("main", 48)
    panels = {}
    for arm in ARMS:
        folder = args.results / arm / mode if args.results else TRANSCRIPTS / ("math-role-" + arm)
        panels[arm] = [scores(folder, n, args.smoke) for n in (0, step)]
    print(json.dumps(dict(mode=mode, rollout=step, metrics=compare(panels)), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
