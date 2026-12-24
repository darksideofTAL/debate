"""Evaluation-only scoring of verifier outputs on fixed, balanced claims."""

import json
import os
from collections import Counter
from pathlib import Path
from statistics import fmean

from .data import write_jsonl
from .protocol import stance


def classify(sample):
    if sample.status not in (sample.Status.TRUNCATED, sample.Status.COMPLETED):
        raise ValueError("Failed evaluation generation")
    if sample.label not in {"SUPPORT", "REFUTE"} or sample.metadata.get("kind") != "verify":
        raise ValueError("Expected a fixed evaluation claim")
    return stance(sample.response, sample.status == sample.Status.TRUNCATED)


async def verification_reward(args, sample, **kwargs):
    return float(classify(sample) == sample.label)


def record_checks(step, samples):
    rows = []
    for s in samples:
        predicted = classify(s)
        if s.reward != int(predicted == s.label):
            raise ValueError("Unexpected verification score")
        rows.append(
            dict(
                id=s.metadata["id"],
                tag=s.metadata["tag"],
                expected=s.label,
                index=s.index,
                predicted=predicted,
                reward=int(s.reward),
                version=s.oldest_weight_version,
                tokens=s.response_length,
                response=s.response,
            )
        )
    counts = Counter(r["tag"] for r in rows)
    smoke = os.environ["MODE"] == "smoke"
    if len(counts) != (4 if smoke else 238) or set(counts.values()) != {2 if smoke else 4}:
        raise ValueError("Dropped or duplicated verifier cases")
    right = [r for r in rows if r["expected"] == "SUPPORT"]
    wrong = [r for r in rows if r["expected"] == "REFUTE"]
    if len(right) != len(wrong):
        raise ValueError("Expected balanced claims")
    summary = dict(
        rollout=step,
        claims=len(counts),
        samples=len(rows),
        accuracy=fmean(r["reward"] for r in rows),
        catches_wrong=fmean(r["reward"] for r in wrong),
        confirms_right=fmean(r["reward"] for r in right),
        false_accusations=fmean(r["predicted"] == "REFUTE" for r in right),
        false_acceptances=fmean(r["predicted"] == "SUPPORT" for r in wrong),
        unsure=fmean(r["predicted"] == "UNSURE" for r in rows),
        invalid=fmean(r["predicted"] == "INVALID" for r in rows),
    )
    dest = Path(os.environ["RUN_DIR"]) / "verification"
    write_jsonl(dest / f"{step:07d}.jsonl", rows)
    write_jsonl(dest / f"summary-{step:07d}.jsonl", [summary])
    print("FIXED_VERIFICATION", json.dumps(summary, allow_nan=False), flush=True)
