"""Non-mutating Miles metric hooks. Retain complete outcomes for paired scoring."""

import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from debate.metrics import record_checks

from debate.data import write_jsonl

from .outcome import extract


def observation(sample):
    m = sample.metadata
    if m["kind"] != "answers" or not 2 <= m["historical"] <= 6:
        raise ValueError("Outside the frozen numeric cohort")
    if sample.status not in (sample.Status.TRUNCATED, sample.Status.COMPLETED):
        raise ValueError("Generation failed, refusing to count it as an incorrect answer")
    parsed = extract(sample.response)
    truncated = int(sample.status == sample.Status.TRUNCATED)
    score = int(not truncated and parsed.value == int(sample.label))
    if sample.reward != score:
        raise ValueError("Engine reward disagrees with the scored response")
    if not sample.response_length or len(sample.tokens) <= sample.response_length:
        raise ValueError("No response or prompt tokens")
    return dict(
        id=m["id"],
        cohort=m["cohort"],
        source=m["source"],
        historical=m["historical"],
        key_status=m["key_status"],
        index=sample.index,
        group=sample.group_index,
        reward=int(score),
        predicted=parsed.value,
        valid=int(parsed.value is not None),
        extractor=parsed.source,
        truncated=truncated,
        response_tokens=sample.response_length,
        prompt_tokens=len(sample.tokens) - sample.response_length,
        version=sample.oldest_weight_version,
        response=sample.response,
    )


def metrics(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["id"]].append(r)
    sizes = {len(g) for g in groups.values()}
    if len(sizes) != 1:
        raise ValueError("Inconsistent number of attempts per question")
    n = sizes.pop()
    counts = [sum(r["reward"] for r in g) for g in groups.values()]
    return dict(
        questions=len(groups),
        samples=len(rows),
        attempts=n,
        reward=fmean(counts) / n,
        solved_once=fmean(c > 0 for c in counts),
        all_correct=fmean(c == n for c in counts),
        all_wrong=fmean(c == 0 for c in counts),
        mixed=fmean(0 < c < n for c in counts),
        valid=fmean(r["valid"] for r in rows),
        truncated=fmean(r["truncated"] for r in rows),
        mean_response_tokens=fmean(r["response_tokens"] for r in rows),
        generated_tokens=sum(r["response_tokens"] for r in rows),
    )


def record(phase, step, samples, elapsed=None):
    root = Path(os.environ["RUN_DIR"])
    rows = [observation(s) for s in samples]
    values = metrics(rows)
    n = int(os.environ["ATTEMPTS" if phase == "train" else "EVAL_ATTEMPTS"])
    if values["attempts"] != n:
        raise ValueError("Lost or repeated a sampled rollout")
    if phase == "train":
        for sample in samples:
            probs = sample.rollout_log_probs
            if (
                probs is None
                or len(probs) != sample.response_length
                or not all(map(math.isfinite, probs))
            ):
                raise ValueError("Bad rollout log probabilities")
    groups = {
        k: metrics(sub)
        for k in ["ok", "unchecked", "reword"]
        if (sub := [r for r in rows if r["key_status"] == k])
    }
    panels = {
        k: metrics(sub) for k in ("original", "fresh") if (sub := [r for r in rows if r["cohort"] == k])
    }
    summary = dict(
        phase=phase,
        rollout=step,
        time=time.time(),
        elapsed=elapsed,
        **values,
        keys=groups,
        panels=panels,
    )
    write_jsonl(root / phase / f"{step:07d}.jsonl", rows)
    write_jsonl(root / "summary" / f"{phase}-{step:07d}.jsonl", [summary])
    print("MATH_GRPO", json.dumps(summary, allow_nan=False), flush=True)
    return False


def train_log(rollout_id, args, samples, rollout_extra_metrics, rollout_time):
    flat = [s for batch in samples for s in (batch if isinstance(batch, list) else [batch])]
    return record("train", rollout_id + 1, flat, rollout_time)


def eval_log(rollout_id, args, data, extra_metrics):
    # Miles dispatches initial evaluation with rollout_id=0 as well as training rollout one.
    first = Path(os.environ["RUN_DIR"]) / "train/0000001.jsonl"
    step = 0 if rollout_id <= 0 and not first.exists() else rollout_id + 1
    if set(data) != {"numeric", "verification"}:
        raise ValueError("Expected the fixed numeric evaluation dataset")
    record_checks(step, data["verification"]["samples"])
    return record("eval", step, data["numeric"]["samples"])
