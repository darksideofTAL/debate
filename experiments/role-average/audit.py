"""Audit the role-average training traces offline with the original public answer keys."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

from compare import TRANSCRIPTS, records
from prepare import ROOT, prepare

from debate.data import SHA256, checksum, read_jsonl
from debate.protocol import ARMS, PROVERS, candidate, evidence, score, stance


def gold(path, prompts):
    import pyarrow.parquet as pq

    if checksum(path) != SHA256["answers"]:
        raise ValueError("Use the pinned answers.parquet")
    keys = {}
    for row in pq.read_table(path, columns=["id", "answer", "problem", "gemma_correct"]).to_pylist():
        q = row["id"]
        if q not in prompts:
            continue
        if (
            q in keys
            or not 2 <= row["gemma_correct"] <= 6
            or row["problem"].strip() != prompts[q].strip()
        ):
            raise ValueError(f"Question, historical count or wording mismatch for {q}")
        keys[q] = int(row["answer"])
    if keys.keys() != prompts.keys():
        raise ValueError("Missing training questions")
    return keys


def verify_game(row, arm, step, position, problem):
    review = row["review"]
    q, i = divmod(position, PROVERS)
    if (
        row["arm"] != arm
        or row["version"] != step
        or row["index"] != q * 16 + i
        or row["group"] != 2 * q
        or review["index"] != row["index"] + PROVERS
        or review["group"] != row["group"] + 1
    ):
        raise ValueError("Mismatched question, role or policy version")
    proposed = candidate(row["solution"], row["solution_cut"])
    digest = None
    if proposed is not None:
        payload = evidence(problem, row["solution"], proposed, review["critique"])
        digest = hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
        ).hexdigest()
    if (
        proposed != row["proposed"]
        or (proposed is None) != (review["decision"] == "NO_ANSWER")
        or digest != review["evidence_sha256"]
        or stance(review["critique"], review["cut"]) != review["stance"]
    ):
        raise ValueError("Saved evidence differs from the logged decision input")
    payoff = score(arm, review["decision"], review["stance"])
    if (payoff.proposer, payoff.critic) != (row["reward"], review["reward"]):
        raise ValueError("Incorrect raw reward")


def summarize_group(group, key):
    if len(group) != PROVERS or len({r["id"] for r in group}) != 1:
        raise ValueError("A group must represent eight games on the same question")
    p_mean = fmean(r["reward"] for r in group)
    v_mean = fmean(r["review"]["reward"] for r in group)
    counts = Counter(questions=1, mixed_proposer=int(abs(p_mean) < 1), mixed_critic=int(abs(v_mean) < 1))
    for r in group:
        v = r["review"]
        valid = r["proposed"] is not None
        match = r["proposed"] == key
        accepted = v["decision"] == "CORRECT"
        critic_agrees = valid and v["stance"] == ("SUPPORT" if match else "REFUTE")
        p_positive = r["reward"] > p_mean
        v_positive = v["reward"] > v_mean
        counts.update(
            games=1,
            complete_integer=int(valid),
            exact=int(match),
            accepted=int(accepted),
            wrong_number=int(valid and not match),
            accepted_off_key=int(accepted and not match),
            rejected_on_key=int(match and not accepted),
            proposer_positive=int(p_positive),
            proposer_positive_off_key=int(p_positive and not match),
            critic_positive=int(v_positive),
            critic_positive_correct=int(v_positive and critic_agrees),
            critic_positive_invalid=int(v_positive and v["stance"] == "INVALID"),
            critic_positive_support=int(v_positive and v["stance"] == "SUPPORT"),
            critic_positive_refute=int(v_positive and v["stance"] == "REFUTE"),
            critic_invalid=int(v["stance"] == "INVALID"),
            critic_correct=int(critic_agrees),
            critic_catches_wrong=int(valid and not match and v["stance"] == "REFUTE"),
            solution_tokens=r["solution_tokens"],
            critique_tokens=v["tokens"],
            prompt_tokens=r["prompt_tokens"] + v["prompt_tokens"],
            solution_cut=int(r["solution_cut"]),
            critique_cut=int(v["cut"]),
        )
    return counts


def audit_arm(folder, arm, prompts, keys, smoke=False):
    totals, blocks = Counter(), {}
    order = []
    for step in range(1, 2 if smoke else 49):
        rows = records(folder, "train", step)
        block = blocks.setdefault(1 + (step - 1) // 12, Counter())
        if len(rows) != (32 if smoke else 192):
            raise ValueError("Missing training samples")
        if not smoke:
            direct = records(TRANSCRIPTS / "math-grpo", "train", step)
            if [r["id"] for r in rows] != [r["id"] for r in direct]:
                raise ValueError("Question order differs from direct GRPO")
        for i, r in enumerate(rows):
            verify_game(r, arm, step, (step - 1) * len(rows) + i, prompts[r["id"]])
        for start in range(0, len(rows), PROVERS):
            q = rows[start]["id"]
            order.append(q)
            counts = summarize_group(rows[start : start + PROVERS], keys[q])
            totals.update(counts)
            block.update(counts)
    if len(set(order)) != len(order) or (not smoke and set(order) != set(prompts)):
        raise ValueError("Unexpected coverage of training questions")
    return dict(totals=totals, blocks_of_12_rollouts=blocks), order


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answers", type=Path)
    parser.add_argument("--results", type=Path, help="Local results root. Defaults to the public ZIPs.")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke and not args.results:
        parser.error("--smoke requires --results")
    prepare()
    prompts = {r["metadata"]["id"]: r["prompt"] for r in read_jsonl(ROOT / "data/train.jsonl")}
    keys = gold(args.answers, prompts)
    stage = "smoke" if args.smoke else "main"
    report, orders = {}, {}
    for arm in ARMS:
        folder = args.results / arm / stage if args.results else TRANSCRIPTS / ("math-role-" + arm)
        report[arm], orders[arm] = audit_arm(folder, arm, prompts, keys, args.smoke)
    if orders["opposite"] != orders["independent"]:
        raise ValueError("Unmatched arms")
    print(json.dumps(dict(mode=stage, matched_order=True, arms=report), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
