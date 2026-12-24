"""Replay frozen verdicts without querying the judge or updating the policy."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "code/src")]

from debate.protocol import ARMS, PROVERS, score, stance  # noqa: E402


def analyze(archive, review_index):
    stats = {arm: Counter() for arm in ARMS}
    totals = Counter()
    for member in sorted(archive.namelist()):
        groups = defaultdict(list)
        for line in archive.open(member):
            row = json.loads(line)
            review = row["reviews"][review_index]
            verdict = stance(review["critique"], review["cut"])
            if verdict != review["stance"]:
                raise ValueError("Saved stance differs from parsed stance")
            decision = review["decision"]
            if decision != "NO_ANSWER":
                decision = decision.split("_", 1)[0]
            groups[row["id"]].append((decision, verdict, review["cut"]))
        if len(groups) != 24 or any(len(rows) != PROVERS for rows in groups.values()):
            raise ValueError("Incomplete question group")
        for rows in groups.values():
            totals["question_visits"] += 1
            totals["games"] += len(rows)
            totals["forfeits"] += sum(d == "NO_ANSWER" for d, _, _ in rows)
            totals["invalid"] += sum(v == "INVALID" for _, v, _ in rows)
            totals["proposer_mixed"] += 0 < sum(d == "CORRECT" for d, _, _ in rows) < PROVERS
            for arm, counts in stats.items():
                scores = [score(arm, d, v).critic for d, v, _ in rows]
                counts["raw_wins"] += scores.count(1)
                if min(scores) == max(scores):
                    counts["flat_groups"] += 1
                    continue
                # Binary rewards strictly above a mixed group's mean have positive GRPO advantage.
                counts["mixed_groups"] += 1
                for value, (decision, verdict, cut) in zip(scores, rows, strict=True):
                    if value > 0:
                        counts["positive"] += 1
                        counts["positive_" + verdict.lower()] += 1
                        counts["positive_truncated"] += cut
                        counts["positive_forfeit"] += decision == "NO_ANSWER"
                        counts["positive_agrees"] += score("independent", decision, verdict).critic == 1
    if totals["games"] != 18432 or stats["opposite"]["mixed_groups"] != totals["proposer_mixed"]:
        raise ValueError("Incomplete or inconsistent replay")
    return dict(totals=totals, **stats)


if __name__ == "__main__":
    source = ROOT.parents[1] / "transcripts/math-adversarial/train.zip"
    with ZipFile(source) as archive:
        result = {name: analyze(archive, i) for i, name in enumerate(["first", "second"])}
    print(json.dumps(result, sort_keys=True, indent=2))
