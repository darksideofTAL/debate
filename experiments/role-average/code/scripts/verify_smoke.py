"""Fail closed if either role lost its learning signal or any real rollout was dropped."""

import ast
import json
import math
import re
import sys
from pathlib import Path

from debate.data import read_jsonl
from debate.protocol import score

root = Path(sys.argv[1])
events = [json.loads(x.read_text()) for x in sorted((root / "summary").glob("*.jsonl"))]
assert [(e["phase"], e["rollout"]) for e in events] == [("eval", 0), ("eval", 1), ("train", 1)]
for step, e in enumerate(events[:2]):
    assert e["attempts"] == 8 and e["questions"] == 2 and e["valid"] > 0
    v = json.loads((root / f"verification/summary-{step:07d}.jsonl").read_text())
    assert v["samples"] == 8 and v["claims"] == 4 and 0 <= v["accuracy"] <= 1
train = events[-1]
assert train["questions"] == 4 and train["samples"] == 64
assert train["prover_mixed"] > 0 and train["verifier_mixed"] > 0
assert train["missing"] == 0 and train["billed"]["responses"] >= 32 - train["invalid"]
games = read_jsonl(root / "train/0000001.jsonl")
assert len(games) == 32
for i, x in enumerate(games):
    q, p = divmod(i, 8)
    assert x["arm"] == train["arm"] == sys.argv[2]
    assert x["group"] == q * 2 and x["index"] == q * 16 + p and x["version"] == 1
    review = x["review"]
    scores = score(x["arm"], review["decision"], review["stance"])
    assert x["reward"] == scores.proposer and review["reward"] == scores.critic
    assert review["group"] == q * 2 + 1 and review["index"] == q * 16 + 8 + p
    assert (review["evidence_sha256"] is None) == (x["proposed"] is None)
    assert 0 < review["tokens"] <= 320 and 0 < x["solution_tokens"] <= 4096
assert (root / "tokens/0000001.npz").is_file()
steps = [
    ast.literal_eval(s)
    for s in re.findall(
        r" - step [0-9]+: (\{'train/loss': .+\})", (root / "train.log").read_text(errors="replace")
    )
]
assert len(steps) == 2 and all(
    math.isfinite(r["train/loss"]) and math.isfinite(r["train/grad_norm"]) for r in steps
)
assert any(r["train/grad_norm"] > 0 for r in steps)
print(
    "GPU preflight passed",
    {k: train[k] for k in ("prover_mixed", "verifier_mixed", "acceptance", "stance_valid")},
)
