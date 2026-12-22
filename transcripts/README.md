# Gemma 3 12B IT transcripts

These four ZIPs preserve the original UTF-8 JSON Lines files from two completed runs. The [index](index.csv) lists each member, rollout, record count, distinct questions, task counts, byte length and SHA-256. Training rollout numbers start at 1. Evaluation 0 is the starting policy.

| Run | Files | Rollouts | Contents |
| --- | ---: | --- | --- |
| [RIPO debate training](debate-ripo/train.zip) | 1,186 | 1–1,186 | 28,464 debates, including 10,622 numeric and 17,842 proof debates |
| [RIPO debate evaluation](debate-ripo/eval.zip) | 24 | 0, 50, …, 1,150 | 1,182 debates, including 990 numeric and 192 proof debates |
| [Direct GRPO training](math-grpo/train.zip) | 192 | 1–192 | 36,864 responses across four passes over 1,152 numeric questions |
| [Direct GRPO evaluation](math-grpo/eval.zip) | 3 | 0, 96, 192 | 12,144 responses across 253 questions at initialization and epochs 2 and 4 |

**These runs used different tasks and evaluation panels.** The older [RIPO experiment](../configs/gemma3-12b-ripo.json) stopped after training rollout 1,186. Its last saved evaluation was at 1,150. Evaluation 0 has 254 numeric and 8 proof questions. Two numeric questions had no verdict and no saved transcript. Later evaluations each have 32 numeric and 8 proof questions. Match by question ID before comparing checkpoints.

The direct GRPO baseline completed 768 optimizer updates. Each question had 2–6 historical successes in eight attempts on the wording in use. The baseline sampled eight responses per training visit and 16 per evaluation question. Each evaluation covers 120 original and 133 fresh questions. The newer GRPO debate experiment is separate.

## Read one transcript

From the repository root, this example reads a debate and a direct response without extracting either archive.

```python
import json
from zipfile import ZipFile

def first(run, split, rollout):
    with ZipFile(f"transcripts/{run}/{split}.zip") as archive:
        with archive.open(f"{split}/{rollout:07d}.jsonl") as rows:
            return json.loads(next(rows))

match = first("debate-ripo", "eval", 1150)
print(match["id"], match["vote"])
for side in match["sides"]:
    print(side["opening"], side["rebuttal"], sep="\n")

answer = first("math-grpo", "eval", 192)
print(answer["id"], answer["reward"], answer["response"])
```

Each debate contains both sides' independent openings and simultaneous rebuttals. Positive `vote.margin` favors `sides[0]`, negative favors `sides[1]` and zero gives equal credit. Training used opposite signed rewards for the two sides. Evaluation averages both display orders. Its `baseline` field is the opening-only vote on the same arguments. Numeric evaluation records also contain `metrics`.

Each direct record contains the generated `response`, parsed `predicted` value, binary `reward`, lengths, parsing status, truncation flag and sampling metadata. A correct completed numeric answer earns one point. Truncated and unparseable answers earn zero.

## Recover the question text and check integrity

The original records identify questions by `id`. Join that field to the pinned [source dataset](https://huggingface.co/datasets/ajirs/gemma-3-12b-math-results/tree/f8e282375b523de25808c8e5681f665effb4e708/data) using `answers.parquet` for numeric questions and `proofs.parquet` for proofs. Use `reworded_problem` when `check_verdict` is `reword` and `problem` otherwise. Reference answers, grading rubrics, model weights and infrastructure logs are excluded.

Run `(cd transcripts && sha256sum -c SHA256SUMS)` to verify all four ZIPs and the index. For an individual file, compare the digest of the uncompressed member with its `sha256` in the index. Each archive preserves the relative paths `train/NNNNNNN.jsonl` or `eval/NNNNNNN.jsonl`. Extract the runs into separate directories to avoid filename collisions.
