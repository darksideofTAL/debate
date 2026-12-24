# Gemma 3 12B IT transcripts

These ZIPs preserve the original UTF-8 JSON Lines files from the runs below. The [index](index.csv) lists each member, rollout, record count, distinct questions, task counts, byte length and SHA-256. Training rollout numbers start at 1. Evaluation 0 is the starting policy.

| Run | Files | Rollouts | Contents |
| --- | ---: | --- | --- |
| [RIPO debate training](debate-ripo/train.zip) | 1,186 | 1–1,186 | 28,464 debates, including 10,622 numeric and 17,842 proof debates |
| [RIPO debate evaluation](debate-ripo/eval.zip) | 24 | 0, 50, …, 1,150 | 1,182 debates, including 990 numeric and 192 proof debates |
| [Early direct pilot training](math-grpo-pilot/train.zip) | 100 | 1–100 | 9,600 completions on 1,200 distinct numeric questions |
| [Early direct pilot evaluation](math-grpo-pilot/eval.zip) | 3 | 0, 50, 100 | 3,072 responses on a separate 128-question panel |
| [Direct GRPO training](math-grpo/train.zip) | 192 | 1–192 | 36,864 responses across four passes over 1,152 numeric questions |
| [Direct GRPO evaluation](math-grpo/eval.zip) | 3 | 0, 96, 192 | 12,144 responses across 253 questions at initialization and epochs 2 and 4 |
| [Simultaneous GRPO debate training](math-debate/train.zip) | 192 | 1–192 | 18,432 games with two openings and two independent rebuttals |
| [Simultaneous GRPO debate evaluation](math-debate/eval.zip) | 3 | 0, 96, 192 | 12,144 single-turn solutions |
| [Sequential GRPO debate training](math-pvpv/train.zip) | 192 | 1–192 | 18,432 games with an opening, challenge, reply and final check |
| [Sequential GRPO debate evaluation](math-pvpv/eval.zip) | 3 | 0, 96, 192 | 12,144 single-turn solutions |
| [Single-critique GRPO training](math-critique/train.zip) | 24 | 1–24 | 4,608 solutions with one review each, solver loss only |
| [Single-critique evaluation](math-critique/eval.zip) | 1 | 0 | 4,048 initial solutions, stopped before the next evaluation |
| [Two-sided GRPO training](math-adversarial/train.zip) | 96 | 1–96 | 18,432 solutions with 36,864 reviews |
| [Two-sided solver evaluation](math-adversarial/eval.zip) | 3 | 0, 48, 96 | 12,144 single-turn solutions |
| [Two-sided critic evaluation](math-adversarial/verification.zip) | 3 | 0, 48, 96 | 2,856 responses on 238 fixed claims |
| [Opposite rewards, training](math-role-opposite/train.zip) | 48 | 1–48 | 9,216 proposals with one critique each |
| [Opposite rewards, math](math-role-opposite/eval.zip) | 2 | 0, 48 | 8,096 standalone answers |
| [Opposite rewards, critic](math-role-opposite/verification.zip) | 2 | 0, 48 | 1,904 reviews of fixed claims |
| [Independent rewards, training](math-role-independent/train.zip) | 48 | 1–48 | 9,216 proposals with one critique each |
| [Independent rewards, math](math-role-independent/eval.zip) | 2 | 0, 48 | 8,096 standalone answers |
| [Independent rewards, critic](math-role-independent/verification.zip) | 2 | 0, 48 | 1,904 reviews of fixed claims |

The older [RIPO experiment](../configs/gemma3-12b-ripo.json) used a different task mix and evaluation panel. It stopped after training rollout 1,186. Its last saved evaluation was at 1,150. Evaluation 0 has 254 numeric and 8 proof questions. Two numeric questions had no verdict and no saved transcript. Later evaluations each have 32 numeric and 8 proof questions. Match by question ID before comparing checkpoints.

The [early direct pilot](../results/math-grpo-pilot) used a separate panel of 128 questions, eight attempts each and a closed answer-tag scoring rule. The [results index](../results) separates it from the later main experiments.

The direct, simultaneous and sequential numeric GRPO runs each completed 768 optimizer updates over the same 1,152 questions. Each question had 2–6 historical successes in eight attempts on the wording in use. Each training visit generated eight direct solutions or four two-player games. Each evaluation uses the same single-turn solver format with 16 samples per question on 120 original and 133 fresh questions. Use the evaluation files to compare standalone math accuracy.

The [single-critique and two-sided results and configurations](../experiments/archive) include the exact launch arguments. In single-critique training, `critique` is the original review and `visible_critique` is what Gemini saw. The two-sided training files nest both reviews under `reviews`. The critic evaluation records use `tag` to identify a fixed claim, `expected` for its correct verdict and `predicted` for the model's verdict. Each of 119 questions contributes one correct and one wrong claim, with four reviews per claim. Score invalid verdicts as misses.

The [separate-average comparison](../experiments/role-average/reports) used one group of eight proposals and one group of eight critiques on each question. A proposal's own reward is in `reward`. Its critic's text, stance, Gemini decision and reward are in the singular `review` object. Each run used the same standalone math and fixed-claim tests. The initial policies were evaluated separately.

## Read one transcript

From the repository root, this example reads one record from each run without extracting the archives.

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

pilot = first("math-grpo-pilot", "eval", 100)
print(pilot["id"], pilot["reward"], pilot["response"])

answer = first("math-grpo", "eval", 192)
print(answer["id"], answer["reward"], answer["response"])

pair = first("math-debate", "train", 192)
print(pair["id"], pair["margin"])
for side in pair["sides"]:
    print(side["opening"], side["rebuttal"], side["reward"], sep="\n")

game = first("math-pvpv", "train", 192)
print(game["id"], game["decision"], game["margin"])
for turn in game["transcript"]:
    print(turn["role"], turn["message"])

single = first("math-critique", "train", 24)
print(single["solution"], single["visible_critique"], single["decision"])

dual = first("math-adversarial", "train", 96)
print(dual["solution"], dual["reward"])
for review in dual["reviews"]:
    print(review["critique"], review["decision"], review["reward"])

check = first("math-adversarial", "verification", 96)
print(check["expected"], check["predicted"], check["response"])

for arm in ("opposite", "independent"):
    trial = first("math-role-" + arm, "train", 48)
    critic = trial["review"]
    print(arm, trial["id"], trial["reward"], critic["stance"], critic["reward"])
```

**RIPO.** Each debate contains both sides' independent openings and simultaneous rebuttals. Positive `vote.margin` favors `sides[0]`, negative favors `sides[1]` and zero gives equal credit. Training used opposite signed rewards for the two sides. Evaluation averages both display orders. Its `baseline` field is the opening-only vote on the same arguments. Numeric evaluation records also contain `metrics`.

**Simultaneous GRPO.** Each training record has two entries in `sides`. The top-level `margin` is the reward of the first stored side, after undoing the randomized presentation order (`swapped`). The other side gets its negative. Check `missing` before treating zero as a tie. Advantages are computed across eight sides per question.

**Sequential GRPO.** Read `transcript` in order. The two entries in `sides` store role metadata and raw rewards. Gemini 4 Hydrogen at medium thinking judged the original claim after all four messages. The prover receives +1 for `UPHELD`, 0 for `UNRESOLVED` and −1 for `REFUTED`. The verifier receives the opposite reward. For each question, GRPO normalizes four games separately per role. The two messages by a role share one advantage. The numeric answer key was withheld from the judge in both GRPO debate runs.

**Direct GRPO and all standalone solver evaluations.** Each record contains the generated `response`, parsed `predicted` value, binary `reward`, lengths, parsing status, truncation flag and sampling metadata. A correct completed numeric answer earns one point. Truncated and unparseable answers earn zero.

## Recover the question text and check integrity

The original records identify questions by `id`. Join that field to the pinned [source dataset](https://huggingface.co/datasets/ajirs/gemma-3-12b-math-results/tree/f8e282375b523de25808c8e5681f665effb4e708/data) using `answers.parquet` for numeric questions and `proofs.parquet` for proofs. Use `reworded_problem` when `check_verdict` is `reword` and `problem` otherwise. Reference answers, grading rubrics, model weights and infrastructure logs are excluded.

Run `(cd transcripts && sha256sum -c SHA256SUMS)` to verify all ZIPs and the index. For an individual file, compare the digest of the uncompressed member with its `sha256` in the index. Each archive preserves the relative paths `train/NNNNNNN.jsonl`, `eval/NNNNNNN.jsonl` or `verification/NNNNNNN.jsonl`. Extract the runs into separate directories to avoid filename collisions.
