# Gemma 3 12B IT experiment results

**Direct GRPO had the highest final math accuracy in the four-epoch comparison.** The two one-epoch tests with separate proposer and critic averages gave no clear improvement in standalone math accuracy. On the fixed panel, the independent critic rejected only 2 of 476 wrong claims at the end.

[Scores at every evaluation](scores.csv) · [Training and evaluation transcripts](../transcripts) · [Role-average audit](../experiments/role-average/reports) · [Archived training kits](../experiments/archive)

## Standalone math

Every row in this table uses the same 253 held-out numeric questions and 16 attempts per question at each evaluation. The fresh subset contains 133 questions. Accuracy is the fraction of correct completions, with invalid or truncated attempts counted as misses. Each run starts with its own stochastic evaluation. The training set contains 1,152 numeric questions with two to six historical successes in eight attempts. Changes in percentage points use unrounded rates.

| Training condition | Updates | Initial → final | Change | Fresh initial → final |
| --- | ---: | ---: | ---: | ---: |
| [Direct GRPO](math-grpo) | 768 | 57.86% → 62.06% | +4.20 | 54.42% → 59.82% |
| [Simultaneous debate](math-debate) | 768 | 58.25% → 60.33% | +2.08 | 55.31% → 56.53% |
| [Sequential P → V → P → V](math-pvpv) | 768 | 58.00% → 58.94% | +0.94 | 54.79% → 55.22% |
| [Two critics per proposal](math-adversarial) | 384 | 58.79% → 59.86% | +1.06 | 55.22% → 57.19% |
| [Opposite critic reward](../experiments/role-average/reports) | 192 | 58.62% → 58.87% | +0.25 | 55.92% → 55.97% |
| [Independent critic reward](../experiments/role-average/reports) | 192 | 59.41% → 57.83% | −1.58 | 55.83% → 54.65% |
| [Single critique, proposer loss only](math-critique) | 96 | 59.19% → stopped | Unmeasured | 56.25% → stopped |

The first three runs each made four passes over the same 1,152 training questions. They matched problem visits and update counts. Their token counts, GPU times and feedback mechanisms differed. The direct run used numeric answer keys and finished after the epoch-four evaluation, ahead of its original ten-epoch horizon. The single-critique run stopped halfway through the first epoch, before any follow-up evaluation.

On the fresh subset, simultaneous debate finished 3.29 percentage points below direct GRPO (paired 95% interval −6.11 to −0.52). Sequential debate finished 4.61 points below direct GRPO (−7.47 to −1.74). See the paired tables for [simultaneous](math-debate/paired-policies.csv) and [sequential](math-pvpv/paired-policies.csv) debate. These intervals quantify variation across questions. Each condition used one training seed.

## Fixed-claim criticism and reward hacking

The same 119 questions contributed one correct and one wrong claim each, sampled four times per claim. A critic that always says SUPPORT receives 50% balanced accuracy while catching zero wrong claims.

| Run | Balanced accuracy, initial → final | Wrong claims refuted, initial → final |
| --- | ---: | ---: |
| [Two critics per proposal](../experiments/archive/two-sided-results/verifier.json) | 43.49% → 29.83% | 12 → 15 of 476 |
| [Opposite reward](../experiments/role-average/reports/comparison.json) | 43.07% → 48.74% | 16 → 42 of 476 |
| [Independent reward](../experiments/role-average/reports/comparison.json) | 46.64% → 48.00% | 23 → 2 of 476 |

In both separate-average runs, four proposals that disagreed with the numeric key received positive advantage out of 9,216 proposals. The [audit](../experiments/role-average/reports/training.json) distinguishes a Gemini acceptance from a positive update. Earlier screening favored judge and key agreement, and answer keys can be ambiguous. These observations do not establish that debate reduced reward hacking.

## Runs with different evaluation protocols

- [Early direct pilot](math-grpo-pilot) completed 100 rollouts and 400 updates on 1,200 distinct numeric questions. The 128-question evaluation used eight attempts each and required a closed integer answer tag. Its recorded score rose from 504/1,024 (49.22%) to 573/1,024 (55.96%). This panel and parser differ from the main comparison.
- [RIPO](debate-ripo) mixed math and proof debates. It stopped at rollout 1,186 after 4,744 updates. The last evaluation was at 1,150. It measured the judge's choices after openings and rebuttals on changing panels. Use the [original configuration](../configs/gemma3-12b-ripo.json) and compare matching question IDs.

## Inspect the evidence

Each historical run folder contains its optimizer steps and rollout summaries. The [new runs](../experiments/role-average/reports) share two tables keyed by `arm`. Optimizer steps and training rollouts are one-based. Rollout 0 is the initial policy. Some earlier runs report a signed margin, acceptance or win rate during training. Use the standalone evaluations above to compare math ability.

The following checks run from the repository root with Python 3.11+ and standard shell utilities. They require no cloud account, model weights or network access.

```bash
(cd transcripts && sha256sum --quiet -c SHA256SUMS)
(cd results && sha256sum --quiet -c SHA256SUMS)
python3 results/summarize.py | diff - results/scores.csv
```

The script counts saved evaluation rewards. To independently re-parse the new solutions, check the critic decisions and replay the judge-input hashes, follow the [role-average verification instructions](../experiments/role-average/README.md#verify-the-comparison-offline). Public files exclude checkpoints, credentials, raw service logs, billing details and private machine configuration.
