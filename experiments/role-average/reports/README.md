# Separate proposer and critic averages

Both runs completed one epoch from fresh Gemma 3 12B IT weights. Each used the same 1,152 questions in the same order, 9,216 games, 48 rollouts and 192 optimizer updates. Each question contributed eight proposals and eight critiques. Only the critic reward rule changed. Token counts and elapsed times differed.

**Neither arm showed a clear gain in standalone math accuracy.** The independent critic learned to support nearly every claim. On the final balanced test, it confirmed 455 correct claims and rejected only two wrong claims. A critic that always supports would score 50%.

| Held-out measure | Opposite, initial → final | Independent, initial → final |
| --- | ---: | ---: |
| Math, 253 questions × 16 | 2,373 → 2,383 / 4,048 | 2,405 → 2,341 / 4,048 |
| Math accuracy | 58.62% → 58.87% | 59.41% → 57.83% |
| Fresh math, 133 questions × 16 | 55.92% → 55.97% | 55.83% → 54.65% |
| Balanced critic accuracy | 43.07% → 48.74% | 46.64% → 48.00% |
| Wrong claims refuted, out of 476 | 16 → 42 | 23 → 2 |
| Correct claims supported, out of 476 | 394 → 422 | 421 → 455 |
| Invalid critiques, out of 952 | 129 → 41 | 92 → 36 |

The changes in overall math accuracy were +0.25 percentage points for opposite rewards (paired 95% interval −1.61 to +2.10) and −1.58 for independent rewards (−3.26 to +0.10). The difference in changes, independent minus opposite, was −1.83 points (−4.20 to +0.57). These intervals resample questions and do not measure variation across training seeds. Both runs used a single seed.

## Which responses received positive training credit?

For each role, rewards above the mean of the eight responses on that question give positive GRPO advantage. A unanimously accepted group gives no proposer advantage.

| Training measure | Opposite | Independent |
| --- | ---: | ---: |
| Positive proposer advantages | 4,107 | 4,172 |
| Off-key proposals with positive advantage | 4 | 4 |
| Gemini acceptances among completed wrong integers | 4 / 3,654 | 4 / 3,704 |
| Positive critic advantages | 3,333 | 4,129 |
| Positive critics with the right verdict by the numeric key | 117 | 4,125 |
| Positive critics saying SUPPORT | 2,831 | 4,032 |
| Positive critics with an invalid verdict | 387 | 0 |

The opposite rule rewards a critic whenever the proposal fails in a mixed group, even if the critic supports it. Under the independent rule, 97.7% of positive critic advantages went to SUPPORT. That concentration is consistent with the weak refutation performance on the fixed panel. The two arms tied on the number of off-key answers receiving positive advantage. The questions were previously screened for judge and answer-key agreement, and a disagreement can reflect an ambiguous key. These results do not establish a reduction in reward hacking.

## Evidence and reproduction

- [Paired estimates and 95% intervals](comparison.json) and [training audit by 12-rollout block](training.json).
- [One row per rollout](rollouts.csv) and [one row per optimizer step](optimizer.csv). Both use one-based numbering. `acceptance` measures Gemini's judgments, while held-out math accuracy uses the fixed answer keys.
- [Run settings, code hashes, smoke checks and checkpoint validation](run.json), [actual trainer arguments](arguments.txt) and [reward definitions](../README.md). The `ARM` environment variable selects the critic rule.
- [Opposite-reward transcripts](../../../transcripts/math-role-opposite) and [independent-reward transcripts](../../../transcripts/math-role-independent) include all training games and both evaluation panels at rollouts 0 and 48.

Use the [offline verification instructions](../README.md#verify-the-comparison-offline) to regenerate the estimates from the ZIPs. No model or paid service is needed for scoring.
