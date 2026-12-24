# Single-critique and two-sided GRPO runs

Both runs used Gemma 3 12B IT with rank-16 LoRA, Miles, four H100s and Gemini 4 Hydrogen at MEDIUM. Training used 1,152 numeric questions with 2–6 historical successes in eight attempts. The solver evaluation samples 16 standalone answers on each of 253 held-out questions. Scores below count every attempt, including invalid completions.

| Run | Training completed | Solver at start | Solver at end | Fixed-claim critic |
| --- | --- | --- | --- | --- |
| [Single critique](../../transcripts/math-critique) | 24 rollouts, 96 updates, half an epoch | 2,396/4,048 (59.19%) | Stopped before evaluation | No panel |
| [Two-sided](../../transcripts/math-adversarial) | 96 rollouts, 384 updates, two epochs | 2,380/4,048 (58.79%) | 2,423/4,048 (59.86%) | 414/952 → 284/952 |

**Single critique.** Gemini saw one proposed solution and the first 100 words of a review. Only solver completions had policy loss. The judge accepted 2,757 of 4,608 training attempts. The job stopped on request. Its planned second arm did not run. There is no measured change in held-out accuracy for this condition. The [original arguments](single-critique-arguments.txt) and [runnable kit](single-critique-grpo.zip) preserve the planned horizon.

**Two-sided.** Eight solvers competed per question. Two independent critics competed on each answer. The solver improved by 1.06 percentage points with a paired 95% interval of −0.82 to +2.96. On the 133 fresh questions, the change was 55.22% to 57.19%. On a fixed balanced panel, critics correctly rejected just 15 of 476 wrong claims at the end and 443 of all 952 responses were invalid. All 6,706 non-tied critic comparisons came from the evidence-quality tiebreak. This experiment provides no clear evidence that general math accuracy improved or that the system reduced reward hacking. The training questions had been screened for earlier judge and key agreement.

See the [exact arguments](two-sided-arguments.txt), [runnable kit](two-sided-grpo.zip), [solver comparison](two-sided-results/comparison.json), [critic breakdown](two-sided-results/verifier.json), [training audit](two-sided-results/train-audit.json) and [judgment counts](two-sided-results/training.json). The transcript index and checksums are [here](../../transcripts).

## Inspect a kit offline

From this directory, verify the packages and unzip either into its own folder. Each kit has a README, pinned Miles image and patch, scripts, model hashes, frozen training prompts without keys, held-out inputs with evaluation labels, and tests. Use the original dataset and model under their respective terms. No credentials, host logs or model weights are included.

```bash
sha256sum -c SHA256SUMS
unzip two-sided-grpo.zip
cd two-sided-grpo
sha256sum --quiet -c SHA256SUMS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash run.sh tests
```

The model export requires authorized Gemma access. The GPU stages in the kits incur compute and Vertex charges. Keep their outputs outside Git.
