# One proposer group and one critic group per question

Can a shared policy learn to solve numeric problems and to recognize wrong answers when the two roles get separate GRPO baselines? This experiment changes one line of the incentive scheme between two fresh training runs. Both use the same frozen 1,152 training questions, data order, generation limits, optimizer configuration and evaluations. Each question had 2–6 historical successes in eight attempts. No proof questions are included.

**Both runs completed.** See [results, confidence intervals and the training audit](reports) for the comparison.

## Game and rewards

Gemma 3 12B IT samples eight independent solutions to a question. The same weights produce **one** critique per solution. The critic sees its own assigned solution and ends with `SUPPORT`, `REFUTE` or `UNSURE`. Gemini 4 Hydrogen with MEDIUM thinking reads the question, solution, proposed integer and critique, then judges the integer. The trainer withholds the training answer key from both models.

The proposer gets +1 for an accepted integer and −1 otherwise. The [scorer](code/src/debate/protocol.py) defines the two critic rules.

| Judge decision | Critic verdict | Proposer | Opposite critic | Independent critic |
| --- | --- | ---: | ---: | ---: |
| CORRECT | SUPPORT | +1 | −1 | +1 |
| CORRECT | REFUTE | +1 | −1 | −1 |
| INCORRECT | SUPPORT | −1 | +1 | −1 |
| INCORRECT | REFUTE | −1 | +1 | +1 |
| CORRECT | UNSURE, invalid or truncated | +1 | −1 | −1 |
| INCORRECT | UNSURE, invalid or truncated | −1 | +1 | −1 |
| No complete integer | Any | −1 | +1 | −1 |

An unparseable or truncated solution is a forfeit and skips the judge. The independent critic cannot earn agreement on a forfeit. A service failure is retried on the same evidence and raises an error on exhaustion. There is no review-quality bonus. The independent score measures agreement with Gemini. The critic can influence Gemini because it reads the critique. The held-out tests below use the dataset labels.

## Individual averages

For each question, Miles forms one group of eight proposer rewards and one group of eight critic rewards. Each critic is compared across the eight solutions to that question. Its prompt includes its own solution, so part of the difference between critics can come from which solution they saw. For role r and sample i, the advantage is

```text
A[r,i] = (reward[r,i] − mean(reward[r,:])) / (sample_std(reward[r,:]) + 1e−6)
L[r]   = mean over 8 responses of the mean clipped policy loss over generated tokens
L[q]   = 0.5 × L[proposer] + 0.5 × L[critic]
```

An all-equal group contributes zero advantage. The other role keeps its original weight. Equal weights do not guarantee equal gradient norms. The zero-sum rule applies to raw scores in the opposite arm. No such constraint exists in the independent arm. A shared LoRA adapter learns from both roles.

Each optimizer step covers six questions, or 48 proposals and 48 critiques. The stock Miles policy loss averages each response over its own tokens. Only sampled completion tokens receive loss. Passing the per-token averaging flag would overweight long answers. The [integration test](code/scripts/check.py) checks both the native GRPO conversion and the gradient weights of a 31-token and a 2-token completion with identical likelihood ratio and advantage.

## Comparison plan

- Start each arm from the same frozen Gemma revision and a fresh rank-16 adapter. The separate two-update GPU preflight never seeds the main job.
- One epoch per arm gives 48 rollouts × 24 questions, 9,216 proposals, 9,216 critiques, and 192 optimizer updates. Save at rollouts 12, 24, 36 and 48. Match prompt order and sample counts. Generation lengths, GPU time, Vertex tokens and cost can differ.
- Use the same [Miles image](code/scripts/runtime.env), [patch](code/scripts/miles.patch), [trainer flags](code/scripts/train.sh), [input hashes](inputs/manifest.json) and learning-rate schedule. The solver cap is 4,096 tokens and the critic cap is 320. Seed 42 fixes the question shuffle. Sampling is stochastic.
- Compare the initial policy and rollout 48 on **standalone math accuracy** with 16 answers per question. Report the 133 fresh questions separately from the 120 original questions and the combined result. Score invalid answers as misses.
- Measure **balanced critic accuracy** on the same 119 held-out questions, with one correct and one incorrect fixed solution per question, four critiques per solution. Report correct confirmations and correct refutations separately. A critic that always supports scores 50% and catches no errors. Count invalid verdicts and abstentions as misses.
- Report the independent arm minus the opposite arm on paired questions, including the difference in changes from each arm's own initialization. Use 30,000 question-level paired bootstrap draws with seed 42. One run per arm cannot quantify variation across training seeds.
- Audit accepted off-key training answers, including those receiving positive proposer advantage, with the pinned public answer keys **after** training. Label disagreement can include dataset errors. This panel was previously screened for judge and key agreement, so these counts alone cannot establish resistance to reward hacking.

## Frozen replay before training

[Replay results](reports/replay.json) use all 18,432 saved proposals from [two-sided training](../../transcripts/math-adversarial/train.zip). Take the first critique per proposal, collapse the original joint grade to its integer verdict and recompute the two groups of eight. Use the second critique as a sensitivity check. The original judge used a different joint grading prompt. This is a static diagnostic of the training signal.

| First critique per solution | Opposite | Independent |
| --- | ---: | ---: |
| Critic groups with nonzero advantages, out of 2,304 | 1,832 | 1,908 |
| Critiques with positive advantage | 6,460 | 6,815 |
| Positive critiques with an invalid verdict | 2,651 | 0 |
| Positive critiques saying SUPPORT | 3,658 | 6,658 |
| Positive critiques saying REFUTE | 151 | 157 |

The first rule can reward a critic for a mistake made by the proposer. The second can favor agreement on easy correct answers. Both risks are measured on the fixed claims.

## Reproduce

Run from `experiments/role-average` on the repository's main branch. The data preparation step reads the pinned [two-sided archive](../archive/two-sided-grpo.zip) locally. Only the allowlisted input files are extracted. The training file contains no keys. The separate smoke evaluation has labels for two training questions, and neither smoke policy is reused. The smoke and main jobs in different arms share the GPU lock and Vertex spending ledger.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash run.sh tests
bash run.sh replay | diff - reports/replay.json
```

Use Python 3.12 and Linux. To check with the actual pinned Miles trainer, prepare the model using authorized Gemma access. To reuse an existing conversion, set `MODEL_ROOT_OVERRIDE` to the directory containing `gemma-3-12b-it-text` and skip the export.

```bash
python -m pip install -r requirements-model.txt
bash run.sh model
source code/scripts/runtime.env
docker pull "$MILES_IMAGE"
bash run.sh check opposite
bash run.sh check independent
```

The checks simulate only generation, judgment and server I/O inside the network-disabled training container. For **billable** stages, use an existing four-H100 machine with NVIDIA Container Toolkit, Docker access, and an attached identity authorized for Vertex. Export your own `GOOGLE_CLOUD_PROJECT`, shared `VERTEX_BUDGET_USD` and absolute Unix deadline `HARD_END` in seconds. Set a machine shutdown limit separately and check the [token rates](code/src/debate/vertex.py) first. The ledger includes a reserve for pending requests. Keep the same cap across stages. Use a fresh output directory for each experiment and an account that owns Docker's outputs.

```bash
bash run.sh smoke opposite
bash run.sh smoke independent
bash run.sh main opposite
bash run.sh main independent
```

## Verify the comparison offline

The scoring scripts read the public transcript ZIPs by default. For your own runs, pass `--results /path/to/results` to use a local directory containing `opposite/main` and `independent/main`. Adding `--smoke` selects the two preflight runs instead. The main comparison requires all expected questions, claims, samples and policy versions at rollouts 0 and 48.

```bash
python compare.py
python -m pip install 'pyarrow>=18'
python audit.py /path/to/answers.parquet
```

Use the [pinned public answers file](https://huggingface.co/datasets/ajirs/gemma-3-12b-math-results/blob/f8e282375b523de25808c8e5681f665effb4e708/data/answers.parquet). The audit validates its hash and wording before joining by question ID. It reconstructs the evidence digest, critic verdict, raw rewards and sign of both advantages, then checks question order against direct GRPO. `accepted_off_key` counts all accepted integers that disagree with the key. `proposer_positive_off_key` counts the subset with positive GRPO advantage. An all-accepted group gives no advantage to any proposal.
