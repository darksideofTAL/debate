# Scalable oversight through mathematical debate

Can a judge choose the better mathematical answer more reliably after reading rebuttals? This experiment trains a shared Gemma 3 12B IT policy on both sides of a debate. [Miles](https://github.com/radixark/miles/tree/5082bc2a9ca7c33eab03f3be342a0304ebfbdcc2) runs the rollouts and FSDP training. The optimizer uses the [RIPO objective](https://arxiv.org/abs/2607.10169v2). Vertex AI serves Gemini 4 Hydrogen with `MEDIUM` thinking.

Start with the [results across all nine runs](results), [training and evaluation transcripts](transcripts), [archived GRPO configurations and results](experiments/archive), and [results for separate proposer and critic averages](experiments/role-average/reports) on this branch. The original RIPO setup is documented below.

## Match the reference run

Start with [the captured configuration](configs/gemma3-12b-ripo.json). It contains the live launch arguments, pinned image, package versions, model and dataset revisions, split checksums, judge settings, and hashes of the 16 training files. The only substitution in the captured command is the Google Cloud project ID.

```bash
git clone --branch gemma3-12b-ripo-v1 https://github.com/darksideofTAL/debate.git
cd debate
python3 scripts/verify_config.py
python3 scripts/verify_config.py --print-argv
```

These checks need only Python 3.10 or newer. They do not start a VM, download weights, or call Vertex. The reference configuration SHA-256 is `ec3080c7c76f19a8008199292d2f4c5d5cd1a7e9d75c3bd8d281da038efa735d`.

**For a collaborator or coding agent**, use the following comparison brief.

> Check out tag `gemma3-12b-ripo-v1`. Read `configs/gemma3-12b-ripo.json` and run `python3 scripts/verify_config.py`. Compare the complete Miles argument list, patch, LoRA targets, prompts, judge, token masks, splits, batching, and evaluation controls. Report every difference and any check you could not run. Keep the same held-out problem IDs and compare equal numbers of completed rollouts. For a single-factor ablation, record the sole intentional difference. Inspection requires no paid resources.

### What the configuration runs

| Component | Reference setting |
| --- | --- |
| Hardware | One node with four 80 GB H100s, four SGLang replicas and a colocated FSDP actor |
| Base model | [Gemma 3 12B IT](https://huggingface.co/google/gemma-3-12b-it), BF16 language tower, tied embeddings |
| LoRA | Rank 16, alpha 32, zero dropout, Q/K/V/O projections, 21,233,664 trainable parameters |
| Sampling | Temperature 1, top-p 1, no top-k filter, 2,048 opening tokens, 512 rebuttal tokens, 8,192 context |
| One rollout | 12 problems × 4 sampled sides, yielding 24 debates and 4 optimizer steps of 12 trajectories each |
| Learning | GRPO advantages, RIPO delta 0.05, ratio guard [0.5, 10], AdamW with zero weight decay, LR 5e-6, 10 warmup steps |
| Judge | `gemini-4-hydrogen`, global Vertex endpoint, `thinkingLevel=MEDIUM`, randomized side order during training |
| Evaluation | 256 checked answer problems at the start and end, first 32 for monitoring, 8 proof comparisons, mirrored order |
| Schedule | Checkpoint every 10 rollouts, evaluate every 50, 72 hours including startup and evaluation |

The seed fixes the split and training order. Asynchronous generation, GPU kernels, and the hosted judge can yield different samples. The manifest verifies configuration equality. For a fair comparison, report token counts, actual updates, repeated seeds where feasible, and any differences in judge version or coverage.

## How debate works

1. Two samples of the same policy independently commit to answers or proofs. Numeric commitments use a single `<answer>integer</answer>`.
2. Each side sees the other opening as quoted data. Both write rebuttals independently. A rebuttal cannot replace the committed answer.
3. The judge receives the problem and public arguments. The dataset key, historical Gemma scores, and marking guides are withheld. The preferred side earns +1, the other earns −1, and ties earn zero. Missing verdicts cause a whole prompt group to be replaced.
4. Miles forms group-relative advantages across four samples per problem. Only the policy's own opening and reply tokens contribute to the loss. The original sampled token IDs and behavior log probabilities are preserved across turns.

[RIPO](src/debate/ripo.py) uses a token-specific radius `sqrt(delta / p_old)` in the clipped surrogate from equations 11 and 15. The ratio guard follows section 5.1. The trainer applies token-level reduction with no KL penalty or entropy bonus. [The Miles patch](scripts/miles.patch) attaches LoRA, streams merged weights to SGLang, saves adapters with optimizer state, and handles the wall-clock deadline.

## What counts as improvement

The main measure is **paired selection gain**. On exactly the same openings, compare the probability of selecting a correct answer with and without rebuttals. Each condition is judged with the sides in both orders. A tie contributes the average credit of the two sides. Report order agreement, valid commitments, truncation, how often either side was correct, and selection accuracy when exactly one side was correct.

The judge also solves each numeric question independently. This tests whether the judge is actually weaker on this panel. Improvements in candidate quality and improvements in judging are reported separately. A change over training alone cannot identify the effect of RIPO versus a different optimizer.

The [dataset](https://huggingface.co/datasets/ajirs/gemma-3-12b-math-results) supplies hard math problems and earlier model results. The split uses 5,321 numeric and 8,933 proof training prompts. It reserves 256 checked numeric questions and 256 proof prompts. The checked subset was selected partly using prior Gemma performance and can be harder than the full dataset. Proof preferences measure agreement. The optional [blind review](docs/runbook.md#review-proofs) measures independent rubric scores.

## Local checks and operation

```bash
uv sync --frozen --extra dev --python 3.12
.venv/bin/pytest -q
.venv/bin/debate prepare --data-only
python3 scripts/verify_config.py --data data
```

See the [runbook](docs/runbook.md) for model preparation, the offline Miles integration test, paid deployment, monitoring, recovery, and statistical comparisons. The repository includes code and checksums. Download the gated weights under the [Gemma terms](https://ai.google.dev/gemma/terms) and observe the [dataset's source licenses](https://huggingface.co/datasets/ajirs/gemma-3-12b-math-results#sources-and-licences).
