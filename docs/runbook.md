# Running and comparing a debate experiment

## Inspect the reference

Use the [reference manifest](../configs/gemma3-12b-ripo.json) from tag `gemma3-12b-ripo-v1`. Its `miles.argv` array records the fresh start of the 72-hour run. The trainer runs in the image identified by digest in [runtime.env](../scripts/runtime.env). The bundled [patch](../scripts/miles.patch) modifies Miles' FSDP actor, checkpoint handling, and synchronous training loop. The original Miles code is covered by the [upstream Apache 2.0 license](../third_party/miles/LICENSE).

```bash
python3 scripts/verify_config.py
python3 scripts/verify_config.py --print-argv > /tmp/miles-argv.json
```

For an ablation, retain an untouched checkout and record the diff from this tag. File verification will flag changes to the training code. Compare equal rollout counts with identical prompt groups, token budgets, judge settings, and evaluation IDs. Log a separate equal-wall-time comparison if throughput is part of the question.

## Prepare data and weights

Use Python 3.12 and uv for the local workflow. The CUDA training environment is pinned separately. The model is gated and requires Hugging Face access to `google/gemma-3-12b-it`. Use a standard local Hugging Face login. Allow about 50 GB for the source and the derived language tower, plus space for the Miles container.

```bash
uv sync --frozen --extra dev --python 3.12
.venv/bin/pytest -q
.venv/bin/debate prepare
python3 scripts/verify_config.py --data data --model models/gemma-3-12b-it-text
```

Preparation verifies the two Parquet files and five original weight shards. It filters flagged wrong or ambiguous questions, uses the supplied rewordings and deduplicates prompts. It writes public inputs to `train.jsonl` and `eval.jsonl`. The separate `keys.jsonl` contains the numeric evaluation keys and proof rubrics. Training uses only the public prompts. Keep all three files out of Git.

The language tower is exported in its original precision with its chat template, tokenizer, weight index, and tied output head. Only that derived checkpoint is staged on the GPU host.

### Check Miles locally

With Docker and the prepared inputs, run the full offline compatibility check.

```bash
source scripts/runtime.env
docker pull "$MILES_IMAGE"
scripts/check_container.sh
```

This checks the Miles git revision, patch, actual CLI vector, package versions, real sample conversion, 48 action traces, GRPO rewards, observation masking, RIPO dispatch and backward pass. The container has networking disabled. Generation and judging use stand-ins. Warnings about an absent image processor are expected for a text checkpoint.

## Start a separate paid run

**These commands incur charges.** Use a Google Cloud project with Compute Engine, Vertex AI, A3 Flex-start quota and permission to run `gemini-4-hydrogen` on the global endpoint. The VM uses the project's default Compute Engine service account. It needs Vertex access and permission to upload objects to the selected private bucket. No local access tokens are copied to the VM.

Configure your own unique names. Choose a zone that supports the requested machine. The VM and private bucket should be in the same region.

```bash
export GOOGLE_CLOUD_PROJECT=YOUR_PROJECT
export ZONE=europe-west2-c
export VM=YOUR_UNIQUE_VM_NAME
export DEBATE_BUCKET=gs://YOUR_UNIQUE_PRIVATE_BUCKET
export VERTEX_BUDGET_USD=1550

gcloud storage buckets create "$DEBATE_BUCKET" --project="$GOOGLE_CLOUD_PROJECT" \
  --location=europe-west2 --uniform-bucket-level-access --public-access-prevention
scripts/provision.sh
scripts/stage.sh
scripts/preflight.sh
scripts/launch.sh
scripts/status.sh
```

Provisioning requests an `a3-highgpu-4g` Flex-start VM with a 500 GB persistent boot disk. Flex-start availability varies. Staging installs Docker if needed, pulls the pinned image, and copies the experiment and prepared files. The preflight runs a short training batch, resumes its checkpoint in a fresh container, then tests a full batch and the final save/evaluation path. Preflight and training share a persistent Vertex ledger. The main run starts with fresh LoRA weights.

The launch command starts a single detached systemd job. The initial evaluation uses the untrained policy. The main clock starts before Ray startup, includes evaluation, and survives process restarts. The driver sets aside the last 20 minutes for the final checkpoint and matched evaluation. The last batch, evaluation, export, and archive can shift the actual end time. The VM stops after the job exits. Compute Engine has a separate 74-hour STOP limit measured from provisioning, including setup. Allow enough time for staging and preflight before the 72-hour clock starts.

### Spending and failures

The Vertex ledger reserves each attempt before dispatch and charges reported usage including thought tokens. An uncertain charge stays reserved. The ledger uses assumed global standard rates of $1.50 per million input tokens and $7.50 per million output tokens. Review [Vertex pricing](https://cloud.google.com/model-garden/pricing) and [Flex-start pricing](https://cloud.google.com/products/dws/pricing) before a new deployment. The allowance covers this job's Vertex requests only. GPU runtime, persistent disks, bucket storage, taxes, other workloads, and provider price changes are outside it. Stored artifacts and the stopped VM disk continue to incur storage charges.

The launcher tries up to four process starts against the same absolute deadline, data cursor, optimizer state and budget ledger. A transport failure cannot become a debate reward. Malformed decisions are retried, then affected training groups are replaced. Evaluation records missed questions separately. It fails if fewer than 90% of the panel have usable comparisons. An interrupted panel resumes from its saved rows.

```bash
# Inspect live progress without changing the job.
scripts/status.sh

# Save at the next completed update, or request an early stop with a synchronous save.
gcloud compute ssh "$VM" --zone="$ZONE" --project="$GOOGLE_CLOUD_PROJECT" \
  --command='sudo touch ~/debate/runs/main/save'
# To stop early, use the path ~/debate/runs/main/stop instead.
```

An early stop skips the full final evaluation. If an archive upload fails, the last checkpoint and logs remain on the persistent boot disk. Keep that disk until the required files have been retrieved and verified.

## Retrieve and analyze outputs

After the run, `scripts/fetch.sh main` downloads and checks the archive. It prints the local directory, such as `runs/archive/main-100`. Replace the example step number with the retrieved step. The archive includes a portable PEFT adapter, a distributed checkpoint, transcripts, the solo cache, metrics, and a checksum list.

```bash
scripts/fetch.sh main
RUN=runs/archive/main-100
.venv/bin/debate report "$RUN"
.venv/bin/debate compare "$RUN/eval/0000000.jsonl" "$RUN/eval/0000100.jsonl"
```

The comparison joins numeric examples by ID. It reports random-side, best-available, openings-only and debate accuracy, as well as the change in the paired rebuttal effect. Percentile intervals bootstrap questions with 5,000 resamples. Constant samples have no bootstrap interval. A small monitoring panel can have very few pairs with exactly one correct answer. Use the two full panels for the main comparison.

To load the portable adapter, pass the same language tower explicitly.

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained("models/gemma-3-12b-it-text", dtype="auto")
policy = PeftModel.from_pretrained(base, "runs/archive/main-100/adapter").eval()
```

To re-export independently, extract the trusted `latest-checkpoint.tar` and run `debate export PATH/TO/checkpoints PATH/TO/adapter`. This follows the committed Miles iteration marker. It ignores a higher-numbered directory that may still be incomplete.

### Review proofs

The packet shuffles individual opening proofs and includes the corresponding reference and marking guide. The judge's decisions, opponent, rebuttals and policy labels are hidden. The reference proofs and rubrics are model-generated, so reviewers should flag questionable references.

```bash
.venv/bin/debate review "$RUN/eval/0000100.jsonl" "$RUN/review.jsonl"
# Have an independent reviewer assign 0–7 integer points in each score field.
.venv/bin/debate score "$RUN/eval/0000100.jsonl" "$RUN/review.jsonl"
```

The score command checks the identity and text of every graded opening. It reports selected points for random choice, openings only, full debate, and the better of the two proofs. Keep unfinished packets unscored.
