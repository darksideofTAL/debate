#!/usr/bin/env bash
# Run on the dedicated GPU VM. The persistent disk holds all results and the deadline.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source code/scripts/runtime.env
: "${GOOGLE_CLOUD_PROJECT:?Set GOOGLE_CLOUD_PROJECT}"
: "${VERTEX_BUDGET_USD:?Set the cumulative Vertex budget}"
mode="${1:-train}"
final_seconds=0
case "$mode" in
    smoke|resume)
        name=smoke
        steps=1
        opening=512
        rebuttal=160
        if [[ "$mode" == resume ]]; then
            test -f runs/smoke/checkpoints/latest_checkpointed_iteration.txt
            steps=2
            opening=2048
            rebuttal=512
        fi
        flags=(--num-rollout "$steps" --rollout-batch-size 2 --global-batch-size 4
               --lr-warmup-iters 0 --debate-opening "$opening" --debate-rebuttal "$rebuttal"
               --save-interval 1 --eval-interval 1 --debate-eval-answers 2 --debate-eval-proofs 1
               --skip-eval-before-train)
        ;;
    pilot)
        name=pilot
        # Exercise the deadline, synchronous checkpoint and final evaluation in one full batch.
        HOURS=1
        final_seconds=3599
        flags=(--debate-audit-answers 4 --debate-eval-proofs 1 --skip-eval-before-train)
        ;;
    train)
        name=main
        final_seconds=1200
        flags=(--debate-audit-answers 256)
        if [[ -f runs/main/eval/0000000.jsonl ]]; then
            flags+=(--skip-eval-before-train)
        fi
        ;;
    *) echo "Usage: $0 smoke|resume|pilot|train" >&2; exit 2 ;;
esac
run="$PWD/runs/$name"
mkdir -p "$run"
exec 9>"$run/lock"
flock -n 9 || { echo "Run is already active" >&2; exit 1; }
# All modes share the same database, including the startup tests.
touch "$PWD/runs/vertex.sqlite"
sudo docker run --rm --name debate-miles --gpus all --shm-size=96g \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    --mount type=bind,src="$PWD/code",dst=/work,readonly \
    --mount type=bind,src="$PWD/data",dst=/dataset,readonly \
    --mount type=bind,src="$PWD/gemma-3-12b-it-text",dst=/model,readonly \
    --mount type=bind,src="$PWD/runs",dst=/results \
    -e GOOGLE_CLOUD_PROJECT="$GOOGLE_CLOUD_PROJECT" -e VERTEX_BUDGET_USD="$VERTEX_BUDGET_USD" \
    -e RUN_DIR="/results/$name" -e LEDGER_PATH=/results/vertex.sqlite \
    -e FINAL_EVAL_SECONDS="$final_seconds" -e HOURS="${HOURS:-72}" -e RAY_DEDUP_LOGS=0 -e RAY_USAGE_STATS_ENABLED=0 \
    --entrypoint /bin/bash "$MILES_IMAGE" /work/scripts/train.sh "${flags[@]}" \
    >> "$run/train.log" 2>&1
