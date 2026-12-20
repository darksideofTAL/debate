#!/usr/bin/env bash
# Runs inside a fresh copy of the pinned Miles image.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.env"
cd /root/miles
test "$(git rev-parse HEAD)" = "$MILES_REVISION"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
if ! git apply --reverse --check "$ROOT/scripts/miles.patch" 2>/dev/null; then
    git apply --check "$ROOT/scripts/miles.patch"
    git apply "$ROOT/scripts/miles.patch"
fi

: "${GOOGLE_CLOUD_PROJECT:?Set the Vertex project}"
: "${VERTEX_BUDGET_USD:?Set a cumulative judge budget}"
export RUN_DIR=${RUN_DIR:-/run-data}
MODEL_DIR=${MODEL_DIR:-/model}
DATA_DIR=${DATA_DIR:-/dataset}
mkdir -p "$RUN_DIR"
args=(
    --train-backend fsdp --actor-num-nodes 1 --actor-num-gpus-per-node 4
    --num-gpus-per-node 4 --colocate --hf-checkpoint "$MODEL_DIR"
    --prompt-data "$DATA_DIR/train.jsonl" --input-key prompt --metadata-key metadata
    --rollout-function-path debate.rollout.DebateRollout --rollout-shuffle --rollout-seed 42
    --debate-project "$GOOGLE_CLOUD_PROJECT" --debate-data "$DATA_DIR" --debate-run "$RUN_DIR"
    --debate-vertex-usd "$VERTEX_BUDGET_USD"
    --debate-opening 2048 --debate-rebuttal 512 --debate-context 8192
    --rollout-temperature 1 --rollout-top-p 1 --rollout-top-k -1
    --rollout-batch-size 12 --n-samples-per-prompt 4 --global-batch-size 12
    --num-rollout 100000 --rollout-max-response-len 7168
    --advantage-estimator grpo --use-rollout-logprobs --calculate-per-token-loss
    --loss-type custom_loss --custom-loss-function-path debate.ripo.miles_loss --ripo-delta 0.05
    --kl-coef 0 --entropy-coef 0 --observe-training-entropy --log-probs-chunk-size 256
    --optimizer adam --lr 5e-6 --lr-decay-style constant --weight-decay 0 --clip-grad 1.0
    --lr-warmup-iters 10 --adam-beta1 0.9 --adam-beta2 0.98
    --gradient-checkpointing --attn-implementation flash_attention_3
    --use-dynamic-batch-size --max-tokens-per-gpu 8192 --balance-data
    --update-weight-buffer-size 536870912 --rollout-num-gpus-per-engine 1
    --sglang-context-length 8192 --sglang-mem-fraction-static 0.76
    --sglang-attention-backend fa3 --sglang-chunked-prefill-size 4096
    --sglang-decode-log-interval 1000 --sglang-router-policy round_robin
    --eval-interval 50 --eval-prompt-data held_out "$DATA_DIR/eval.jsonl"
    --save "$RUN_DIR/checkpoints" --save-interval 10 --save-trigger-sentinel "$RUN_DIR/save"
    --load "$RUN_DIR/checkpoints"
)
if [[ "${CHECK_ONLY:-0}" == 1 ]]; then
    exec python "$ROOT/scripts/check_miles.py" "${args[@]}" "$@"
fi
DEBATE_STOP_AT="$(python -c 'from debate.runtime import deadline
from pathlib import Path
import sys
print(deadline(Path(sys.argv[1]), float(sys.argv[2])))' "$RUN_DIR" "${HOURS:-72}")"
export DEBATE_STOP_AT
ray start --head --object-store-memory=34359738368 --num-gpus=4 --include-dashboard=false --disable-usage-stats
export RAY_ADDRESS=auto
exec python train.py "${args[@]}" "$@"
