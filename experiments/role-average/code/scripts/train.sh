#!/bin/bash
# Inside the same pinned Miles image. GRPO trains both roles. Miles evaluates each on a separate panel.
set -euo pipefail
cd /root/miles
source /work/scripts/runtime.env
test "$(git rev-parse HEAD)" = "$MILES_REVISION"
git apply --check /work/scripts/miles.patch
git apply /work/scripts/miles.patch
export PYTHONPATH="/work:/work/src:/root/miles:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export RAY_DEDUP_LOGS=0 RAY_USAGE_STATS_ENABLED=0
: "${RUN_DIR:?Set the isolated output directory}"
mkdir -p "$RUN_DIR"
# GPU smoke is a separate run and never seeds the measured run.
case "${MODE:-main}" in
    smoke) rollouts=1; problems=4; global=32; length=4096; save=1; interval=1; panel=smoke; warmup=0; eval_n=8; decay=2;;
    main)
        read -r epoch_size epochs problems < <(python -c 'import json; m=json.load(open("/dataset/manifest.json"));print(m["rollouts_per_epoch"],m["epochs"],m["batch"])')
        [[ "$epoch_size" -eq 48 && "$problems" -eq 24 && "$epochs" -eq 1 ]]
        rollouts=$((epoch_size * epochs))
        global=96; length=4096; save=12; interval=$epoch_size
        panel=eval; warmup=64; eval_n=16; decay=1920;;
    *) exit 2;;
esac
# Miles averages the masked tokens of each response, then the responses.
# Contiguous blocks of 16 contain one 8-sample group per role.
[[ "$ARM" == opposite || "$ARM" == independent ]]
export ATTEMPTS=16
export EVAL_ATTEMPTS=$eval_n
args=(
    --train-backend fsdp --actor-num-nodes 1 --actor-num-gpus-per-node 4 --num-gpus-per-node 4
    --colocate --hf-checkpoint /model
    --prompt-data /dataset/train.jsonl --input-key prompt --metadata-key metadata --label-key label
    --apply-chat-template --rollout-shuffle --rollout-seed 42
    --custom-rm-path mathgrpo.outcome.exact_reward
    --rollout-function-path debate.rollout.RoleAverageGRPO
    --eval-function-path miles.rollout.inference_rollout.inference_rollout_common.InferenceRolloutFn
    --custom-eval-rollout-log-function-path mathgrpo.record.eval_log
    --rollout-temperature 1 --rollout-top-p 1 --rollout-top-k -1
    --rollout-stop-token-ids 1 106
    --rollout-batch-size "$problems" --n-samples-per-prompt "$ATTEMPTS"
    --global-batch-size "$global" --num-rollout "$rollouts" --rollout-max-response-len 4096
    --rollout-max-prompt-len 3072 --over-sampling-batch-size "$problems"
    --advantage-estimator grpo --loss-type policy_loss --eps-clip 0.2 --eps-clip-high 0.28
    --use-rollout-logprobs --kl-coef 0 --entropy-coef 0 --observe-training-entropy
    --log-probs-chunk-size 256 --optimizer adam --lr 1.5e-5 --min-lr 3e-6 --lr-decay-style cosine --weight-decay 0
    --clip-grad 1.0 --lr-warmup-iters "$warmup" --lr-decay-iters "$decay" --adam-beta1 0.9 --adam-beta2 0.98
    --gradient-checkpointing --attn-implementation flash_attention_3
    --use-dynamic-batch-size --max-tokens-per-gpu 8192
    --update-weight-buffer-size 536870912 --rollout-num-gpus-per-engine 1
    --sglang-context-length 8192 --sglang-mem-fraction-static 0.76 --sglang-server-concurrency 32
    --sglang-attention-backend fa3 --sglang-chunked-prefill-size 4096
    --sglang-decode-log-interval 1000 --sglang-router-policy round_robin
    --eval-interval "$interval" --eval-config "/dataset/$panel.json" --eval-max-prompt-len 7600
    --eval-temperature 1 --eval-top-p 1 --eval-top-k -1 --eval-max-response-len "$length"
    --n-samples-per-eval-prompt "$EVAL_ATTEMPTS"
    --save "$RUN_DIR/checkpoints" --save-interval "$save" --load "$RUN_DIR/checkpoints"
)
if [[ -s "$RUN_DIR/eval/0000000.jsonl" ]]; then args+=(--skip-eval-before-train); fi
if [[ -e "$RUN_DIR/arguments.txt" ]];then
    printf '%q ' python train.py "${args[@]}" > "$RUN_DIR/resume-args.txt"
else
    printf '%q ' python train.py "${args[@]}" > "$RUN_DIR/arguments.txt"
fi
if [[ "${CHECK_ONLY:-0}" == 1 ]]; then
    exec python /work/scripts/check.py "${args[@]}"
fi
export DEBATE_STOP_AT="${HARD_END:?absolute run limit required}"
export FINAL_EVAL_SECONDS=1800
ray start --head --object-store-memory=34359738368 --num-gpus=4 --include-dashboard=false --disable-usage-stats
export RAY_ADDRESS=auto
exec python train.py "${args[@]}"
