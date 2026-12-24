#!/usr/bin/env bash
# Run on an existing Linux machine. No cloud provisioning or changes to IAM.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
root="$PWD"
source code/scripts/runtime.env
export PYTHONPATH="$root/code:$root/code/src"
stage="$1"
arm="${2:-}"
model_root="$(realpath -m "$root/models")"
if [[ -n "${MODEL_ROOT_OVERRIDE:-}" ]];then model_root="$(realpath -m "$MODEL_ROOT_OVERRIDE")";fi
model="$model_root/gemma-3-12b-it-text"
python3 prepare.py
if [[ "$stage" == model ]];then
    python3 - "$model_root" <<'PY'
from debate.model import download, export_text
from pathlib import Path
import sys
root=Path(sys.argv[1])
export_text(download(root),root/"gemma-3-12b-it-text")
PY
    (cd "$model_root";sha256sum --quiet -c "$root/inputs/model.sha256")
    exit 0
fi
if [[ "$stage" == tests ]];then
    exec python3 -m pytest -q tests
fi
if [[ "$stage" == replay ]];then
    exec python3 replay.py
fi
[[ "$arm" == opposite || "$arm" == independent ]] || { echo "Specify opposite or independent" >&2; exit 2; }
(cd "$model_root";sha256sum --quiet -c "$root/inputs/model.sha256")
if [[ "$stage" == check ]];then
    for mode in smoke main;do
        docker run --rm --network none --shm-size=2g \
            -v "$root/code:/work:ro" -v "$model:/model:ro" -v "$root/data:/dataset:ro" \
            -e ARM="$arm" -e MODE="$mode" -e CHECK_ONLY=1 \
            -e GOOGLE_CLOUD_PROJECT=offline-test -e VERTEX_BUDGET_USD=5 -e LEDGER_PATH=/tmp/check.sqlite \
            -e RUN_DIR=/results/main -e RAY_USAGE_STATS_ENABLED=0 \
            --entrypoint /bin/bash "$MILES_IMAGE" /work/scripts/train.sh
    done
    exit 0
fi
[[ "$stage" == smoke || "$stage" == main ]] || { echo 'Unknown stage' >&2;exit 2; }
test -n "$GOOGLE_CLOUD_PROJECT"
test -n "$VERTEX_BUDGET_USD"
[[ "$HARD_END" =~ ^[0-9]+$ && "$HARD_END" -gt $(( $(date +%s) + 2400 )) ]]
mkdir -p results/billing "results/$arm"
exec 9>results/job.lock
flock -n 9
run="$root/results/$arm/$stage"
if [[ "$stage" == main ]];then
    test -e "results/$arm/smoke/sanity-ok"
fi
mkdir "$run"
trap 'rc=$?; echo "$rc" >"$run/exit-status"' EXIT
docker run --rm --gpus all --shm-size=96g \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    -v "$root/code:/work:ro" -v "$model:/model:ro" -v "$root/data:/dataset:ro" \
    -v "$run:/results/$stage" -v "$root/results/billing:/billing" \
    -e GOOGLE_CLOUD_PROJECT -e VERTEX_BUDGET_USD -e LEDGER_PATH=/billing/vertex.sqlite \
    -e JUDGE_CONCURRENCY=96 -e ARM="$arm" -e MODE="$stage" -e RUN_DIR="/results/$stage" \
    -e HARD_END -e RAY_USAGE_STATS_ENABLED=0 -e RAY_DEDUP_LOGS=0 \
    --entrypoint /bin/bash "$MILES_IMAGE" /work/scripts/train.sh 2>&1 | tee "$run/train.log"
step=$(cat "$run/checkpoints/latest_checkpointed_iteration.txt")
[[ "$step" =~ ^[0-9]+$ && "$step" -gt 0 ]]
printf -v iter 'iter_%07d' "$step"
test -s "$run/summary/eval-0000000.jsonl"
test -s "$run/summary/eval-$(printf '%07d' "$step").jsonl"
test -s "$run/verification/summary-0000000.jsonl"
test -s "$run/verification/summary-$(printf '%07d' "$step").jsonl"
mkdir "$run/adapter"
docker run --rm --network none -e PYTHONPATH=/work/src \
    -v "$root/code:/work:ro" -v "$run/checkpoints/$iter:/checkpoint:ro" \
    -v "$run/adapter:/out" --entrypoint python "$MILES_IMAGE" \
    -c 'from pathlib import Path;from debate.lora import export_adapter;export_adapter(Path("/checkpoint"),Path("/out"))'
if [[ "$stage" == smoke ]];then
    python3 code/scripts/verify_smoke.py "$run" "$arm"
    touch "$run/sanity-ok"
elif [[ "$step" != 48 ]];then
    echo "Stopped at $step. The predefined primary checkpoint is unavailable." >&2
    exit 3
fi
