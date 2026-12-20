#!/usr/bin/env bash
# Run on the GCE host with access to the container-owned output files.
# Upload only this run's outputs. Never copy the model cache or credential files.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
: "${DEBATE_BUCKET:?Private results bucket required}"
: "${GOOGLE_CLOUD_PROJECT:?Project required}"
name=${1:-main}
case "$name" in
    smoke|pilot|main) ;;
    *) echo "Expected smoke, pilot or main" >&2; exit 2 ;;
esac
run="$PWD/runs/$name"
dest="$DEBATE_BUCKET/$name"
export CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED=false
cd "$run"
step=$(cat checkpoints/latest_checkpointed_iteration.txt)
[[ $step =~ ^[0-9]+$ ]]
printf -v checkpoint 'iter_%07d' "$step"
adapter="adapters/$checkpoint"
test -s "$adapter/adapter_model.safetensors"
copy() { gcloud storage cp --quiet --project="$GOOGLE_CLOUD_PROJECT" "$@"; }
copy "$adapter/adapter_config.json" "$adapter/adapter_model.safetensors" "$dest/adapter/"
copy metrics.jsonl deadline.json "$dest/"
# Include the data cursor and RNG for an exact restart from the latest complete update.
index=$((step - 1))
tar -cf latest-checkpoint.tar checkpoints/latest_checkpointed_iteration.txt \
    "checkpoints/$checkpoint" "checkpoints/rollout/$index" "checkpoints/published_weight_version/$index"
copy latest-checkpoint.tar "$dest/"
files=(metrics.jsonl deadline.json)
for part in eval train solo.jsonl missed missed_train; do
    [[ ! -e "$part" ]] || files+=("$part")
done
tar -czf observations.tar.gz "${files[@]}"
copy observations.tar.gz "$dest/"
sha256sum adapter/* latest-checkpoint.tar observations.tar.gz > SHA256SUMS
copy SHA256SUMS "$dest/"
copy "checkpoints/$checkpoint/meta.json" "$dest/step.json"
