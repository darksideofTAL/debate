#!/usr/bin/env bash
# Run directly on the dedicated node, including while training. Use only a committed DCP step.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
# shellcheck source=scripts/runtime.env
source code/scripts/runtime.env
name=${1:-main}
case "$name" in
    smoke|pilot|main) ;;
    *) echo "Expected smoke, pilot or main" >&2; exit 2 ;;
esac
run="$PWD/runs/$name"
step=$(cat "$run/checkpoints/latest_checkpointed_iteration.txt")
[[ $step =~ ^[0-9]+$ ]]
printf -v checkpoint 'iter_%07d' "$step"
mkdir -p "$run/adapters"
if [[ ! -e "$run/adapters/$checkpoint" ]]; then
    scratch=$(mktemp -d "$run/adapters/.export.XXXXXXXX")
    sudo docker run --rm --network none --entrypoint python \
        -v "$PWD/code:/work:ro" -v "$run/checkpoints/$checkpoint:/checkpoint:ro" \
        -v "$scratch:/output" -e PYTHONPATH=/work/src -e HF_HUB_OFFLINE=1 \
        "$MILES_IMAGE" -m debate.cli export /checkpoint /output
    test -s "$scratch/adapter_model.safetensors"
    test -s "$scratch/adapter_config.json"
    mv -T "$scratch" "$run/adapters/$checkpoint"
fi
ln -sfn "adapters/$checkpoint" "$run/adapter"
echo "Exported $name update $step to $run/adapters/$checkpoint"
