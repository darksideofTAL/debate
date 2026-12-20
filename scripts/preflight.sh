#!/usr/bin/env bash
# Run the two-step restart test and a production-size batch on the dedicated machine.
set -euo pipefail
: "${GOOGLE_CLOUD_PROJECT:?Project required}"
: "${VM:?Training VM required}"
: "${ZONE:?Zone required}"
: "${VERTEX_BUDGET_USD:?Cumulative Vertex budget required}"
[[ "$GOOGLE_CLOUD_PROJECT" =~ ^[a-z][-a-z0-9]+$ ]]
[[ "$VERTEX_BUDGET_USD" =~ ^[0-9]+([.][0-9]+)?$ ]]
gcloud compute ssh "$VM" --zone="$ZONE" --project="$GOOGLE_CLOUD_PROJECT" --quiet --command="
    set -euo pipefail
    cd ~/debate
    export GOOGLE_CLOUD_PROJECT=$GOOGLE_CLOUD_PROJECT VERTEX_BUDGET_USD=$VERTEX_BUDGET_USD
    for mode in smoke resume pilot; do
        echo \"Starting \$mode\"
        bash code/scripts/run_node.sh \"\$mode\"
    done
    test \"\$(cat runs/smoke/checkpoints/latest_checkpointed_iteration.txt)\" = 2
    test -s runs/pilot/eval/0000001.jsonl
    sudo bash code/scripts/export.sh pilot
    tail -2 runs/pilot/metrics.jsonl
"
