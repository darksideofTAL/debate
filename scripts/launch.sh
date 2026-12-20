#!/usr/bin/env bash
# Launch a single detached run after the distributed checks.
set -euo pipefail
: "${VM:?Dedicated VM required}"
: "${GOOGLE_CLOUD_PROJECT:?Project required}"
: "${ZONE:?Zone required}"
: "${VERTEX_BUDGET_USD:?Cumulative Vertex spending limit required}"
[[ "$VM" =~ ^[a-z][-a-z0-9]+$ && "$GOOGLE_CLOUD_PROJECT" =~ ^[a-z][-a-z0-9]+$ ]]
[[ "$VERTEX_BUDGET_USD" =~ ^[0-9]+([.][0-9]+)?$ ]]
DEBATE_BUCKET=${DEBATE_BUCKET:-}
if [[ -n "$DEBATE_BUCKET" ]]; then
    [[ "$DEBATE_BUCKET" =~ ^gs://[a-z0-9][-a-z0-9.]+$ ]]
    [[ "$(gcloud storage buckets describe "$DEBATE_BUCKET" --project="$GOOGLE_CLOUD_PROJECT" \
        --format='value(public_access_prevention)')" == enforced ]]
fi
flags=(--zone="$ZONE" --project="$GOOGLE_CLOUD_PROJECT" --quiet)
gcloud compute instances describe "$VM" "${flags[@]}" --format=json | python3 -c '
import sys, json
vm = json.load(sys.stdin)
s = vm["scheduling"]
if (vm.get("labels", {}).get("workload") != "gemma-debate"
        or vm["status"] != "RUNNING" or s.get("provisioningModel") != "FLEX_START"
        or s.get("instanceTerminationAction") != "STOP"
        or int(s["maxRunDuration"]["seconds"]) > 74 * 3600):
    raise SystemExit("Expected a dedicated running Flex-start VM with a bounded STOP policy")
'
gcloud compute ssh "$VM" "${flags[@]}" --command="
    set -eu
    cd ~/debate
    test ! -f runs/main/exit-status
    if sudo docker inspect debate-miles >/dev/null 2>&1; then echo \"Training container already active\" >&2; exit 1; fi
    sudo systemd-run --collect --unit=debate-main --property=WorkingDirectory=\"\$PWD\" \\
        --setenv=DEBATE_BUCKET=$DEBATE_BUCKET \\
        --setenv=VM=$VM --setenv=POWER_OFF_VM=$VM \\
        --setenv=GOOGLE_CLOUD_PROJECT=$GOOGLE_CLOUD_PROJECT \\
        --setenv=VERTEX_BUDGET_USD=$VERTEX_BUDGET_USD \\
        /bin/bash \"\$PWD/code/scripts/job.sh\"
"
