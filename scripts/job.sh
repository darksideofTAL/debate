#!/usr/bin/env bash
# One bounded batch job on the machine created by provision.sh.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
: "${VM:?Dedicated instance name required}"
: "${GOOGLE_CLOUD_PROJECT:?Project required}"
[[ $(hostname -s) == "$VM" ]]
project=$(curl --fail --silent --show-error --max-time 10 -H 'Metadata-Flavor: Google' \
    http://metadata.google.internal/computeMetadata/v1/project/project-id)
[[ "$project" == "$GOOGLE_CLOUD_PROJECT" ]]
mkdir -p runs/main
exec >> runs/main/job.log 2>&1
exec 8>runs/job.lock
flock -n 8 || { echo "Another job is already running" >&2; exit 1; }
# Allow bounded recovery for transient infrastructure failures. The same data cursor,
# optimizer, deadline and Vertex database are reused on each attempt.
status=1
for attempt in 1 2 3 4; do
    echo "$(date -u --iso-8601=seconds) starting attempt $attempt"
    if bash code/scripts/run_node.sh train; then
        status=0
        break
    fi
    echo "$(date -u --iso-8601=seconds) training process failed on attempt $attempt"
    if [[ -f runs/main/stop ]] || tail -300 runs/main/train.log | grep -E 'BudgetExceeded|already reached its deadline' >/dev/null; then
        break
    fi
    if (( attempt < 4 )); then sleep $((60 * attempt)); fi
done
if [[ -s runs/main/checkpoints/latest_checkpointed_iteration.txt ]]; then
    if bash code/scripts/export.sh main; then
        if [[ -n "${DEBATE_BUCKET:-}" ]]; then
            bash code/scripts/archive.sh main || status=1
        fi
    else
        status=1
    fi
else
    status=1
fi
echo "$(date -u --iso-8601=seconds) job exit status $status"
printf '%s\n' "$status" > runs/main/exit-status
sync
# Only launch.sh opts into poweroff, after verifying the VM label and STOP policy.
if [[ "${POWER_OFF_VM:-}" == "$VM" ]]; then
    sudo systemctl poweroff
fi
exit "$status"
