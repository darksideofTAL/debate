#!/usr/bin/env bash
# Pass the current reader to the node over stdin, without changing the production code.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${VM:?Training VM required}"
: "${ZONE:?Zone required}"
: "${GOOGLE_CLOUD_PROJECT:?Project required}"
gcloud compute ssh "$VM" --zone="$ZONE" --project="$GOOGLE_CLOUD_PROJECT" --quiet \
    --command='cd ~/debate && sudo python3 - runs/main' -- -T < src/debate/status.py
