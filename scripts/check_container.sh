#!/usr/bin/env bash
# No GPU, network access, external judge calls, or billable operations inside this check.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/runtime.env
docker run --network none --rm --shm-size=2g \
    -v "$PWD:/work:ro" -v "$(realpath models/gemma-3-12b-it-text):/model:ro" \
    -v "$PWD/data:/dataset:ro" -e CHECK_ONLY=1 -e GOOGLE_CLOUD_PROJECT=local-test \
    -e RUN_DIR=/results/main -e LEDGER_PATH=/results/vertex.sqlite -e RAY_USAGE_STATS_ENABLED=0 \
    -e HOURS=72 -e FINAL_EVAL_SECONDS=1200 -e VERTEX_BUDGET_USD=1550 \
    --entrypoint /bin/bash "$MILES_IMAGE" /work/scripts/train.sh --debate-audit-answers 256
