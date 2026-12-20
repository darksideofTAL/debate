#!/usr/bin/env bash
# Download and validate the output even when the VM has already stopped.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${DEBATE_BUCKET:?Results bucket required}"
: "${GOOGLE_CLOUD_PROJECT:?Project required}"
name=${1:-main}
case "$name" in
    smoke|pilot|main) ;;
    *) echo "Expected smoke, pilot or main" >&2; exit 2 ;;
esac
mkdir -p runs/archive
scratch=$(mktemp -d runs/archive/.download.XXXXXXXX)
gcloud storage cp --recursive --project="$GOOGLE_CLOUD_PROJECT" "$DEBATE_BUCKET/$name" "$scratch/"
(
    cd "$scratch/$name"
    test -s step.json
    sha256sum --check SHA256SUMS
    tar --no-same-owner -xzf observations.tar.gz
)
step=$(python3 -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["iteration"]))' "$scratch/$name/step.json")
dest="runs/archive/$name-$step"
if [[ -e "$dest" ]]; then
    dest="$scratch/$name"
else
    mv -T "$scratch/$name" "$dest"
    rmdir "$scratch"
fi
echo "Verified $dest"
