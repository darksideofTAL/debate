#!/usr/bin/env bash
# Copy just the experiment and the derived language tower. Nothing in the local HF cache is mounted.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/runtime.env
: "${VM:?Choose the dedicated training VM}"
: "${ZONE:?Set ZONE}"
: "${GOOGLE_CLOUD_PROJECT:?Set the project}"
flags=(--zone="$ZONE" --project="$GOOGLE_CLOUD_PROJECT" --quiet)
remote() { gcloud compute ssh "$VM" "${flags[@]}" --command="$1"; }
remote 'set -e; mkdir -p ~/debate/{code,data,runs}; chmod 700 ~/debate; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; if ! command -v docker >/dev/null; then
  sudo apt-get -o DPkg::Lock::Timeout=120 update -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=120 install -y -qq docker.io
  sudo nvidia-ctk runtime configure --runtime=docker
  sudo systemctl restart docker
fi
sudo docker info --format="{{.ServerVersion}}"'
remote "sudo docker pull $MILES_IMAGE" &
pull_pid=$!
tar -cf - scripts src/debate/*.py pyproject.toml | gcloud compute ssh "$VM" "${flags[@]}" --command='tar -xf - -C ~/debate/code' -- -T
gcloud compute scp "${flags[@]}" data/{train,eval,keys}.jsonl data/manifest.json "$VM:~/debate/data/"
gcloud compute scp "${flags[@]}" --recurse "$(realpath models/gemma-3-12b-it-text)" "$VM:~/debate/"
wait "$pull_pid"
remote "sudo docker run --rm --gpus all --entrypoint nvidia-smi $MILES_IMAGE -L"
