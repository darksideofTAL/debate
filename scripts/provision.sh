#!/usr/bin/env bash
# One standalone Flex-start VM. The hard limit allows two hours for setup, tests and teardown.
set -euo pipefail
: "${GOOGLE_CLOUD_PROJECT:?Set your GCP project}"
: "${ZONE:?Choose a zone with A3 High capacity}"
: "${VM:?Choose a unique VM name}"
if [[ -n "$(gcloud compute instances list --project="$GOOGLE_CLOUD_PROJECT" --filter="name=$VM" --format='value(name)')" ]]; then
    echo "A VM called $VM already exists. Inspect it before requesting another." >&2
    exit 1
fi
gcloud compute instances create "$VM" \
    --project="$GOOGLE_CLOUD_PROJECT" --zone="$ZONE" --machine-type=a3-highgpu-4g \
    --image-project=deeplearning-platform-release --image=common-cu129-ubuntu-2204-nvidia-580-v20261215 \
    --network-interface=network=default,nic-type=GVNIC --scopes=cloud-platform \
    --boot-disk-size=500GB --boot-disk-type=pd-balanced --boot-disk-auto-delete \
    --metadata=block-project-ssh-keys=TRUE --labels=workload=gemma-debate,trainer=miles \
    --provisioning-model=FLEX_START --request-valid-for-duration=10m --max-run-duration=74h \
    --instance-termination-action=STOP --discard-local-ssds-at-termination-timestamp=true \
    --maintenance-policy=TERMINATE --no-restart-on-failure
