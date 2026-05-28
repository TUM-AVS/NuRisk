#!/bin/bash
# Download the NuRisk VQA dataset from the Hugging Face Hub
# Repo: https://huggingface.co/datasets/Yuan-avs/Nurisk
# Total: 60 train parquet shards + 7 validation shards (~250 GB once images are decoded).

set -e

REPO_ID="Yuan-avs/Nurisk"
LOCAL_DIR="${1:-./Nurisk_dataset}"

echo "Downloading ${REPO_ID} into ${LOCAL_DIR}"

if command -v hf &> /dev/null; then
    hf download --repo-type dataset "${REPO_ID}" --local-dir "${LOCAL_DIR}"
elif command -v huggingface-cli &> /dev/null; then
    huggingface-cli download --repo-type dataset "${REPO_ID}" --local-dir "${LOCAL_DIR}"
else
    python - <<EOF
from huggingface_hub import snapshot_download
snapshot_download(repo_id="${REPO_ID}", repo_type="dataset", local_dir="${LOCAL_DIR}")
EOF
fi

echo "Done. Inspect with:"
echo "  python -c \"from datasets import load_dataset; ds = load_dataset('${REPO_ID}'); print(ds)\""
