#!/bin/bash

# Quick start script to run fine-tuning in Docker

# Build the Docker image (only needed once)
echo "Building Docker image..."
docker build -t qwen-finetune:latest .

# Run the container
echo "Starting container..."
docker run -it --rm \
    --gpus all \
    --shm-size=32g \
    --name qwen-finetune \
    -v $(pwd)/Qwen2-VL-Finetune:/workspace/Qwen2-VL-Finetune \
    -v $(pwd)/qwen_finetune_888_cleaned_splits:/workspace/qwen_finetune_888_cleaned_splits \
    -v $(pwd)/downloaded_qwen_dataset:/workspace/downloaded_qwen_dataset \
    -v $(pwd)/qwen_finetune_888_cleaned_splits_with_ego_dims:/workspace/qwen_finetune_888_cleaned_splits_with_ego_dims \
    -v $(pwd)/output:/workspace/output \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -e CUDA_VISIBLE_DEVICES=0 \
    -e WANDB_PROJECT=qwen-risk-analysis \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    qwen-finetune:latest \
    /bin/bash





