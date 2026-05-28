#!/bin/bash

# Distributed training configuration
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}
NNODES=${WORLD_SIZE:-1}

# DeepSpeed configuration
deepspeed=Qwen2.5-VL/qwen-vl-finetune/scripts/zero3.json

# Model configuration - Using 7B model for better performance
llm=Qwen/Qwen2.5-VL-7B-Instruct  # 7B model (larger, better performance)

# Training hyperparameters for 7B model - Optimized for RTX 5090 (32GB VRAM)
lr=5e-6                     # Learning rate (increased for better convergence)
batch_size=2                # Batch size per device (increased for RTX 5090)
grad_accum_steps=8          # Gradient accumulation steps (reduced since batch_size increased)
num_epochs=3                # Number of training epochs

# Training entry point
entry_file=Qwen2.5-VL/qwen-vl-finetune/qwenvl/train/train_qwen.py

# Dataset configuration - Use your custom dataset
datasets=risk_analysis_dataset

# Output configuration
run_name="qwen2vl-risk-analysis-finetune"
output_dir=./output_risk_analysis

# Hugging Face Hub configuration
hf_repo_name="qwen2.5-vl-risk-analysis"  # Your HF repo name
hf_org="TUM"                              # Your organization
push_to_hub=true                          # Enable pushing to HF Hub

# Training arguments
args="
    --deepspeed ${deepspeed} \
    --model_name_or_path \"${llm}\" \
    --dataset_use ${datasets} \
    --data_flatten True \
    --tune_mm_vision False \
    --tune_mm_mlp False \
    --tune_mm_llm True \
    --bf16 \
    --output_dir ${output_dir} \
    --num_train_epochs ${num_epochs} \
    --per_device_train_batch_size ${batch_size} \
    --per_device_eval_batch_size $((batch_size*2)) \
    --gradient_accumulation_steps ${grad_accum_steps} \
    --max_pixels 50176 \
    --min_pixels 784 \
    --eval_strategy \"steps\" \
    --eval_steps 500 \
    --save_strategy \"steps\" \
    --save_steps 500 \
    --save_total_limit 2 \
    --learning_rate ${lr} \
    --weight_decay 0 \
    --warmup_ratio 0.03 \
    --max_grad_norm 1 \
    --lr_scheduler_type \"cosine\" \
    --logging_steps 10 \
    --log_level info \
    --logging_first_step True \
    --logging_dir ./logs \
    --model_max_length 8192 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --run_name ${run_name} \
    --report_to wandb \
    --push_to_hub ${push_to_hub} \
    --hub_model_id \"${hf_org}/${hf_repo_name}\" \
    --hub_strategy \"end\" \
    --hub_token \"${HF_TOKEN:-}\" \
    --remove_unused_columns False \
    --ddp_find_unused_parameters False \
    --dataloader_pin_memory True \
    --max_memory_MB 30000 \
    --gradient_checkpointing_kwargs \"use_reentrant=False\""

# Launch training
echo "🚀 Starting Qwen2.5-VL Risk Analysis Finetuning..."
echo "📊 Model: ${llm}"
echo "📁 Dataset: ${datasets}"
echo "📈 Learning Rate: ${lr}"
echo "🎯 Batch Size: ${batch_size} (accumulation: ${grad_accum_steps})"
echo "⏱️  Epochs: ${num_epochs}"
echo "💾 Output: ${output_dir}"
echo "🌐 HF Hub: ${hf_org}/${hf_repo_name}"
echo "📤 Push to Hub: ${push_to_hub}"

torchrun --nproc_per_node=${NPROC_PER_NODE:-1} \
         --master_addr=${MASTER_ADDR} \
         --master_port=${MASTER_PORT} \
         ${entry_file} ${args}
