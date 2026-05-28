# Stage 6 — Fine-tuning Qwen2.5-VL on NuRisk

This folder contains the **training orchestration** for `NuRisk-VLM-Agent`. The actual training code lives in the upstream Qwen-VL-Series-Finetune repository; we ship the launcher and DeepSpeed configs only.

## Prerequisites

1. Clone the upstream training code next to this repository:

   ```bash
   git clone https://github.com/2U1/Qwen-VL-Series-Finetune.git ../Qwen-VL-Series-Finetune
   ```

2. Register the NuRisk dataset with the upstream `data_config.json` (in `Qwen-VL-Series-Finetune/qwenvl/data/`) by adding an entry that points at the local copy of `Yuan-avs/Nurisk` (download it with the repo-root `download_dataset.sh`).

3. Install dependencies (PyTorch 2.1+, transformers 4.46+, deepspeed 0.15+, peft, flash-attn). The repo-root `Dockerfile` ships a working environment — see [`../DOCKER_SETUP.md`](../DOCKER_SETUP.md).

## Files

| File | Role |
|---|---|
| `train_risk_analysis.sh` | Master launcher. Calls `Qwen-VL-Series-Finetune/qwenvl/train/train_qwen.py` with the hyperparameters reported in the paper (Qwen2.5-VL-7B, bf16, lr 5e-6, batch 2 × accum 8, 3 epochs, ZeRO-3). |
| `scripts/zero2.json` | DeepSpeed ZeRO-2 config (≥40 GB VRAM/GPU). |
| `scripts/zero3.json` | DeepSpeed ZeRO-3 config (24–32 GB VRAM/GPU — the one `train_risk_analysis.sh` uses by default). |
| `scripts/zero3_offload.json` | ZeRO-3 with CPU offload for tight-VRAM single-GPU runs. |
| `scripts/sft_7b.sh` / `sft_32b.sh` / `sft.sh` | Generic SFT templates from upstream, useful as references for adapting to other model sizes. |

## Run

```bash
# From the repository root, after cloning upstream and registering the dataset
bash training/train_risk_analysis.sh
```

Key paths in the launcher (`train_risk_analysis.sh`) point at `Qwen2.5-VL/qwen-vl-finetune/...` — adjust the `deepspeed=` and `entry_file=` variables at the top of the file to match wherever you cloned the upstream repo.

The resulting checkpoint is what the paper refers to as **NuRisk-VLM-Agent**.

## LoRA / hyper-parameter notes

The paper's two main NuRisk-VLM-Agent variants:

| Variant | LoRA rank | LoRA alpha | Target modules |
|---|---:|---:|---|
| Lora-64 (best) | 64 | 128 | `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Lora-256 (high-capacity) | 256 | 512 | same |

LoRA flags are passed through the upstream `train_qwen.py` (`--use_lora --lora_r 64 --lora_alpha 128 ...`); see the upstream README for the full flag list.
