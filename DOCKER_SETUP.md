# Docker Setup for Qwen2-VL Fine-tuning

This Docker setup allows you to run fine-tuning on any workstation with only **NVIDIA drivers** installed.

## Prerequisites on Host Workstation

### 1. NVIDIA GPU Drivers
```bash
# Check if drivers are installed
nvidia-smi

# Should show your GPU and driver version (e.g., 525.x or newer)
```

### 2. Docker and NVIDIA Container Toolkit
```bash
# Install Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh
sudo usermod -aG docker $USER
# Log out and log back in

# Install NVIDIA Container Toolkit
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
    sudo tee /etc/apt/sources.list.d/nvidia-docker.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker

# Test GPU access in Docker
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
```

## Quick Start

### Method 1: Using docker-compose (Recommended)
```bash
# Clone your repository
git clone https://github.com/yuangao-tum/finetuning.git
cd finetuning

# Transfer your dataset (if not using HuggingFace)
# rsync ... (as before)

# Build and start container
docker-compose up -d

# Enter the container
docker exec -it qwen-finetune bash

# Inside container, run training
cd /workspace/Qwen2-VL-Finetune
bash scripts/finetune_risk_analysis_improved.sh
```

### Method 2: Using build script
```bash
cd finetuning

# Build image and run container
bash docker-run.sh

# Inside container, run training
cd Qwen2-VL-Finetune
bash scripts/finetune_risk_analysis_improved.sh
```

### Method 3: Manual Docker commands
```bash
# Build image
docker build -t qwen-finetune:latest .

# Run container
docker run -it --rm --gpus all --shm-size=32g \
    -v $(pwd):/workspace \
    qwen-finetune:latest bash

# Inside container, run training
cd Qwen2-VL-Finetune
bash scripts/finetune_risk_analysis_improved.sh
```

## What's Included in the Container

✅ **CUDA 12.1** with cuDNN 8
✅ **PyTorch 2.1.2** with CUDA support
✅ **Flash Attention 2.6.3** (pre-compiled)
✅ **DeepSpeed 0.15.1**
✅ **Transformers, PEFT, Accelerate** (all latest compatible versions)
✅ **BitsAndBytes** for 8-bit optimization
✅ **All dependencies** from your conda environment

## Advantages

1. **Portability**: Same container works on any GPU workstation
2. **No conda needed**: Everything is in the container
3. **No CUDA installation**: Host only needs NVIDIA drivers
4. **Reproducibility**: Exact same environment everywhere
5. **Isolation**: No conflicts with host system

## Resource Configuration

- **Shared memory**: 32GB (adjust in docker-compose.yml if needed)
- **GPU access**: All available GPUs (change `CUDA_VISIBLE_DEVICES` to select specific GPUs)
- **Persistent volumes**: Output and checkpoints are saved to host

## Updating the Container

If you need to add new packages:

```bash
# Edit Dockerfile, then rebuild
docker build -t qwen-finetune:latest .

# Or install inside running container (temporary)
docker exec -it qwen-finetune pip install package-name
```

## Troubleshooting

### GPU not accessible
```bash
# Check nvidia-docker is working
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi

# Check NVIDIA Container Toolkit
nvidia-ctk --version
```

### Out of memory
```bash
# Increase shared memory in docker-compose.yml
shm_size: '64gb'
```

### Permission issues
```bash
# Run with current user ID
docker run --user $(id -u):$(id -g) ...
```

## Pushing Container to Registry (Optional)

To share the pre-built container:

```bash
# Tag for Docker Hub
docker tag qwen-finetune:latest yourusername/qwen-finetune:latest

# Push to Docker Hub
docker push yourusername/qwen-finetune:latest

# On new workstation, just pull and run
docker pull yourusername/qwen-finetune:latest
docker run -it --gpus all ... yourusername/qwen-finetune:latest
```

## Summary

- **Host needs**: NVIDIA drivers (525+) + Docker + nvidia-container-toolkit
- **Host does NOT need**: CUDA, PyTorch, conda, Python packages
- **Container includes**: Everything needed for training
- **Result**: One-command setup on any new workstation! 🚀





