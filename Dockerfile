# Qwen2-VL Fine-tuning Docker Image
# Based on NVIDIA CUDA + PyTorch official image

FROM nvidia/cuda:12.1.0-cudnn8-devel-ubuntu22.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    wget \
    vim \
    python3.10 \
    python3-pip \
    python3.10-dev \
    build-essential \
    ninja-build \
    && rm -rf /var/lib/apt/lists/*

# Set python3.10 as default
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1
RUN update-alternatives --install /usr/bin/pip pip /usr/bin/pip3 1

# Upgrade pip
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# Install PyTorch with CUDA 12.1 support
RUN pip install --no-cache-dir \
    torch==2.1.2 \
    torchvision==0.16.2 \
    torchaudio==2.1.2 \
    --index-url https://download.pytorch.org/whl/cu121

# Install core dependencies
RUN pip install --no-cache-dir \
    transformers==4.46.0 \
    accelerate==0.34.2 \
    peft==0.13.2 \
    datasets==3.0.1 \
    deepspeed==0.15.1 \
    wandb \
    ninja \
    packaging

# Install Flash Attention 2 (compiled for CUDA 12.1)
RUN pip install --no-cache-dir flash-attn==2.6.3 --no-build-isolation

# Install additional ML libraries
RUN pip install --no-cache-dir \
    einops \
    timm \
    scipy \
    scikit-learn \
    pillow \
    opencv-python-headless \
    matplotlib \
    tensorboard

# Install efficient optimizers
RUN pip install --no-cache-dir \
    bitsandbytes==0.44.1 \
    triton

# Install Qwen-specific dependencies
RUN pip install --no-cache-dir \
    qwen-vl-utils \
    tiktoken

# Set working directory
WORKDIR /workspace

# Create directories for data and output
RUN mkdir -p /workspace/data /workspace/output /workspace/checkpoints

# Copy the fine-tuning code (will be mounted as volume in practice)
# COPY Qwen2-VL-Finetune /workspace/Qwen2-VL-Finetune

# Set default command
CMD ["/bin/bash"]





