FROM nvidia/cuda:12.4.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV TORCH_CUDA_ARCH_LIST="6.0;6.1;7.0;7.5;8.0;8.6;8.9;9.0"
ENV CUDA_HOME=/usr/local/cuda
ENV PYOPENGL_PLATFORM=egl
ENV HF_HOME=/workspace/models
ENV TRANSFORMERS_CACHE=/workspace/models
ENV MODEL_CACHE_DIR=/workspace/models

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git git-lfs python3.11 python3.11-dev python3-pip wget \
    build-essential libgl1-mesa-glx libglib2.0-0 ninja-build \
    libegl1-mesa-dev libglvnd0 libgl1 libglx0 libegl1 libgles2 \
    cmake curl && rm -rf /var/lib/apt/lists/*

# Set Python 3.11 as default
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 && \
    update-alternatives --set python3 /usr/bin/python3.11 && \
    update-alternatives --install /usr/bin/python python /usr/bin/python3 1

# Upgrade pip and install PyTorch with CUDA support in one layer
RUN python3 -m pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
    torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu124 && \
    pip install --no-cache-dir runpod

WORKDIR /workspace

# Clone Hunyuan3D-2 repository, install dependencies, and cleanup in one layer
RUN git clone https://github.com/Tencent/Hunyuan3D-2.git && \
    cd Hunyuan3D-2 && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir \
        diffusers transformers accelerate safetensors \
        omegaconf einops gradio trimesh pymeshlab huggingface-hub \
        xformers triton && \
    rm -rf /root/.cache/pip && \
    cd /workspace && \
    rm -rf /workspace/Hunyuan3D-2/.git

WORKDIR /workspace/Hunyuan3D-2

# Download ONLY the standard model (optimized for size)
# Other models (mini, mv) can be downloaded at runtime if needed
RUN mkdir -p /workspace/models && \
    python3 -c "from huggingface_hub import snapshot_download; import os; snapshot_download('tencent/Hunyuan3D-2', local_dir='/workspace/models/hunyuan3d-2', local_dir_use_symlinks=False, resume_download=True); print('Model downloaded successfully!')" && \
    rm -rf /root/.cache/huggingface/hub && \
    find /workspace/models -type d -name ".git" -exec rm -rf {} + 2>/dev/null || true

# Copy handler
COPY handler.py /workspace/handler.py

# Create model symlinks and final cleanup
RUN ln -s /workspace/models /workspace/Hunyuan3D-2/models && \
    # Remove Python cache files
    find /workspace -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true && \
    find /workspace -type f -name "*.pyc" -delete && \
    # Remove any remaining caches
    rm -rf /root/.cache/* && \
    rm -rf /tmp/* && \
    # Clean apt cache if any remaining
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

CMD ["python", "-u", "/workspace/handler.py"]
