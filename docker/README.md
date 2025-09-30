# Docker Configuration

This directory contains Docker configurations for the raising-an-llm project.

## Quick Start

Use the unified `dev_env.sh` script from the project root:

```bash
# Development image (default - lightweight)
./dev_env.sh build        # Build dev image
./dev_env.sh start        # Start interactive dev container

# Training image (CUDA + PyTorch)
./dev_env.sh --training build   # Build training image
./dev_env.sh --training start   # Start training container
./dev_env.sh --training bash    # Access running training container
```

## Images

### `dev/` - Development Container
Lightweight Python environment for development and testing.

**Features:**
- Python 3.11
- PyTorch, Transformers, Datasets, Tokenizers
- Project mounted at `/workspace`
- Optional GPU access

**Use for:**
- Running tokenizer scripts
- Data processing and curriculum creation
- Testing and validation
- General development

### `training/` - Training Container
Production environment with CUDA support for model training.

**Features:**
- Ubuntu 22.04 with CUDA 12.9
- PyTorch with CUDA support
- Flash Attention 2
- uv package manager (fast dependency management)
- Nanotron training framework

**Use for:**
- Full model training with torchrun
- Multi-GPU distributed training
- Production workloads

## GPU Access

Make sure NVIDIA Container Toolkit is installed:
https://docs.docker.com/engine/containers/resource_constraints/#access-an-nvidia-gpu

## Files

- `dev/Dockerfile` - Development image
- `training/Dockerfile` - Production training image
- `training/container_build.sh` - Training dependencies setup
- `training/container_run.sh` - Training container entrypoint
- `README.md` - This file
