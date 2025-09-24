#!/bin/bash

set -euxo pipefail

apt update
apt install -y curl wget build-essential python3 python3-pip

wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
dpkg -i cuda-keyring_1.1-1_all.deb

apt update
apt install -y cuda-toolkit nvidia-gds

curl -LsSf https://astral.sh/uv/install.sh | sh
source /root/.local/bin/env

uv venv nanotron --python 3.11
source nanotron/bin/activate
uv pip install --upgrade pip

uv pip install torch --index-url https://download.pytorch.org/whl/cu129

uv pip install datasets transformers datatrove[io] numba wandb wheel psutil
uv pip install ninja triton "flash-attn>=2.8.0" --no-build-isolation
