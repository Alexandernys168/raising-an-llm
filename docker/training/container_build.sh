#!/bin/bash

set -euxo pipefail

source /root/.local/bin/env

uv venv nanotron --python 3.11
source nanotron/bin/activate
uv pip install --upgrade pip

uv pip install torch --index-url https://download.pytorch.org/whl/cu129

uv pip install datasets transformers datatrove[io] numba wandb wheel psutil setuptools
uv pip install ninja triton "flash-attn>=2.8.0" --no-build-isolation
