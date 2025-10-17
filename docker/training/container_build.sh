#!/bin/bash

set -euxo pipefail

source /root/.local/bin/env

uv pip install --system --upgrade pip

uv pip install --system datasets transformers datatrove[io] numba wandb wheel psutil setuptools
MAX_JOBS=1 uv pip install --system ninja triton "flash-attn>=2.8.0" --no-build-isolation
