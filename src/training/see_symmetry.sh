#!/usr/bin/bash

set -euo pipefail

# This script assumes you have ran train.sh before to setup up all prerequisites
# Also the model must first be in huggingface format

docker run \
    --env-file env.list \
    --gpus all \
    -v ./:/root/raising-an-llm:z \
    liunlp:latest \
    uv pip install --system polars seaborn && python nanotron_liunlp/weight_symmetry.py --HF_model $1