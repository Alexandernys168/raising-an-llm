#!/usr/bin/bash

set -euo pipefail

# This script assumes you have ran train.sh before to setup up all prerequisites

docker run \
    --env-file env.list \
    --gpus all \
    -v ./:/root/raising-an-llm:z \
    liunlp:latest \
    torchrun --nproc_per_node=1 nanotron_liunlp/examples/llama/prompt_model.py --checkpoint_path $1 --prompt "$2" --tokenizer_name ./tokenizer/artifacts