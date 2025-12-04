#!/usr/bin/bash

set -euo pipefail

# ============================================
# CONFIGURATION - Edit these paths as needed
# ============================================

# Checkpoint path (change this to the checkpoint you want to use)
CHECKPOINT_PATH="checkpoints_A_baseline_random_4epoch/2820"

# Tokenizer path
TOKENIZER_PATH="./tokenizer/artifacts"

# Save path for converted HF model
SAVE_PATH="hf_model_interactive"

# ============================================
# Run Interactive Prompting
# ============================================

# If a checkpoint is provided then that checkpoint is used:
if [ -n "${1-}" ]; then
    echo $1
    CHECKPOINT_PATH=$1
fi


echo "=========================================="
echo "Interactive Model Prompting"
echo "=========================================="
echo "Checkpoint: $CHECKPOINT_PATH"
echo "Tokenizer: $TOKENIZER_PATH"
echo "Converting and loading model..."
echo "=========================================="
echo ""

docker run \
    --env-file env.list \
    --gpus all \
    -v ./:/root/raising-an-llm:z \
    -it \
    liunlp:latest \
    torchrun --nproc_per_node=1 nanotron_liunlp/examples/llama/prompt_model.py \
        --checkpoint_path /root/raising-an-llm/$CHECKPOINT_PATH \
        --save_path /root/raising-an-llm/$SAVE_PATH \
        --tokenizer_name /root/raising-an-llm/$TOKENIZER_PATH
