#!/usr/bin/bash

set -euo pipefail

echo "Running checkpoint evaluations (HF conversion approach)..."

# Load environment variables
set -a
source ./env.list
set +a

# Configuration
CHECKPOINTS_DIR="./checkpoints"
EVAL_RESULTS_DIR="./eval_results"
HF_CHECKPOINTS_DIR="./hf_checkpoints"
TOKENIZER_PATH="./tokenizer/artifacts"

# Tasks to evaluate (lm-eval-harness format)
TASKS="hellaswag,winogrande,piqa,arc_easy,arc_challenge"

# Create directories
mkdir -p "$EVAL_RESULTS_DIR"
mkdir -p "$HF_CHECKPOINTS_DIR"

# Find all checkpoints
echo "Finding checkpoints..."
CHECKPOINTS=$(ls -d "$CHECKPOINTS_DIR"/*/ 2>/dev/null | sort -t'/' -k3 -n)

if [ -z "$CHECKPOINTS" ]; then
    echo "No checkpoints found in $CHECKPOINTS_DIR"
    exit 1
fi

echo "Found checkpoints:"
for ckpt in $CHECKPOINTS; do
    step=$(basename "$ckpt")
    echo "  - Step $step"
done

# Run evaluations in docker
for ckpt in $CHECKPOINTS; do
    step=$(basename "$ckpt")
    config_file="$ckpt/config.yaml"

    if [ ! -f "$config_file" ]; then
        echo "Skipping $step - no config.yaml found"
        continue
    fi

    echo ""
    echo "=========================================="
    echo "Processing checkpoint at step $step"
    echo "=========================================="

    # Create output directories
    mkdir -p "$EVAL_RESULTS_DIR/$step"
    mkdir -p "$HF_CHECKPOINTS_DIR/$step"

    # Run conversion and evaluation in docker
    docker run \
        --env-file env.list \
        --gpus all \
        -v ./:/root/raising-an-llm:z \
        liunlp:latest \
        bash -c "
            cd /root/raising-an-llm/nanotron_liunlp/examples/llama && \
            torchrun --nproc_per_node=1 convert_nanotron_to_hf.py \
                --checkpoint_path /root/raising-an-llm/$ckpt \
                --save_path /root/raising-an-llm/$HF_CHECKPOINTS_DIR/$step \
                --tokenizer_name /root/raising-an-llm/$TOKENIZER_PATH && \
            pip install lm-eval --quiet && \
            lm_eval --model hf \
                --model_args pretrained=/root/raising-an-llm/$HF_CHECKPOINTS_DIR/$step,trust_remote_code=True \
                --tasks $TASKS \
                --batch_size 16 \
                --output_path /root/raising-an-llm/$EVAL_RESULTS_DIR/$step \
                --log_samples
        "

    echo "Completed evaluation for step $step"
done

echo ""
echo "All evaluations complete!"
echo "Results saved to: $EVAL_RESULTS_DIR"
