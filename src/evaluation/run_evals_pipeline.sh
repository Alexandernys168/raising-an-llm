#!/usr/bin/bash

set -euo pipefail

echo "Running checkpoint evaluations using evaluation-pipeline-2025..."

# Load environment variables
set -a
source ./env.list
set +a

# Configuration
CHECKPOINTS_DIR="./checkpoints"
HF_CHECKPOINTS_DIR="./hf_checkpoints"
EVAL_RESULTS_DIR="./eval_results"
TOKENIZER_PATH="./tokenizer/artifacts"
EVAL_PIPELINE_DIR="./evaluation-pipeline-2025"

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

# Process each checkpoint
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

    # Step 1: Convert nanotron checkpoint to HF format
    echo "Converting to HuggingFace format..."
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
                --tokenizer_name /root/raising-an-llm/$TOKENIZER_PATH
        "

    echo "Conversion complete for step $step"

    # Step 2: Run evaluation pipeline
    echo "Running evaluation pipeline..."
    docker run \
        --env-file env.list \
        --gpus all \
        -v ./:/root/raising-an-llm:z \
        liunlp:latest \
        bash -c "
            cd /root/raising-an-llm/$EVAL_PIPELINE_DIR && \
            pip install 'numpy<2' transformers datasets scikit-learn pandas --quiet && \
            python -m evaluation_pipeline.sentence_zero_shot.run \
                --model_path_or_name /root/raising-an-llm/$HF_CHECKPOINTS_DIR/$step \
                --backend causal \
                --task blimp \
                --data_path evaluation_data/fast_eval/blimp_fast \
                --output_dir /root/raising-an-llm/$EVAL_RESULTS_DIR/$step \
                --save_predictions && \
            python -m evaluation_pipeline.sentence_zero_shot.run \
                --model_path_or_name /root/raising-an-llm/$HF_CHECKPOINTS_DIR/$step \
                --backend causal \
                --task ewok \
                --data_path evaluation_data/fast_eval/ewok_fast \
                --output_dir /root/raising-an-llm/$EVAL_RESULTS_DIR/$step \
                --save_predictions
        "

    echo "Completed evaluation for step $step"
done

echo ""
echo "All evaluations complete!"
echo "Results saved to: $EVAL_RESULTS_DIR"
