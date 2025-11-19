#!/usr/bin/bash

set -euo pipefail

echo "Running checkpoint evaluations..."

# Load environment variables
set -a
source ./env.list
set +a

# Configuration
CHECKPOINTS_DIR="./checkpoints"
EVAL_RESULTS_DIR="./eval_results"
NANOTRON_DIR="./nanotron_liunlp"

# Tasks to evaluate
TASKS="custom|hellaswag_cf|0|1,custom|winogrande_cf|0|1,custom|piqa_cf|0|1,custom|arc_cf:easy|0|1,custom|arc_cf:challenge|0|1"

# Create eval config
mkdir -p "$EVAL_RESULTS_DIR"

cat > "$EVAL_RESULTS_DIR/eval_config.yaml" << 'EOF'
parallelism:
  dp: 1
  pp: 1
  tp: 1
batch_size: 16
generation:
  sampler: greedy
  temperature: 0.0
  top_k: 0
  top_p: 1.0
  n_samples: 1
  seed: 42
  use_cache: true
tasks:
  tasks: "custom|hellaswag_cf|0|1,custom|winogrande_cf|0|1,custom|piqa_cf|0|1,custom|arc_cf:easy|0|1,custom|arc_cf:challenge|0|1"
  custom_tasks: null
  max_samples: null
  dataset_loading_processes: 8
  multichoice_continuations_start_space: null
  pairwise_tokenization: false
logging:
  local_output_path: /root/raising-an-llm/eval_results
  save_details: true
  push_results_to_hub: false
  push_details_to_hub: false
  push_results_to_tensorboard: false
EOF

echo "Created eval config at $EVAL_RESULTS_DIR/eval_config.yaml"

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
    echo "Evaluating checkpoint at step $step"
    echo "=========================================="

    # Create output directory for this checkpoint
    mkdir -p "$EVAL_RESULTS_DIR/$step"

    # Run evaluation in docker
    docker run \
        --env-file env.list \
        --gpus all \
        -v ./:/root/raising-an-llm:z \
        liunlp:latest \
        bash -c "apt-get update -qq && apt-get install -y -qq git > /dev/null && \
            pip install 'lighteval[nanotron]==0.5.0' --quiet && \
            cd /root/raising-an-llm/nanotron_liunlp && \
            CUDA_DEVICE_MAX_CONNECTIONS=1 torchrun \
            --nproc_per_node=1 \
            run_evals.py \
            --checkpoint-config-path /root/raising-an-llm/$config_file \
            --lighteval-override /root/raising-an-llm/eval_results/eval_config.yaml"

    echo "Completed evaluation for step $step"
done

echo ""
echo "All evaluations complete!"
echo "Results saved to: $EVAL_RESULTS_DIR"
