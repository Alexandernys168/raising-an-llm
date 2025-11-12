#!/bin/bash
#SBATCH -A NAISS2024-5-698
#SBATCH -p alvis
#SBATCH -N 1
#SBATCH --gpus-per-node=A100:1
#SBATCH --gres=ptmpdir:1
#SBATCH -t 0-01:00:00
#SBATCH --constraint=MEM512
#SBATCH --job-name=hypercloning_baseline

set -x -e

echo "START TIME: $(date)"

# SLURM setup
export HOSTNAMES=`scontrol show hostnames "$SLURM_JOB_NODELIST"`
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=6000
export COUNT_NODE=`scontrol show hostnames "$SLURM_JOB_NODELIST" | wc -l`

# Environment setup
export TMPDIR=/tmp
export CUDA_DEVICE_MAX_CONNECTIONS=1
export HF_HOME="$TMPDIR/huggingface_home"
export TRANSFORMERS_CACHE="$TMPDIR/transformers_cache"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p $HF_HOME
mkdir -p $TRANSFORMERS_CACHE

echo "Environment directories set:"
echo "HF_HOME: $HF_HOME"
echo "TRANSFORMERS_CACHE: $TRANSFORMERS_CACHE"

# Check for HuggingFace token
if [ -z "${HF_TOKEN}" ]; then
    echo "WARNING: HF_TOKEN not set. Private datasets may not be accessible."
else
    echo "✓ HF_TOKEN is set"
fi

echo "Running on $COUNT_NODE nodes: $HOSTNAMES"

# Path to config
CONFIG_PATH="/cephyr/users/matahlg/Alvis/raising-an-llm/nanotron_liunlp/examples/hypercloning/hypercloning_baseline.yaml"
CONTAINER="/cephyr/users/matahlg/Alvis/raising-an-llm/pixel-env.sif"

# Training command
CMD="nanotron_liunlp/run_train.py --config-file ${CONFIG_PATH}"

# Torchrun launcher
LAUNCHER="torchrun \
    --nproc_per_node 1 \
    --nnodes $COUNT_NODE \
    --rdzv_backend c10d \
    --rdzv_endpoint $MASTER_ADDR:$MASTER_PORT \
    --max_restarts 0 \
    --tee 3"

# Run training inside container
srun apptainer exec --nv \
    --bind /mimer:/mimer \
    --pwd /cephyr/users/matahlg/Alvis/raising-an-llm \
    --env HF_HOME=$HF_HOME \
    --env TRANSFORMERS_CACHE=$TRANSFORMERS_CACHE \
    --env PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF \
    --env HF_TOKEN=${HF_TOKEN:-} \
    ${CONTAINER} \
    bash -c "$LAUNCHER $CMD"

echo "END TIME: $(date)"
