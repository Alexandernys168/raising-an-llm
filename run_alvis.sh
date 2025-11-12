#!/bin/bash
#
# Submit hypercloning baseline training job to Alvis
#
# Usage: bash run_alvis.sh

set -euo pipefail

# Load HuggingFace token
if [ -f .env ]; then
    source .env
else
    echo "ERROR: .env file not found!"
    echo "Create one with: echo 'export HF_TOKEN=\"hf_...\"' > .env && chmod 600 .env"
    exit 1
fi

# Check token is set
if [ -z "${HF_TOKEN:-}" ]; then
    echo "ERROR: HF_TOKEN not set in .env file"
    exit 1
fi

echo "✓ HF_TOKEN loaded"
echo ""

# Export for the batch script
export HF_TOKEN

# Submit the SLURM batch script
sbatch src/alvis/train_hypercloning.sh

echo ""
echo "✓ Job submitted!"
