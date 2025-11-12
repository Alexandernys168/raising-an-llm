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

# Submit job
python nanotron_liunlp/slurm_launcher.py \
  --run hypercloning_baseline \
  --config nanotron_liunlp/examples/hypercloning/hypercloning_baseline.yaml \
  --apptainer_image /mimer/NOBACKUP/groups/modular-llm/raising-an-llm-tdde19/containers/training-env.sif \
  --time_limit 0-01:00:00

echo ""
echo "✓ Job submitted!"
