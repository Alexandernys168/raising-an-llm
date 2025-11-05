#!/bin/bash
#
# Build Apptainer container for Nanotron training
#
# This script builds the apptainer container with all dependencies needed
# for training models with Nanotron on Alvis.
#
# Usage:
#   bash build.sh [output_path]
#
# If output_path is not specified, defaults to pixel-env.sif in current directory
#

set -euo pipefail

OUTPUT="${1:-pixel-env.sif}"

echo "========================================"
echo "Building Apptainer Container"
echo "========================================"
echo "Output: ${OUTPUT}"
echo ""
echo "This will take approximately 10-15 minutes..."
echo ""

# Build the container
apptainer build "${OUTPUT}" pixel-env-def

echo ""
echo "✓ Container built successfully: ${OUTPUT}"
echo ""
echo "You can now use this container with:"
echo "  srun apptainer exec --nv ${OUTPUT} python your_script.py"
