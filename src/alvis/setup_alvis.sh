#!/bin/bash
#
# Alvis Setup Script for raising-an-llm
#
# This script sets up the entire training environment on Alvis, handling:
# - Directory structure on NOBACKUP for large files
# - Apptainer container building
# - Data extraction and preparation
# - Tokenizer training
# - Symlinks for efficient storage usage
#
# Usage:
#   bash src/alvis/setup_alvis.sh [--nobackup-path PATH]
#

set -euo pipefail

# ============================================================================
# Configuration
# ============================================================================

# Default NOBACKUP path - override with --nobackup-path
NOBACKUP_BASE="${NOBACKUP_PATH:-/mimer/NOBACKUP/groups/oskho10-nlp/mathias-ai-academy}"
PROJECT_NAME="raising-an-llm"

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --nobackup-path)
            NOBACKUP_BASE="$2"
            shift 2
            ;;
        --help)
            echo "Usage: $0 [--nobackup-path PATH]"
            echo ""
            echo "Options:"
            echo "  --nobackup-path PATH    Path to NOBACKUP directory (default: $NOBACKUP_BASE)"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Derive paths
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
NOBACKUP_PROJECT="${NOBACKUP_BASE}/${PROJECT_NAME}"

echo "========================================"
echo "Alvis Setup for raising-an-llm"
echo "========================================"
echo "Project root: ${PROJECT_ROOT}"
echo "NOBACKUP path: ${NOBACKUP_PROJECT}"
echo ""

# ============================================================================
# Step 1: Create directory structure on NOBACKUP
# ============================================================================

echo "[1/6] Setting up directory structure on NOBACKUP..."

mkdir -p "${NOBACKUP_PROJECT}"/{data,tokenizer,checkpoints,logs,containers}

echo "  ✓ Created directories:"
echo "    - ${NOBACKUP_PROJECT}/data          (for training datasets)"
echo "    - ${NOBACKUP_PROJECT}/tokenizer     (for tokenizer artifacts)"
echo "    - ${NOBACKUP_PROJECT}/checkpoints   (for model checkpoints)"
echo "    - ${NOBACKUP_PROJECT}/logs          (for training logs)"
echo "    - ${NOBACKUP_PROJECT}/containers    (for apptainer images)"
echo ""

# ============================================================================
# Step 2: Create symlinks from project to NOBACKUP
# ============================================================================

echo "[2/6] Creating symlinks to NOBACKUP..."

# Create symlinks for large directories
cd "${PROJECT_ROOT}"

# Link checkpoints
if [ ! -L "checkpoints" ]; then
    if [ -d "checkpoints" ]; then
        echo "  ! checkpoints/ exists as directory, moving to NOBACKUP..."
        mv checkpoints/* "${NOBACKUP_PROJECT}/checkpoints/" 2>/dev/null || true
        rmdir checkpoints
    fi
    ln -s "${NOBACKUP_PROJECT}/checkpoints" checkpoints
    echo "  ✓ Linked checkpoints/ -> ${NOBACKUP_PROJECT}/checkpoints"
fi

# Link logs for slurm
if [ ! -L "logs" ]; then
    if [ -d "logs" ]; then
        echo "  ! logs/ exists as directory, moving to NOBACKUP..."
        mv logs/* "${NOBACKUP_PROJECT}/logs/" 2>/dev/null || true
        rmdir logs
    fi
    ln -s "${NOBACKUP_PROJECT}/logs" logs
    echo "  ✓ Linked logs/ -> ${NOBACKUP_PROJECT}/logs"
fi

# Link text_data if it exists
if [ -d "text_data" ] && [ ! -L "text_data" ]; then
    echo "  ! text_data/ exists, moving to NOBACKUP..."
    mv text_data "${NOBACKUP_PROJECT}/data/text_data"
    ln -s "${NOBACKUP_PROJECT}/data/text_data" text_data
    echo "  ✓ Moved and linked text_data/"
elif [ ! -e "text_data" ]; then
    ln -s "${NOBACKUP_PROJECT}/data/text_data" text_data
    echo "  ✓ Linked text_data/ -> ${NOBACKUP_PROJECT}/data/text_data"
fi

# Link tokenizer artifacts
mkdir -p tokenizer
if [ ! -L "tokenizer/artifacts" ]; then
    if [ -d "tokenizer/artifacts" ]; then
        echo "  ! tokenizer/artifacts/ exists, moving to NOBACKUP..."
        mv tokenizer/artifacts/* "${NOBACKUP_PROJECT}/tokenizer/" 2>/dev/null || true
        rmdir tokenizer/artifacts
    fi
    ln -s "${NOBACKUP_PROJECT}/tokenizer" tokenizer/artifacts
    echo "  ✓ Linked tokenizer/artifacts/ -> ${NOBACKUP_PROJECT}/tokenizer"
fi

echo ""

# ============================================================================
# Step 3: Check for training data
# ============================================================================

echo "[3/6] Checking for training data..."

if [ ! -f "${NOBACKUP_PROJECT}/data/text_data.zip" ]; then
    echo "  ⚠ WARNING: text_data.zip not found in ${NOBACKUP_PROJECT}/data/"
    echo ""
    echo "  Please upload your training data to Alvis:"
    echo "    1. On your local machine:"
    echo "       scp text_data.zip alvis.c3se.chalmers.se:${NOBACKUP_PROJECT}/data/"
    echo ""
    echo "    2. Then run this script again, or manually extract:"
    echo "       cd ${NOBACKUP_PROJECT}/data"
    echo "       unzip text_data.zip -d text_data"
    echo "       cd text_data && unzip train_10M.zip"
    echo ""
    DATA_READY=false
else
    echo "  ✓ Found text_data.zip"

    # Extract if not already extracted
    if [ ! -d "${NOBACKUP_PROJECT}/data/text_data" ]; then
        echo "  → Extracting text_data.zip..."
        cd "${NOBACKUP_PROJECT}/data"
        unzip -q text_data.zip -d text_data
        echo "  ✓ Extracted text_data/"
    fi

    if [ ! -d "${NOBACKUP_PROJECT}/data/text_data/train_10M" ]; then
        echo "  → Extracting train_10M.zip..."
        cd "${NOBACKUP_PROJECT}/data/text_data"
        unzip -q train_10M.zip
        echo "  ✓ Extracted train_10M/"
    fi

    DATA_READY=true
fi

echo ""

# ============================================================================
# Step 4: Build Apptainer container
# ============================================================================

echo "[4/6] Building Apptainer container..."

cd "${PROJECT_ROOT}/src/alvis"

CONTAINER_PATH="${NOBACKUP_PROJECT}/containers/training-env.sif"

if [ -f "${CONTAINER_PATH}" ]; then
    echo "  ! Container already exists at ${CONTAINER_PATH}"
    read -p "  Rebuild? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "  ↷ Skipping container build"
        CONTAINER_READY=true
    else
        echo "  → Building apptainer container (this may take 10-15 minutes)..."
        apptainer build "${CONTAINER_PATH}" pixel-env-def
        echo "  ✓ Container built successfully"
        CONTAINER_READY=true
    fi
else
    echo "  → Building apptainer container (this may take 10-15 minutes)..."
    apptainer build "${CONTAINER_PATH}" pixel-env-def
    echo "  ✓ Container built successfully"
    CONTAINER_READY=true
fi

# Create symlink in project
cd "${PROJECT_ROOT}/src/alvis"
if [ ! -L "pixel-env.sif" ]; then
    ln -s "${CONTAINER_PATH}" pixel-env.sif
    echo "  ✓ Linked pixel-env.sif -> ${CONTAINER_PATH}"
fi

echo ""

# ============================================================================
# Step 5: Train tokenizer (if data is ready)
# ============================================================================

echo "[5/6] Training tokenizer..."

if [ "${DATA_READY:-false}" = false ]; then
    echo "  ↷ Skipping tokenizer training (no data available)"
    echo "  → Run this manually after uploading data:"
    echo "    python src/tokenizer/train_bpe_tokenizer.py \\"
    echo "      --in ${NOBACKUP_PROJECT}/data/text_data/train_10M/* \\"
    echo "      --out ${NOBACKUP_PROJECT}/tokenizer"
elif [ -f "${NOBACKUP_PROJECT}/tokenizer/tokenizer.json" ]; then
    echo "  ✓ Tokenizer already exists at ${NOBACKUP_PROJECT}/tokenizer/tokenizer.json"
else
    echo "  → Training BPE tokenizer..."
    cd "${PROJECT_ROOT}"

    # Check if we need to create a venv
    if [ ! -d "venv" ]; then
        echo "  → Creating virtual environment..."
        python3 -m venv venv
    fi

    source venv/bin/activate

    # Install requirements if needed
    if ! python -c "import tokenizers" 2>/dev/null; then
        echo "  → Installing requirements..."
        pip install -q -r requirements.txt
    fi

    python src/tokenizer/train_bpe_tokenizer.py \
        --in "${NOBACKUP_PROJECT}/data/text_data/train_10M/*" \
        --out "${NOBACKUP_PROJECT}/tokenizer"

    echo "  ✓ Tokenizer trained and saved to ${NOBACKUP_PROJECT}/tokenizer/"
fi

echo ""

# ============================================================================
# Step 6: Summary and next steps
# ============================================================================

echo "[6/6] Setup complete!"
echo ""
echo "========================================"
echo "Summary"
echo "========================================"
echo ""
echo "Directory structure:"
echo "  Home (code):     ${PROJECT_ROOT}"
echo "  NOBACKUP (data): ${NOBACKUP_PROJECT}"
echo ""
echo "Status:"
if [ "${DATA_READY:-false}" = true ]; then
    echo "  ✓ Training data ready"
else
    echo "  ✗ Training data not ready (see instructions above)"
fi

if [ "${CONTAINER_READY:-false}" = true ]; then
    echo "  ✓ Apptainer container built"
else
    echo "  ✗ Apptainer container not built"
fi

if [ -f "${NOBACKUP_PROJECT}/tokenizer/tokenizer.json" ]; then
    echo "  ✓ Tokenizer trained"
else
    echo "  ✗ Tokenizer not trained"
fi

echo ""
echo "========================================"
echo "Next Steps"
echo "========================================"
echo ""
echo "To submit a training job:"
echo ""
echo "  python nanotron_liunlp/slurm_launcher.py \\"
echo "    --run my_experiment \\"
echo "    --dataset-folder ${NOBACKUP_PROJECT}/data/text_data/train_10M \\"
echo "    --tokenizer ${NOBACKUP_PROJECT}/tokenizer \\"
echo "    --apptainer_image ${CONTAINER_PATH} \\"
echo "    --checkpoints-path ${NOBACKUP_PROJECT}/checkpoints \\"
echo "    --time_limit 0-02:00:00"
echo ""
echo "Or use an existing config:"
echo ""
echo "  python nanotron_liunlp/slurm_launcher.py \\"
echo "    --config nanotron_liunlp/examples/hypercloning/buckets.yaml \\"
echo "    --apptainer_image ${CONTAINER_PATH}"
echo ""
echo "For more options: python nanotron_liunlp/slurm_launcher.py --help"
echo ""
