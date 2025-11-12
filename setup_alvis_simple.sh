#!/bin/bash
#
# Simple Alvis Setup Script
#
# Run this once after uploading code to Alvis
#

set -euo pipefail

echo "========================================"
echo "Alvis Setup for raising-an-llm"
echo "========================================"
echo ""

# Define paths
PROJECT_ROOT="/cephyr/users/matahlg/Alvis/raising-an-llm"
NOBACKUP_BASE="/mimer/NOBACKUP/groups/modular-llm/raising-an-llm-tdde19"

# Check we're in the right place
if [ ! -d "$PROJECT_ROOT/src/alvis" ]; then
    echo "ERROR: Please run this from: $PROJECT_ROOT"
    exit 1
fi

cd "$PROJECT_ROOT"

echo "[1/4] Creating directories on NOBACKUP..."
mkdir -p "${NOBACKUP_BASE}"/{checkpoints,logs}
echo "  ✓ Created directories on NOBACKUP"
echo ""

echo "[2/4] Creating symlinks..."
# Remove existing symlinks/dirs if they exist
if [ -e "checkpoints" ]; then
    rm -rf checkpoints
fi
if [ -e "logs" ]; then
    rm -rf logs
fi

# Create symlinks
ln -s "${NOBACKUP_BASE}/checkpoints" checkpoints
ln -s "${NOBACKUP_BASE}/logs" logs

echo "  ✓ checkpoints -> ${NOBACKUP_BASE}/checkpoints"
echo "  ✓ logs -> ${NOBACKUP_BASE}/logs"
echo ""

echo "[3/4] Building Apptainer container..."
if [ -f "pixel-env.sif" ]; then
    echo "  ! Container already exists"
    read -p "  Rebuild? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        cd src/alvis
        bash build.sh ../../pixel-env.sif
        cd ../..
        echo "  ✓ Container rebuilt"
    else
        echo "  ↷ Skipping container build"
    fi
else
    echo "  Building container (this takes ~10-15 minutes)..."
    cd src/alvis
    bash build.sh ../../pixel-env.sif
    cd ../..
    echo "  ✓ Container built"
fi
echo ""

echo "[4/4] Setting up .env file..."
if [ -f ".env" ]; then
    echo "  ! .env file already exists"
else
    cat > .env <<'EOF'
export HF_TOKEN="hf_your_token_here"
EOF
    chmod 600 .env
    echo "  ✓ Created .env file"
    echo "  ⚠  IMPORTANT: Edit .env and add your actual HuggingFace token!"
fi
echo ""

echo "========================================"
echo "Setup Complete!"
echo "========================================"
echo ""
echo "Next steps:"
echo "  1. Edit .env and add your HuggingFace token"
echo "  2. Run: ./run_alvis.sh"
echo ""
