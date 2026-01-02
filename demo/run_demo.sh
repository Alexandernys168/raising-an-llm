#!/bin/bash
# Run the TinyStories demo server in Docker
# Usage: ./run_demo.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE_NAME="tinystories-demo"

echo "========================================"
echo "TinyStories Comparison Demo"
echo "========================================"
echo "Models: Raising-an-llm/tinystories-30m-base"
echo "        Raising-an-llm/tinystories-30m-instruct"
echo "URL: http://localhost:8000"
echo "========================================"

# Build the Docker image
echo "Building Docker image..."
docker build -t "$IMAGE_NAME" "$SCRIPT_DIR"

# Run the container
echo "Starting server..."
docker run --rm -it \
    -p 8000:8000 \
    -e HF_HOME=/root/.cache/huggingface \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    "$IMAGE_NAME"
