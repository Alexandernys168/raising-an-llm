#!/bin/bash

# Parse image argument (--dev or --training)

#### Here you can input which image to use ####
IMAGE="dev"  # Default to dev image
if [[ "$1" == "--training" ]]; then
    IMAGE="training"
    shift
elif [[ "$1" == "--dev" ]]; then
    IMAGE="dev"
    shift
fi

COMMAND=${1:-""}
IMAGE_PATH=docker/$IMAGE
IMAGE_NAME="raising-llm-$IMAGE:$USER"
CONTAINER_NAME="raising-llm-$IMAGE-$USER"

if [[ "$COMMAND" = "help" || "$COMMAND" = "-h" || "$COMMAND" = "--help" || "$COMMAND" = "" ]]; then
    echo "Usage: $0 [--dev|--training] COMMAND [OPTION...]"
    echo ""
    echo "Image Options:"
    echo "   --dev          Use development image (default, lightweight)"
    echo "   --training     Use training image (CUDA + PyTorch)"
    echo ""
    echo "Commands:"
    echo "   build          Build the container image"
    echo "   start          Start an interactive container"
    echo "   bash           Access the running container shell"
    echo ""
    echo "Examples:"
    echo "   $0 build                    # Build dev image"
    echo "   $0 --training build         # Build training image"
    echo "   $0 start                    # Start dev container"
    echo "   $0 --training start         # Start training container"
    exit 0
fi

if [[ "$COMMAND" = "build" ]]; then
    docker build $IMAGE_PATH -t $IMAGE_NAME
    exit 0
fi

if [[ "$COMMAND" = "start" ]]; then
    docker run -it \
      --rm \
      --gpus all \
      --name $CONTAINER_NAME \
      --volume=/tmp/.X11-unix/:/tmp/.X11-unix/ \
      --volume=$(pwd):/workspace \
      --workdir="/workspace" \
      --env HOME="/workspace" \
      --env DISPLAY=$DISPLAY \
      $IMAGE_NAME
    exit 0
fi

if [[ "$COMMAND" = "bash" ]]; then
    docker exec -it $CONTAINER_NAME /bin/bash
    exit 0
