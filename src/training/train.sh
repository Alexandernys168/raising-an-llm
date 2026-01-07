#!/usr/bin/bash

set -euo pipefail

echo $0

# Load environment variables from env.list
set -a
source ./env.list
set +a

# Train tokenizer

if ! [ -d ./venv ]; then
    uv venv venv --python 3.13
fi

. venv/bin/activate
uv pip install -r requirements.txt
if ! [ -f ./tokenizer/artifacts/tokenizer.json ]; then
    # TODO: maybe add a flag to force re-train the tokenizer
    uv run src/tokenizer/train_bpe_tokenizer.py --hf-dataset Raising-an-llm/babylm-10m-easy-medium-hard-split --out tokenizer/artifacts
fi

# Build docker container used for model training

pushd docker/training
docker build ./ -t liunlp
popd

# Run docker container with the specified .yaml file

docker run \
    --env-file env.list \
    --gpus all \
    -v ./:/root/raising-an-llm:z \
    liunlp:latest \
    torchrun --nproc_per_node=1 nanotron_liunlp/run_train.py --config-file $1