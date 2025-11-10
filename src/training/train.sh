#!/usr/bin/bash

set -euo pipefail

echo $0

# Extract training data

if ! [ -f ./text_data.zip ]; then
    # TODO: can the .zip file be curled from somewhere?
    echo error: text_data.zip not in project root, refer to the README for where to download it.
    exit 1
fi

if ! [ -d ./text_data ]; then
    unzip ./text_data.zip -d ./text_data
fi

if ! [ -d ./text_data/train_10M ]; then
    pushd text_data
    unzip ./train_10M.zip
    popd
fi

# Train tokenizer

if ! [ -d ./venv ]; then
    uv venv venv --python 3.13
fi

. venv/bin/activate
uv pip install -r requirements.txt
if ! [ -f ./tokenizer/artifacts/tokenizer.json ]; then
    # TODO: maybe add a flag to force re-train the tokenizer
    uv run src/tokenizer/train_bpe_tokenizer.py --in text_data/train_10M/* --out tokenizer/artifacts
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