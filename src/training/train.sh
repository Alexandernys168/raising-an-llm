#!/usr/bin/bash

set -euxo pipefail

# Train tokenizer
python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
python src/tokenizer/train_bpe_tokenizer.py --in data/train_10M/* --out tokenizer

pushd docker/training
docker build ./ -t liunlp
popd




