#!/bin/bash

set -euo pipefail

source /root/.local/bin/env

cd /root/raising-an-llm
pushd nanotron_liunlp
uv pip install --system -e .
popd

"$@"
