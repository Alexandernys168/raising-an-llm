#!/bin/bash

set -euo pipefail

source /root/.local/bin/env

cd /root/nanotron_liunlp
uv pip install --system -e .

"$@"
