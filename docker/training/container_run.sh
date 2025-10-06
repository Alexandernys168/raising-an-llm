#!/bin/bash

set -euo pipefail

source /root/.local/bin/env
source /root/nanotron/bin/activate

cd /root/nanotron_liunlp
uv pip install -e .

"$@"
