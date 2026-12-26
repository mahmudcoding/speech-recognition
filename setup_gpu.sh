#!/usr/bin/env bash
# One command on a fresh rented GPU machine (Linux, NVIDIA driver 560 or newer):
# installs the Python environment, downloads and prepares the Uzbek Speech Corpus,
# and checks the GPU. Prints progress throughout; safe to re-run. About 15-20 minutes.
#
#   bash setup_gpu.sh
set -euo pipefail
cd "$(dirname "$0")"
step() { echo; echo "$(date +%T) === $* ==="; }

step "0/4 disk space (the data needs about 25 GB while unpacking)"
df -h .
free_gb=$(df -Pk . | awk 'NR == 2 { print int($4 / 1024 / 1024) }')
if (( free_gb < 40 )); then
    echo "Only ${free_gb} GB free; rent a machine with at least 50 GB of disk." >&2
    exit 1
fi

step "1/4 uv, the Python package manager"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv > /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv --version

step "2/4 Python environment (exact versions from uv.lock)"
uv sync

step "3/4 Uzbek Speech Corpus: download, unpack, manifests, cleaned training set"
uv run python common/data.py all

step "4/4 GPU check"
uv run python common/check_gpu.py

step "ready. First model: uv run python common/train.py configs/small.yaml --name small-yourname"
