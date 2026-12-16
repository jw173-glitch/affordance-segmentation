#!/usr/bin/env bash
# one-time setup on an AWS GPU instance (Deep Learning AMI, PyTorch, Ubuntu)
# installs packages, downloads and verifies the UMD archive, extracts it
# usage: bash aws_setup.sh [data_dir]    (default: ~/data)

set -euo pipefail

DATA_DIR="${1:-$HOME/data}"
URL=https://obj.umiacs.umd.edu/part-affordance/part-affordance-dataset-tools.tar.gz
ARCHIVE="$DATA_DIR/part-affordance-dataset-tools.tar.gz"
SHA256=e43c97e37fa1e33da43ed083059572efaa3625dfdde4b038d6010a00987ee0f6

cd "$(dirname "$0")"
pip install -r requirements.txt

mkdir -p "$DATA_DIR"

# -c resumes an interrupted download
wget -c -O "$ARCHIVE" "$URL"

echo "checking SHA-256 ..."
echo "$SHA256  $ARCHIVE" | sha256sum -c -

if [ ! -d "$DATA_DIR/part-affordance-dataset/tools" ]; then
    tar -xzf "$ARCHIVE" -C "$DATA_DIR"
fi

python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
nvidia-smi --query-gpu=name,memory.total --format=csv

echo
echo "data root: $DATA_DIR/part-affordance-dataset"
