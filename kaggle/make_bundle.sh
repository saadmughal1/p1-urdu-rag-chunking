#!/usr/bin/env bash
# Creates kaggle/upload/dataset/bundle.zip (code + processed data + chosen settings) to upload as a Kaggle Dataset.
# Then: kaggle datasets version -p kaggle/upload/dataset -m "msg"; choose the run script in kaggle/upload/kernel/run.py;
#       kaggle kernels push -p kaggle/upload/kernel
set -euo pipefail
cd "$(dirname "$0")/.."
STAGE=$(mktemp -d)
mkdir -p "$STAGE/kaggle" "$STAGE/results" "$STAGE/data"
cp -r src "$STAGE/" && rm -rf "$STAGE/src/__pycache__"
cp -r data/processed "$STAGE/data/"
cp kaggle/*.sh "$STAGE/kaggle/"
cp results/final/best_*.json results/final/ablation_*.json "$STAGE/results/"
rm -f kaggle/upload/dataset/bundle.zip
(cd "$STAGE" && zip -qr "$OLDPWD/kaggle/upload/dataset/bundle.zip" .)
rm -rf "$STAGE"
ls -lh kaggle/upload/dataset/bundle.zip
