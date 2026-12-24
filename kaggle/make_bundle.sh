#!/usr/bin/env bash
# Creates kaggle/bundle.zip (code + processed data + CPU results) to upload as a Kaggle Dataset.
set -euo pipefail
cd "$(dirname "$0")/.."
rm -f kaggle/bundle.zip
zip -qr kaggle/bundle.zip src data/processed kaggle/run_all.sh results -x "results/cache/*" "*/__pycache__/*"
ls -lh kaggle/bundle.zip
