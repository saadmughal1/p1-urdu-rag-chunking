#!/usr/bin/env bash
# Tune on the tuning split, pick best config per chunker, evaluate on the test split.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONWARNINGS=ignore TOKENIZERS_PARALLELISM=false
for m in "$@"; do
  .venv/bin/python -I src/evaluate.py --model "$m" --split tune
  .venv/bin/python -I src/select_best.py "$m"
  .venv/bin/python -I src/evaluate.py --model "$m" --split test --configs "results/best_$m.json"
done
echo ALL DONE
