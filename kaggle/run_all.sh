#!/usr/bin/env bash
# Run on a Kaggle notebook with GPU (T4 x2) and Internet ON.
# Usage inside the notebook:  !bash /kaggle/working/proj/kaggle/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
pip install -q -U "sentence-transformers>=3.3" "transformers>=4.51" accelerate scikit-learn
export PYTHONWARNINGS=ignore TOKENIZERS_PARALLELISM=false
PY="python -I"
# 1) bigger embedding models: tune -> pick best -> test
for m in e5-small e5-base e5-large bge-m3 qwen3-0.6b; do
  ( $PY src/evaluate.py --model "$m" --split tune &&
    $PY src/select_best.py "$m" &&
    $PY src/evaluate.py --model "$m" --split test --configs "results/best_$m.json" ) || echo "FAILED $m"
  rm -rf results/cache   # free disk space between models
done
# 2) answer generation with small open LLMs (uses the best configs of the strongest embedder)
for llm in Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-3B-Instruct microsoft/Phi-3.5-mini-instruct; do  # all open (no access request needed)
  $PY src/generate.py --embed bge-m3 --configs results/best_bge-m3.json --llm "$llm" --n 1000 --budget 400 || echo "FAILED $llm"
done
echo ALL DONE
