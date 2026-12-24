#!/usr/bin/env bash
# Third Kaggle run: redo Phi-3.5 and Mistral-7B generation (run 2 ran out of GPU memory), then judge them.
set -uo pipefail
cd "$(dirname "$0")/.."
# in a fresh clone the chosen settings live in results/final; copy them where the scripts expect them
mkdir -p results && cp -n results/final/best_*.json results/final/ablation_*.json results/ 2>/dev/null || true
pip install -q "transformers==4.57.1" "sentence-transformers==5.1.2" accelerate scikit-learn
python -c "import transformers, sentence_transformers; print('versions', transformers.__version__, sentence_transformers.__version__)"
export PYTHONWARNINGS=ignore TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY="python -I"
for llm in microsoft/Phi-3.5-mini-instruct mistralai/Mistral-7B-Instruct-v0.3; do
  $PY src/generate.py --embed bge-m3 --configs results/best_bge-m3.json --llm "$llm" --n 1000 --budget 400 --batch 2 || echo "FAILED $llm"
done
rm -rf results/cache
F="results/gen_bge-m3_Phi-3.5-mini-instruct_B400_answers.jsonl results/gen_bge-m3_Mistral-7B-Instruct-v0.3_B400_answers.jsonl"
rm -f results/judge_summary.jsonl
$PY src/judge.py --judge Qwen/Qwen2.5-7B-Instruct $F || echo "FAILED judge qwen2.5"
mkdir -p results/judge_qwen25 && for f in results/judged_*.jsonl; do mv "$f" results/judge_qwen25/; done 2>/dev/null
cp results/judge_summary.jsonl results/judge_qwen25/summary_qwen25.jsonl 2>/dev/null; rm -f results/judge_summary.jsonl
$PY src/judge.py --judge Qwen/Qwen3-4B-Instruct-2507 $F || echo "FAILED judge qwen3"
echo ALL DONE
