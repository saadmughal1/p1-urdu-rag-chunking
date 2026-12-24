#!/usr/bin/env bash
# Second Kaggle run: per-question dumps, English-splitter ablation, 3 more LLMs, LLM-as-judge.
set -uo pipefail
cd "$(dirname "$0")/.."
# in a fresh clone the chosen settings live in results/final; copy them where the scripts expect them
mkdir -p results && cp -n results/final/best_*.json results/final/ablation_*.json results/ 2>/dev/null || true
# pin stable versions: newest transformers pulls Hub "kernels" that crashed on Kaggle's GPU in run 1
pip install -q "transformers==4.57.1" "sentence-transformers==5.1.2" accelerate scikit-learn
python -c "import transformers, sentence_transformers; print('versions', transformers.__version__, sentence_transformers.__version__)"
export PYTHONWARNINGS=ignore TOKENIZERS_PARALLELISM=false
PY="python -I"
# 1) per-question retrieval results on test (best configs), for significance tests
for m in minilm e5-small e5-base e5-large bge-m3 qwen3-0.6b; do
  $PY src/evaluate.py --model "$m" --split test --configs "results/best_$m.json" --dump --out "results/rerun_${m}_test.jsonl" || echo "FAILED rerun $m"
  # 2) splitter ablation: Urdu-aware vs English-style sentence splitter, fixed-size chunks
  case "$m" in e5-small|e5-large|bge-m3)
    $PY src/evaluate.py --model "$m" --split test --configs results/ablation_urdu.json --dump --out "results/abl_urdu_${m}.jsonl" || echo "FAILED abl urdu $m"
    $PY src/evaluate.py --model "$m" --split test --data-tag _naive --configs results/ablation_naive.json --dump --out "results/abl_naive_${m}.jsonl" || echo "FAILED abl naive $m"
  ;; esac
  [ "$m" != bge-m3 ] && rm -rf results/cache
done
# 3) answer generation with 3 more open LLMs (3 families)
for llm in microsoft/Phi-3.5-mini-instruct mistralai/Mistral-7B-Instruct-v0.3 Qwen/Qwen3-4B-Instruct-2507; do
  $PY src/generate.py --embed bge-m3 --configs results/best_bge-m3.json --llm "$llm" --n 1000 --budget 400 || echo "FAILED $llm"
done
rm -rf results/cache
# 4) LLM-as-judge on all generated answers (two judges, to measure judge agreement)
rm -f results/judge_summary.jsonl
$PY src/judge.py --judge Qwen/Qwen2.5-7B-Instruct results/gen_*_answers.jsonl || echo "FAILED judge qwen2.5"
mkdir -p results/judge_qwen25 && for f in results/judged_*.jsonl; do mv "$f" results/judge_qwen25/; done 2>/dev/null
cp results/judge_summary.jsonl results/judge_qwen25/summary_qwen25.jsonl 2>/dev/null; rm -f results/judge_summary.jsonl
$PY src/judge.py --judge Qwen/Qwen3-4B-Instruct-2507 results/gen_*_answers.jsonl || echo "FAILED judge qwen3"
echo ALL DONE
