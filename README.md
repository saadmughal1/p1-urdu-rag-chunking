# Is Semantic Chunking Worth It for Urdu?

Code and data for the paper **"Is Semantic Chunking Worth It for Urdu? Revisiting Chunking Strategies for Urdu Retrieval-Augmented Generation"** (Saad Mughal, 2026).

We replicate and extend [Qu et al. (2025), *Is Semantic Chunking Worth the Computational Cost?*](https://aclanthology.org/2025.findings-naacl.114/) for Urdu. We compare fixed-size, breakpoint-based and clustering-based chunking on natural long Urdu documents built from [UQA](https://github.com/sameearif/UQA), across 6 multilingual embedding models and 5 open LLMs.

📄 **Paper:** [paper.pdf](paper.pdf)

**Main findings**
- Small fixed-size chunks (1–3 sentences) beat both semantic chunkers for all 6 embedding models (by 2–5 points of Evidence Hit@200 words over the best semantic chunker, all significant). Semantic chunking roughly doubles indexing cost.
- The embedding model matters far more than the chunker (up to 32 points).
- An English-style sentence splitter misses about 80% of Urdu sentence boundaries (the Urdu full stop `۔`, U+06D4) and lowers retrieval by 21–25 points.
- In answer generation, the chunker makes no consistent difference for any of the 5 LLMs.

## Setup

```bash
git clone https://github.com/saadmughal1/p1-urdu-rag-chunking.git && cd p1-urdu-rag-chunking
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # install the right PyTorch build for your machine first
git clone https://github.com/sameearif/UQA data/raw/UQA
```

The processed documents and evidence labels are already included in `data/processed/`, so the clone is only needed to rebuild them.

### Quick check from a fresh clone

```bash
python src/make_tables.py results/final paper/tables          # rebuild every paper table from the stored results
python src/evaluate.py --model minilm --split test \
       --configs results/final/best_minilm.json --out results/check.jsonl   # rerun one model on CPU (about 30 minutes on a laptop)
```

The second command should reproduce `results/final/minilm_test.jsonl`. The large models need a GPU: run `kaggle/run_all.sh`, `kaggle/run2.sh` and `kaggle/run3.sh` on any CUDA machine, or on Kaggle via `kaggle/make_bundle.sh` and `kaggle/upload/`. Building the paper needs [Tectonic](https://tectonic-typesetting.github.io/) and the font Noto Naskh Arabic.

## Pipeline

| Step | Command | Output |
|---|---|---|
| 1. Build natural long Urdu documents + sentence-level evidence | `python src/build_dataset.py data/raw/UQA data/processed` | `data/processed/{tune,test}_{docs,questions}.jsonl` |
| 1b. Same with an English-style splitter (ablation) | `python src/build_dataset.py data/raw/UQA data/processed naive` | `data/processed/test_naive_*` |
| 2. Retrieval: tune all 34 chunker settings, pick the best per family, evaluate on test | `./run_cpu.sh minilm e5-small` (CPU) or `kaggle/run_all.sh` (GPU) | `results/{model}_{split}.jsonl`, `results/best_{model}.json` |
| 3. Per-question dumps, splitter ablation, more LLMs, LLM judges | `kaggle/run2.sh`, `kaggle/run3.sh` | `results/rerun_*`, `results/abl_*`, `results/gen_*`, `results/judged_*` |
| 4. Paper tables and significance tests | `python src/make_tables.py results/final paper/tables` | `paper/tables/*.tex`, `significance.json` |
| 5. Paper PDF | `cd paper && tectonic main.tex` (XeTeX, for Urdu script) | `paper/main.pdf` |
| 6. Venue versions (arXiv: named, pdfLaTeX; FLoRes: anonymous) | `./make_publications.sh` | `publications/arxiv/`, `publications/flores2027/` |

Model keys for `--model`: `minilm`, `e5-small`, `e5-base`, `e5-large`, `bge-m3`, `qwen3-0.6b` (see `src/embedders.py`).

## Code

| File | Purpose |
|---|---|
| `src/urdu_text.py` | Urdu normalisation and sentence splitting (`۔`, `؟`, `!`, `?`, non-numeric `.`) |
| `src/build_dataset.py` | Rebuilds UQA articles in original paragraph order; picks one translation per paragraph; maps answers to evidence sentences |
| `src/chunkers.py` | Fixed-size, breakpoint-based and clustering-based chunkers; the 34-setting grid |
| `src/embedders.py` | Embedding models with their query/passage prefixes and an on-disk cache |
| `src/evaluate.py` | Retrieval metrics: document/evidence F1@k (base paper) and budget-matched Evidence Hit@B words |
| `src/select_best.py` | Picks the best setting per chunker family on the tuning split |
| `src/generate.py` | RAG answer generation in Urdu with open LLMs, token F1 / EM |
| `src/judge.py` | LLM-as-judge (YES/NO logit comparison) |
| `src/make_tables.py` | LaTeX tables and paired bootstrap tests, generated directly from result files |

## Data splits

- **tune:** 30 random UQA training articles (seed 13), used only to choose chunker settings.
- **test:** all 35 UQA development articles (6,519 sentences, 11,116 answerable questions), used only for reporting.

## Main metric

**Evidence Hit@B words:** read retrieved chunks in rank order (without duplicate sentences) and count a hit if every evidence sentence ends within the first B words. This fixes the amount of text an LLM would receive, so chunkers with different chunk sizes are compared fairly. The base-paper metrics (document F1@k, evidence F1@k) favour very large chunks; putting each whole document into one chunk scores highest on them.

## Results

`results/final/` contains every result reported in the paper: retrieval scores for all settings, per-question hits, generated answers and both judges' verdicts. See `DATA_NOTES.md` for data checks and `human_check/` for the sentence-splitter check.

## Licence

Code: MIT (see `LICENSE`). Data in `data/processed/` and `results/final/` is derived from UQA / SQuAD 2.0 and is shared under CC BY-SA 4.0, as the original.

## Citation

```bibtex
@misc{mughal2026urduchunking,
  title  = {Is Semantic Chunking Worth It for {U}rdu? Revisiting Chunking Strategies for {U}rdu Retrieval-Augmented Generation},
  author = {Mughal, Saad},
  year   = {2026},
  url    = {https://github.com/saadmughal1/p1-urdu-rag-chunking}
}
```
