# Is Semantic Chunking Worth It for Urdu?

Revisiting Chunking Strategies for Urdu Retrieval-Augmented Generation

Chunking, the way documents are split before retrieval, is a basic design decision in retrieval-augmented generation (RAG). A recent English study ([Qu et al., NAACL 2025 Findings](https://aclanthology.org/2025.findings-naacl.114/)) found that costly **semantic chunking** rarely beats simple **fixed-size chunking**. We test whether this holds for **Urdu**, a language with over 70 million native speakers, its own script and sentence punctuation, and much weaker support in embedding models. We build natural long Urdu documents from [UQA](https://github.com/sameearif/UQA) with sentence-level evidence labels for **11,116 questions**, and compare **3 chunker families (34 settings)** across **6 multilingual embedding models** and **5 open LLMs (≤ 8B)**. We also introduce a **budget-matched retrieval metric**, because the metric used in prior work can be gamed by very large chunks. This repository contains the data, code and all results of the paper.

📄 **Paper:** [paper.pdf](paper.pdf)

**Main findings**
- Small fixed-size chunks (1–3 sentences) beat both semantic chunkers for **all 6 embedding models**, by 2–5 points over the best semantic chunker (all differences significant). Semantic chunking roughly doubles indexing cost.
- The **embedding model matters far more** than the chunker (up to 32 points).
- An English-style sentence splitter misses about **80% of Urdu sentence boundaries** (the Urdu full stop `۔`, U+06D4) and lowers retrieval by **21–25 points**.
- In answer generation, the chunker makes **no consistent difference** for any of the 5 LLMs.


# Results

## Retrieval

Evidence Hit@200 words (%) on the UQA test articles (35 documents, 11,116 questions). For each chunker family, the setting chosen on separate tuning articles is shown; **Fixed-3** is the common default of three sentences. Best family per model in bold. The last three columns use the base paper's metric, which is not comparable across chunk sizes (see [Metric](#metric)).

| Embedding model | Fixed | Breakpoint | Clustering | Fixed-3 | Ev. F1@5: Fixed | Breakpoint | Clustering |
|---|---|---|---|---|---|---|---|
| MiniLM-L12 (118M) | **48.8** | 44.7 | 46.6 | 42.1 | 18.8 | 18.3 | 19.1 |
| mE5-small (118M) | **73.5** | 67.8 | 70.1 | 68.3 | 34.7 | 26.5 | 26.9 |
| mE5-base (278M) | **75.0** | 69.5 | 71.5 | 69.8 | 27.0 | 26.6 | 27.4 |
| mE5-large (560M) | **80.5** | 74.9 | 77.2 | 75.8 | 37.9 | 28.5 | 28.9 |
| BGE-M3 (568M) | **80.0** | 72.9 | 75.0 | 73.8 | 28.3 | 28.2 | 28.3 |
| Qwen3-Emb-0.6B | **61.4** | 55.1 | 57.6 | 54.9 | 22.4 | 22.9 | 22.5 |

Settings chosen on the tuning articles:

| Model | Fixed | Breakpoint | Clustering |
|---|---|---|---|
| MiniLM-L12 | 2 sentences | 50th percentile | λ = 0, ≤ 3 sentences |
| mE5-small | 3 sentences, 1 overlap | 50th percentile | λ = 0.75, ≤ 3 sentences |
| mE5-base | 2 sentences | 50th percentile | λ = 0.75, ≤ 3 sentences |
| mE5-large | 3 sentences, 1 overlap | 50th percentile | λ = 0.75, ≤ 3 sentences |
| BGE-M3 | 2 sentences | 50th percentile | λ = 0.75, ≤ 3 sentences |
| Qwen3-Emb-0.6B | 2 sentences | 50th percentile | λ = 0, ≤ 3 sentences |

## Sentence splitting

Best fixed-size result (Hit@200w, %) when sentences are split on Urdu punctuation vs. an English-style splitter (`.`, `?`, `!` only):

| Model | Urdu-aware splitter | English-style splitter | Drop |
|---|---|---|---|
| mE5-small | 76.0 | 54.3 | −21.7 |
| mE5-large | 83.2 | 62.1 | −21.1 |
| BGE-M3 | 83.5 | 58.6 | −24.9 |

## Answer generation

1,000 test questions, BGE-M3 retrieval, 400-word context budget. Share of answers judged equivalent to the reference by an LLM judge (Qwen2.5-7B), in %. **None** = no retrieval, **Gold** = the gold paragraph. Token F1 and a second judge (Qwen3-4B) are in the paper and in `results/final/`.

| LLM | None | Fixed | Breakpoint | Clustering | Fixed-3 | Gold |
|---|---|---|---|---|---|---|
| Qwen2.5-7B | 3.9 | 40.8 | 40.1 | 40.7 | 42.1 | 50.0 |
| Qwen2.5-3B | 3.7 | 28.9 | 30.2 | 28.7 | 29.8 | 36.0 |
| Qwen3-4B | 5.7 | 44.5 | 42.0 | 45.1 | 44.1 | 55.9 |
| Phi-3.5-mini | 1.6 | 12.2 | 11.7 | 11.8 | 13.1 | 21.3 |
| Mistral-7B-v0.3 | 2.9 | 18.0 | 17.0 | 18.3 | 15.9 | 21.7 |

Only 4 of the 45 chunker-vs-chunker differences in generation are significant, in both directions.


# Dataset

`data/processed/` holds natural long Urdu documents rebuilt from UQA (an Urdu translation of SQuAD 2.0): each Wikipedia article is restored in its original paragraph order, split into sentences, and every answer is mapped to the sentence(s) that contain it.

| Split | Source | Articles | Use |
|---|---|---|---|
| `tune` | 30 random UQA training articles (seed 13) | 30 | choosing chunker settings only |
| `test` | all UQA development articles | 35 (6,519 sentences, 11,116 answerable questions) | reporting only |
| `test_naive` | `test` split with an English-style splitter | 35 | splitter ablation |

## Documents (`*_docs.jsonl`)

- `article_id`: document ID
- `title`: Urdu article title
- `sentences`: list of Urdu sentences in reading order
- `paragraph_of_sentence`: paragraph index of each sentence

```json
{
  "article_id": "test-0",
  "title": "نارمنز",
  "sentences": ["نارمن (Norman: Nourmands؛ French: Normands؛ Latin: Normanni) وہ لوگ تھے جنہوں نے 10 ویں اور 11 ویں صدیوں میں فرانس کے ایک خطے نارمنڈی کو اپنا نام دیا۔", "..."],
  "paragraph_of_sentence": [0, 0, "..."]
}
```

## Questions (`*_questions.jsonl`)

- `qid`: SQuAD question ID
- `article_id`: document the question belongs to
- `question`, `answer`: Urdu question and answer
- `paragraph_num`: gold paragraph
- `evidence_sent_ids`: indices of the evidence sentence(s) in `sentences`
- `evidence_method`: how the answer was located: `exact` (answer string found, 7,451), `aligned_index` (3,359) or `aligned_similarity` (306) when the translated answer does not appear verbatim

```json
{
  "qid": "56ddde6b9a695914005b9628",
  "article_id": "test-0",
  "question": "نارمنڈی کس ملک میں واقع ہے؟",
  "answer": "فرانس",
  "paragraph_num": 0,
  "evidence_sent_ids": [0],
  "evidence_method": "exact"
}
```


# Chunkers

| Family | Idea | Settings searched |
|---|---|---|
| Fixed-size | every N sentences, optional overlap | N ∈ {2, 3, 5, 8, 12} sentences, overlap 0 or 1 (9 settings) |
| Breakpoint | cut where the embedding distance between neighbouring sentences is high | percentile, standard-deviation, IQR and gradient thresholds (13 settings) |
| Clustering | group sentences by semantic and positional distance | λ ∈ {0, 0.25, 0.5, 0.75} × max size {3, 5, 8} sentences (12 settings) |

34 settings in total; see `config_grid()` in `src/chunkers.py`. (Single-sentence chunks appear only in the splitter ablation.)

## Metric

**Evidence Hit@B words:** read retrieved chunks in rank order (without duplicate sentences) and count a hit if every evidence sentence appears within the first B words. This fixes the amount of text an LLM would receive, so chunkers with different chunk sizes are compared fairly. The base paper's metrics (document F1@k, evidence F1@k) favour very large chunks: putting each whole document into one chunk scores highest on them.


# Evaluation

## Setup

```bash
git clone https://github.com/saadmughal1/p1-urdu-rag-chunking.git && cd p1-urdu-rag-chunking
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # install the right PyTorch build for your machine first
git clone https://github.com/sameearif/UQA data/raw/UQA   # only needed to rebuild data/processed
```

## Quick check from a fresh clone

```bash
python src/make_tables.py results/final paper/tables          # rebuild every paper table from the stored results
python src/evaluate.py --model minilm --split test \
       --configs results/final/best_minilm.json --out results/check.jsonl   # rerun one model on CPU (about 30 minutes on a laptop)
```

The second command reproduces `results/final/minilm_test.jsonl`. The large models need a GPU: run `kaggle/run_all.sh`, `kaggle/run2.sh` and `kaggle/run3.sh` on any CUDA machine, or on Kaggle via `kaggle/make_bundle.sh` and `kaggle/upload/`.

## Full pipeline

| Step | Command | Output |
|---|---|---|
| 1. Build documents + sentence-level evidence | `python src/build_dataset.py data/raw/UQA data/processed` | `data/processed/{tune,test}_{docs,questions}.jsonl` |
| 1b. Same with an English-style splitter | `python src/build_dataset.py data/raw/UQA data/processed naive` | `data/processed/test_naive_*` |
| 2. Retrieval: tune 34 settings, pick the best per family, evaluate on test | `./run_cpu.sh minilm e5-small` (CPU) or `kaggle/run_all.sh` (GPU) | `results/{model}_{split}.jsonl`, `results/best_{model}.json` |
| 3. Per-question dumps, splitter ablation, more LLMs, LLM judges | `kaggle/run2.sh`, `kaggle/run3.sh` | `results/rerun_*`, `results/abl_*`, `results/gen_*`, `results/judged_*` |
| 4. Paper tables and significance tests | `python src/make_tables.py results/final paper/tables` | `paper/tables/*.tex`, `significance.json` |
| 5. Paper PDF | `cd paper && tectonic main.tex` (needs [Tectonic](https://tectonic-typesetting.github.io/) and Noto Naskh Arabic) | `paper/main.pdf` |
| 6. Venue versions | `./make_publications.sh` | `publications/arxiv/`, `publications/flores2027/` |

Model keys for `--model`: `minilm`, `e5-small`, `e5-base`, `e5-large`, `bge-m3`, `qwen3-0.6b` (see `src/embedders.py`).

## Code

| File | Purpose |
|---|---|
| `src/urdu_text.py` | Urdu normalisation and sentence splitting (`۔`, `؟`, `!`, `?`, non-numeric `.`) |
| `src/build_dataset.py` | Rebuilds UQA articles in paragraph order; maps answers to evidence sentences |
| `src/chunkers.py` | Fixed-size, breakpoint and clustering chunkers; the 34-setting grid |
| `src/embedders.py` | Embedding models with their query/passage prefixes and an on-disk cache |
| `src/evaluate.py` | Retrieval metrics: document/evidence F1@k and budget-matched Evidence Hit@B words |
| `src/select_best.py` | Picks the best setting per chunker family on the tuning split |
| `src/generate.py` | RAG answer generation in Urdu with open LLMs; token F1 / EM |
| `src/judge.py` | LLM-as-a-judge (YES/NO logit comparison) |
| `src/make_tables.py` | LaTeX tables and paired bootstrap tests, generated from the result files |

`results/final/` contains every result reported in the paper: retrieval scores for all settings, per-question hits, generated answers and both judges' verdicts. `DATA_NOTES.md` documents the data checks and `human_check/` the sentence-splitter check.


# License

Code: MIT (see `LICENSE`). Data in `data/processed/` and `results/final/` is derived from UQA / SQuAD 2.0 and shared under CC BY-SA 4.0, as the original.


# Citation

```bibtex
@misc{mughal2026urduchunking,
  title  = {Is Semantic Chunking Worth It for {U}rdu? Revisiting Chunking Strategies for {U}rdu Retrieval-Augmented Generation},
  author = {Mughal, Saad},
  year   = {2026},
  url    = {https://github.com/saadmughal1/p1-urdu-rag-chunking}
}
```
