# UQA Dataset: Inspection Notes (22 Dec 2026)

Source: https://github.com/sameearif/UQA (cloned to `data/raw/UQA`). Paper: LREC-COLING 2024.
Inspection script: `src/inspect_uqa.py`

## What's in the repo
| Location | What | Status |
|---|---|---|
| `UQA/validation/*.arrow` | Clean dev split: 16,824 questions. Columns: id, title, context, question, is_impossible, **answer, answer_start** | ✅ Downloaded (25 MB) |
| `UQA/train/*.arrow` | Train split | ❌ Only a Git-LFS pointer; get it from https://huggingface.co/uqa if needed |
| `SQuAD-UR/dev-v2.0/*.csv` | 35 CSV files (one per article): 17,692 questions | ✅ |
| `SQuAD-UR/train-v2.0/*.csv` | 442 CSV files (one per article): 130,319 questions | ✅ |

The CSVs have `data_num` (article id), `paragraph_num`, `title` and a `review` flag. 868 dev rows have review=True; the clean Arrow dev split (16,824) = 17,692 − 868, so those flagged rows were removed.

## Key numbers
| | Dev | Train |
|---|---|---|
| Articles | 35 | 442 |
| Unique paragraphs | 1,204 | 19,035 |
| Questions | 17,692 (16,824 clean) | 130,319 |
| Unanswerable share | 33.5% | 33.4% |
| Sentences per paragraph (split on ۔ ؟ !) | mean 5.4 | mean 5.1 |
| Paragraphs per article | 21–49 (mean 34) | 10–149 (mean 43) |
| **Sentences per joined article** | **97–358 (median 159)** | **49–636 (median 185)** |

## Conclusions for Paper 1
1. ✅ **Article titles and paragraph order are kept**, so we can join paragraphs of the same article into **natural long documents** (median about 160–185 sentences, longer than the base paper's stitched documents of about 100 sentences). This fixes the base paper's "random stitching" weakness.
2. ✅ **The answer is known for every answerable question** (`answer`, `answer_start`), so we can find the exact evidence sentence. That gives the evidence-retrieval ground truth for free.
3. ⚠️ CSV contexts mark answers with `••...••`. These markers **must be removed** before chunking, or the models would see the answer location. The Arrow dev split is already clean.
4. ⚠️ Machine translation leaves some English words in the Urdu text (e.g. "descended"). Mention this as a limitation.
5. ⚠️ SQuAD keeps only selected paragraphs of each Wikipedia article (not the full article), so the joined documents are "near-natural". State this honestly.
6. Size is laptop-friendly: dev = about 6,500 sentences in total, so embedding it on CPU is feasible for first experiments.

## Proposed use
- **Test set (report results):** dev split (35 articles).
- **Tuning set (choose chunker settings):** a small sample of train articles (e.g. 30), kept separate from the test set.

## Sentence splitter check (22 Dec 2026)
File: `human_check/sentence_split_check.csv` (70 cases, reviewed by the AI assistant, **not** a human annotator)
- 50 random sentence boundaries: 50/50 correct
- 20 longest "sentences": 19 are genuine long sentences (mostly name lists, also single sentences in the English original); 1 is corrupted source text ("مٹی کے" repeated ~100 times, a UQA translation error)
- In the paper, report this as an LLM-assisted check. If a native speaker later confirms it, it can be reported as human-verified.
