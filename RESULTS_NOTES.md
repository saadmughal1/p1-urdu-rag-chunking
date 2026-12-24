# Results Notes

## CPU run (22 Dec 2026): MiniLM + e5-small, test split (35 articles, 11,116 questions)
Settings chosen on the tuning split (30 other articles) by ev_hit@200w.

| Model | Chunker (best tuned setting) | hit@100w | **hit@200w** | hit@400w | ev_f1@5 (base-paper metric) | MRR |
|---|---|---|---|---|---|---|
| MiniLM | **fixed (2 sent)** | 37.7 | **48.8** | 59.4 | 18.8 | 43.1 |
| MiniLM | clustering (λ=0, max 3) | 35.4 | 46.6 | 57.5 | 19.1 | 44.1 |
| MiniLM | breakpoint (percentile 50) | 33.6 | 44.7 | 54.0 | 18.3 | 42.4 |
| MiniLM | fixed (3 sent, default) | 30.0 | 42.1 | 52.9 | 18.2 | 40.9 |
| e5-small | **fixed (3 sent, overlap 1)** | 57.2 | **73.5** | 82.4 | 34.7 | 69.6 |
| e5-small | clustering (λ=0.75, max 3) | 54.6 | 70.1 | 79.1 | 26.9 | 67.6 |
| e5-small | fixed (3 sent, default) | 52.4 | 68.3 | 78.9 | 26.9 | 66.4 |
| e5-small | breakpoint (percentile 50) | 52.4 | 67.8 | 77.7 | 26.5 | 66.0 |

Semantic chunkers also need an extra sentence-embedding pass (97 s MiniLM, 119 s e5-small on CPU for the test split).

### Takeaways so far
1. **Fixed-size chunking wins for both models** (same as the base paper's English finding). Semantic chunkers cost more and do not beat it.
2. **The embedding model matters far more than the chunker**: e5-small vs MiniLM = +25 points; best vs worst chunker = 4–6 points. This also matches the base paper.
3. **Small overlap (1 sentence) helps**: +5 points for e5-small fixed-3.
4. The breakpoint chunker's lead on the tuning split did **not** hold on the test split (a reason to keep tuning and testing separate).
5. The base-paper metric ev_f1@5 rewards whole-document chunks (smoke test); the budget-matched hit@Bw metric does not.
