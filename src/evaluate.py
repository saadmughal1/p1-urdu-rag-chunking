"""Run chunking configs x one embedding model on one split and score retrieval.

Usage:
  python evaluate.py --model e5-small --split tune                 # full grid (tuning)
  python evaluate.py --model e5-small --split test --configs results/best_e5-small.json
  options: --max-questions N  (random sample, seed 0)

Metrics per config (k in 1,3,5,10):
  doc_f1@k   base-paper style: P = share of top-k chunks from the right article, R = 1 if any
  ev_f1@k    base-paper style on evidence: P = share of top-k chunks containing evidence,
             R = share of evidence sentences covered by top-k
  ev_hit@k   all evidence sentences covered by top-k chunks
  ev_mrr     1 / rank of first chunk containing evidence (0 if not in top-10)
  ev_hit@Bw  NEW budget-matched metric: take ranked chunks until B words of unique text,
             hit if all evidence sentences are inside (B = 100, 200, 400). Fair across chunk sizes.
  cost       chunk time (s), extra sentence-embedding passes needed by semantic chunkers
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from chunkers import CHUNKERS, NEEDS_EMBEDDINGS, config_grid, config_name  # noqa: E402
from embedders import Embedder  # noqa: E402

KS = [1, 3, 5, 10]
BUDGETS = [100, 200, 400]
ROOT = Path(__file__).resolve().parent.parent


def load(split):
    docs = [json.loads(l) for l in open(ROOT / f"data/processed/{split}_docs.jsonl", encoding="utf-8")]
    qs = [json.loads(l) for l in open(ROOT / f"data/processed/{split}_questions.jsonl", encoding="utf-8")]
    return docs, qs


def run_config(cfg, docs, sent_emb, q_emb, qs, emb: Embedder):
    t0 = time.perf_counter()
    chunks = []  # (doc_index, [global sentence keys])
    for di, d in enumerate(docs):
        n = len(d["sentences"])
        kw = {k: v for k, v in cfg.items() if k != "chunker"}
        groups = CHUNKERS[cfg["chunker"]](n_sent=n, emb=sent_emb[di], **kw)
        chunks += [(di, g) for g in groups]
    chunk_time = time.perf_counter() - t0
    texts = [" ".join(docs[di]["sentences"][i] for i in g) for di, g in chunks]
    t1 = time.perf_counter()
    C = emb.passages(texts)
    embed_time = time.perf_counter() - t1

    art_index = {d["article_id"]: i for i, d in enumerate(docs)}
    chunk_doc = np.array([di for di, _ in chunks])
    chunk_sets = [set(g) for _, g in chunks]
    chunk_words = np.array([len(t.split()) for t in texts])
    sent_words = [[len(s.split()) for s in d["sentences"]] for d in docs]

    scores = q_emb @ C.T
    top = np.argsort(-scores, axis=1)[:, :50]
    m = {f"doc_f1@{k}": 0.0 for k in KS} | {f"ev_f1@{k}": 0.0 for k in KS} | \
        {f"ev_hit@{k}": 0.0 for k in KS} | {f"ev_hit@{b}w": 0.0 for b in BUDGETS} | {"ev_mrr": 0.0}
    per_q = []
    for qi, q in enumerate(qs):
        di = art_index[q["article_id"]]
        ev = set(q["evidence_sent_ids"])
        ranked = top[qi]
        for k in KS:
            r = ranked[:k]
            same = chunk_doc[r] == di
            p = same.mean()
            m[f"doc_f1@{k}"] += 0 if p == 0 else 2 * p * 1 / (p + 1)
            has_ev = [same[j] and bool(chunk_sets[c] & ev) for j, c in enumerate(r)]
            covered = set().union(*[chunk_sets[c] & ev for j, c in enumerate(r) if same[j]]) if any(has_ev) else set()
            P, R = np.mean(has_ev), len(covered) / len(ev)
            m[f"ev_f1@{k}"] += 0 if P + R == 0 else 2 * P * R / (P + R)
            m[f"ev_hit@{k}"] += float(covered == ev)
        for rank, c in enumerate(ranked[:10]):
            if chunk_doc[c] == di and chunk_sets[c] & ev:
                m["ev_mrr"] += 1 / (rank + 1)
                break
        # budget-matched: read retrieved text (unique sentences, rank order) word by word;
        # hit if every evidence sentence ends within the first B words.
        seen, words, ev_end = set(), 0, {}
        for c in ranked:
            for s in chunks[c][1]:
                key = (chunk_doc[c], s)
                if key in seen:
                    continue
                seen.add(key)
                words += sent_words[chunk_doc[c]][s]
                if chunk_doc[c] == di and s in ev and s not in ev_end:
                    ev_end[s] = words
            if len(ev_end) == len(ev) or words > max(BUDGETS):
                break
        last = max(ev_end.values()) if len(ev_end) == len(ev) else float("inf")
        for b in BUDGETS:
            m[f"ev_hit@{b}w"] += float(last <= b)
        per_q.append([float(last <= b) for b in BUDGETS])
    n = len(qs)
    m = {k: round(100 * v / n, 2) for k, v in m.items()}
    m.update({
        "config": config_name(cfg), **{f"cfg_{k}": v for k, v in cfg.items()},
        "n_chunks": len(chunks), "sent_per_chunk": round(float(np.mean([len(g) for _, g in chunks])), 2),
        "words_per_chunk": round(float(chunk_words.mean()), 1),
        "noncontiguous_share": round(float(np.mean([g[-1] - g[0] + 1 != len(g) for _, g in chunks])), 3),
        "chunk_time_s": round(chunk_time, 3), "chunk_embed_time_s": round(embed_time, 2),
        "needs_sentence_embeddings": NEEDS_EMBEDDINGS[cfg["chunker"]], "n_questions": n,
    })
    return m, np.array(per_q, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", required=True, choices=["tune", "test"])
    ap.add_argument("--configs", help="JSON list of configs (default: full grid)")
    ap.add_argument("--max-questions", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--data-tag", default="", help="e.g. '_naive' to use {split}_naive_docs.jsonl")
    ap.add_argument("--dump", action="store_true", help="save per-question hits to results/perq_*.npz")
    a = ap.parse_args()

    docs, qs = load(a.split + a.data_tag)
    if a.max_questions and len(qs) > a.max_questions:
        qs = random.Random(0).sample(qs, a.max_questions)
    cfgs = json.loads(Path(a.configs).read_text()) if a.configs else config_grid()
    emb = Embedder(a.model, ROOT / "results/cache")
    out = Path(a.out or ROOT / f"results/{a.model}_{a.split}{a.data_tag}.jsonl")
    dumps = {}
    out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    sent_emb = [emb.passages(d["sentences"]) for d in docs]
    sent_time = time.perf_counter() - t0
    q_emb = emb.queries([q["question"] for q in qs])
    emb.save()
    print(f"[{a.model}/{a.split}] {len(docs)} docs, {len(qs)} questions, "
          f"sentence-embedding pass {sent_time:.1f}s", flush=True)

    done = set()
    if out.exists():
        done = {json.loads(l)["config"] for l in open(out, encoding="utf-8")}
    for cfg in cfgs:
        if config_name(cfg) in done:
            continue
        m, per_q = run_config(cfg, docs, sent_emb, q_emb, qs, emb)
        dumps[config_name(cfg)] = per_q
        m.update(model=a.model, split=a.split, sentence_embed_time_s=round(sent_time, 2))
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(m, ensure_ascii=False) + "\n")
        emb.save()
        print(f"  {m['config']:<45} ev_hit@200w={m['ev_hit@200w']:6.2f} ev_f1@5={m['ev_f1@5']:6.2f} "
              f"doc_f1@5={m['doc_f1@5']:6.2f} chunks={m['n_chunks']} words/chunk={m['words_per_chunk']}",
              flush=True)
    if a.dump and dumps:
        np.savez_compressed(out.with_name("perq_" + out.stem + ".npz"),
                            qids=np.array([q["qid"] for q in qs]), budgets=np.array(BUDGETS), **dumps)


if __name__ == "__main__":
    main()
