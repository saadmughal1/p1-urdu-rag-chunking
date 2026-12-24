"""Step 2: build natural long Urdu documents + question files from UQA (SQuAD-UR CSVs).

For each article: one canonical translation per paragraph (UQA translated each question's
paragraph separately), paragraphs joined in original order, split into sentences.
For each answerable question: locate its answer in the canonical paragraph and record the
evidence sentence(s) containing it.

Usage: python build_dataset.py RAW_UQA_DIR OUT_DIR
Outputs: {split}_docs.jsonl, {split}_questions.jsonl, build_stats.json
  split = test  (UQA dev, all 35 articles)
          tune  (30 random UQA train articles, seed 13) — for choosing chunker settings
"""
import glob
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from urdu_text import ANSWER_MARK, naive_split, normalise  # noqa: E402
import urdu_text  # noqa: E402
split_sentences = urdu_text.split_sentences

SEED, N_TUNE_ARTICLES = 13, 30


def answer_from_marked(ctx: str):
    """Return (answer_text, relative_position 0..1) from a context with ••answer•• markers."""
    ctx = str(ctx)
    i = ctx.find(ANSWER_MARK)
    j = ctx.find(ANSWER_MARK, i + len(ANSWER_MARK)) if i >= 0 else -1
    if i < 0 or j < 0:
        return None, None
    ans = normalise(ctx[i + len(ANSWER_MARK):j])
    return (ans or None), i / max(len(ctx), 1)


def span_to_sent_ids(text: str, sents: list[str], pos: int, length: int) -> list[int]:
    """Indices of sentences (substrings of text, in order) overlapping text[pos:pos+length]."""
    ids, cursor = [], 0
    for si, s in enumerate(sents):
        s_start = text.find(s, cursor)
        if s_start < 0:
            continue
        s_end = s_start + len(s)
        cursor = s_end
        if s_start < pos + length and pos < s_end:
            ids.append(si)
    return ids


def char_ngrams(s: str, n: int = 3) -> set:
    s = s.replace(" ", "")
    return {s[i:i + n] for i in range(max(len(s) - n + 1, 1))}


MIN_ALIGN_SIM = 0.35


def align(own_sents, own_ids, canon_sents):
    """Map answer-sentence ids from another translation onto canonical sentences."""
    if not own_ids:
        return [], None
    if len(own_sents) == len(canon_sents):
        # same sentence count: map by position, but sanity-check similarity
        sims = [jaccard(own_sents[i], canon_sents[i]) for i in own_ids]
        if min(sims) >= MIN_ALIGN_SIM / 2:
            return own_ids, "aligned_index"
    out = []
    for i in own_ids:
        best = max(range(len(canon_sents)), key=lambda c: jaccard(own_sents[i], canon_sents[c]))
        if jaccard(own_sents[i], canon_sents[best]) < MIN_ALIGN_SIM:
            return [], None
        out.append(best)
    return sorted(set(out)), "aligned_similarity"


def jaccard(a: str, b: str) -> float:
    A, B = char_ngrams(a), char_ngrams(b)
    return len(A & B) / max(len(A | B), 1)


def build(files: list[str], split: str, stats: dict, OUT: Path):
    docs, questions = [], []
    st = Counter()
    for f in sorted(files, key=lambda p: int(Path(p).stem)):
        df = pd.read_csv(f)
        df = df[~df["review"].astype(str).eq("True")]          # drop rows UQA flagged for review
        if df.empty:
            continue
        art_id = f"{split}-{int(df['data_num'].iloc[0])}"
        title = normalise(df["title"].iloc[0]).replace("_", " ")
        sentences, para_of_sent = [], []
        para_sent_ranges = {}
        for p_num, g in df.groupby("paragraph_num", sort=True):
            variants = g["context"].map(normalise)
            canon = Counter(variants).most_common(1)[0][0]      # most frequent translation
            sents = split_sentences(canon)
            start = len(sentences)
            sentences.extend(sents)
            para_of_sent.extend([int(p_num)] * len(sents))
            para_sent_ranges[int(p_num)] = (start, len(sentences), canon, sents)

            for r in g.itertuples():
                st["questions_total"] += 1
                if str(r.is_impossible) == "True":
                    st["unanswerable_skipped"] += 1
                    continue
                ans, rel = answer_from_marked(r.context)
                if not ans:
                    st["no_marker"] += 1
                    continue
                # (a) answer text found in canonical paragraph -> exact char-span mapping
                occ, k = [], canon.find(ans)
                while k >= 0:
                    occ.append(k)
                    k = canon.find(ans, k + 1)
                ev, method = [], None
                if occ:
                    pos = min(occ, key=lambda o: abs(o / max(len(canon), 1) - rel))
                    ev = span_to_sent_ids(canon, sents, pos, len(ans))
                    method = "exact"
                if not ev:
                    # (b) translation differs: find the answer sentence in the question's own
                    # translation, then align it to the canonical sentence
                    own = normalise(r.context)
                    own_sents = split_sentences(own)
                    pos_own = own.find(ans)
                    own_ids = span_to_sent_ids(own, own_sents, pos_own, len(ans)) if pos_own >= 0 else []
                    ev, method = align(own_sents, own_ids, sents)
                if not ev:
                    st["evidence_not_found"] += 1
                    continue
                st[f"evidence_{method}"] += 1
                st["answerable_kept"] += 1
                questions.append({
                    "qid": r.id, "article_id": art_id, "question": normalise(r.question),
                    "answer": ans, "paragraph_num": int(p_num),
                    "evidence_sent_ids": [start + e for e in ev], "evidence_method": method,
                })
        docs.append({"article_id": art_id, "title": title, "sentences": sentences,
                     "paragraph_of_sentence": para_of_sent})
    stats[split] = dict(st, articles=len(docs), sentences=sum(len(d["sentences"]) for d in docs))
    with open(OUT / f"{split}_docs.jsonl", "w", encoding="utf-8") as fh:
        for d in docs:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    with open(OUT / f"{split}_questions.jsonl", "w", encoding="utf-8") as fh:
        for q in questions:
            fh.write(json.dumps(q, ensure_ascii=False) + "\n")



if __name__ == "__main__":
    RAW, OUT = Path(sys.argv[1]), Path(sys.argv[2])
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {}
    if len(sys.argv) > 3 and sys.argv[3] == "naive":   # ablation: English-style splitter
        split_sentences = naive_split
        build(glob.glob(str(RAW / "SQuAD-UR/dev-v2.0/*.csv")), "test_naive", stats, OUT)
        (OUT / "build_stats_naive.json").write_text(json.dumps(stats, indent=2))
        print(json.dumps(stats, indent=2))
        sys.exit(0)
    build(glob.glob(str(RAW / "SQuAD-UR/dev-v2.0/*.csv")), "test", stats, OUT)
    train_files = sorted(glob.glob(str(RAW / "SQuAD-UR/train-v2.0/*.csv")), key=lambda p: int(Path(p).stem))
    random.Random(SEED).shuffle(train_files)
    build(train_files[:N_TUNE_ARTICLES], "tune", stats, OUT)
    (OUT / "build_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
