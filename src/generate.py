"""Answer generation: retrieve Urdu context with a chunker + embedder, then ask a small open LLM.

Usage (GPU recommended, e.g. Kaggle T4):
  python generate.py --embed e5-large --configs results/best_e5-large.json \
                     --llm Qwen/Qwen2.5-7B-Instruct --n 1000 --budget 400
Conditions written per config: retrieved context (budget B words). Plus two reference runs:
  oracle  = the gold paragraph (upper bound),  none = no context (lower bound).
Scores: SQuAD-style token F1 and exact match after Urdu normalisation, and "contains" (gold answer
appears in the model's answer).
"""
import argparse
import json
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from chunkers import CHUNKERS, config_name  # noqa: E402
from embedders import Embedder  # noqa: E402
from evaluate import ROOT, load  # noqa: E402

PROMPT = ("نیچے دیے گئے متن کی مدد سے سوال کا جواب دیں۔ جواب صرف چند الفاظ میں، اردو میں دیں۔"
          " اگر متن میں جواب نہ ہو تو اپنے علم سے مختصر جواب دیں۔\n\nمتن:\n{ctx}\n\nسوال: {q}\nجواب:")
PROMPT_NONE = "سوال کا جواب صرف چند الفاظ میں، اردو میں دیں۔\n\nسوال: {q}\nجواب:"
_PUNCT = re.compile(r"[\u0600-\u060F\u061B-\u061F\u066A-\u066D\u06D4!-/:-@\[-`{-~،۔؟]")


def norm_answer(s: str) -> list[str]:
    s = unicodedata.normalize("NFC", s).lower()
    s = _PUNCT.sub(" ", s)
    return s.split()


def f1_em(pred: str, gold: str):
    p, g = norm_answer(pred), norm_answer(gold)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    f1 = 0.0 if same == 0 else 2 * same / (len(p) + len(g))
    return f1, float(p == g), float(" ".join(g) in " ".join(p)) if g else 0.0


def build_context(cfg, docs, emb, qs, budget):
    sent_emb = [emb.passages(d["sentences"]) for d in docs]
    chunks = []
    for di, d in enumerate(docs):
        kw = {k: v for k, v in cfg.items() if k != "chunker"}
        chunks += [(di, g) for g in CHUNKERS[cfg["chunker"]](n_sent=len(d["sentences"]), emb=sent_emb[di], **kw)]
    texts = [" ".join(docs[di]["sentences"][i] for i in g) for di, g in chunks]
    C = emb.passages(texts)
    Q = emb.queries([q["question"] for q in qs])
    top = np.argsort(-(Q @ C.T), axis=1)[:, :50]
    out = []
    for qi in range(len(qs)):
        parts, words = [], 0
        for c in top[qi]:
            if words >= budget:
                break
            parts.append(texts[c])
            words += len(texts[c].split())
        ctx = " ".join(" ".join(parts).split()[:budget])  # hard cut at B words
        out.append(ctx)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed", required=True)
    ap.add_argument("--configs", required=True)
    ap.add_argument("--llm", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--budget", type=int, default=400)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    docs, qs = load("test")
    qs = random.Random(0).sample(qs, min(a.n, len(qs)))
    emb = Embedder(a.embed, ROOT / "results/cache")
    tok = AutoTokenizer.from_pretrained(a.llm)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    llm = AutoModelForCausalLM.from_pretrained(a.llm, torch_dtype=torch.float16, device_map="auto")

    def run_batch(batch):
        msgs = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                        add_generation_prompt=True) for p in batch]
        enc = tok(msgs, return_tensors="pt", padding=True).to(llm.device)
        with torch.no_grad():
            gen = llm.generate(**enc, max_new_tokens=32, do_sample=False)
        return [tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for g in gen]

    def ask(prompts):
        outs = []
        for i in range(0, len(prompts), a.batch):
            batch = prompts[i:i + a.batch]
            try:
                outs += run_batch(batch)
            except torch.OutOfMemoryError:
                # long Urdu prompts (many tokens for some tokenizers): retry one prompt at a time
                torch.cuda.empty_cache()
                for p in batch:
                    outs += run_batch([p])
                    torch.cuda.empty_cache()
        return outs

    art = {d["article_id"]: d for d in docs}
    conditions = {"none": [PROMPT_NONE.format(q=q["question"]) for q in qs]}
    oracle = []
    for q in qs:
        d = art[q["article_id"]]
        para = [s for s, p in zip(d["sentences"], d["paragraph_of_sentence"]) if p == q["paragraph_num"]]
        oracle.append(PROMPT.format(ctx=" ".join(para), q=q["question"]))
    conditions["oracle"] = oracle
    for cfg in json.loads(Path(a.configs).read_text()):
        ctxs = build_context(cfg, docs, emb, qs, a.budget)
        conditions[config_name(cfg)] = [PROMPT.format(ctx=c, q=q["question"]) for c, q in zip(ctxs, qs)]
    emb.save()

    llm_tag = a.llm.split("/")[-1]
    out = ROOT / f"results/gen_{a.embed}_{llm_tag}_B{a.budget}.jsonl"
    detail = ROOT / f"results/gen_{a.embed}_{llm_tag}_B{a.budget}_answers.jsonl"
    with open(out, "w", encoding="utf-8") as fo, open(detail, "w", encoding="utf-8") as fd:
        for name, prompts in conditions.items():
            preds = ask(prompts)
            scores = np.array([f1_em(p, q["answer"]) for p, q in zip(preds, qs)])
            row = {"condition": name, "embed": a.embed, "llm": a.llm, "budget": a.budget, "n": len(qs),
                   "f1": round(100 * scores[:, 0].mean(), 2), "em": round(100 * scores[:, 1].mean(), 2),
                   "contains": round(100 * scores[:, 2].mean(), 2)}
            fo.write(json.dumps(row, ensure_ascii=False) + "\n")
            fo.flush()
            for p, q in zip(preds, qs):
                fd.write(json.dumps({"condition": name, "qid": q["qid"], "question": q["question"],
                                     "gold": q["answer"], "pred": p}, ensure_ascii=False) + "\n")
            print(row, flush=True)


if __name__ == "__main__":
    main()
