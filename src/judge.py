"""LLM-as-judge for Urdu answers: is the predicted answer the same as the gold answer?

Token F1 is too strict for Urdu (synonyms such as معاشی/اقتصادی, inflections such as چینی/چینیوں,
and different translations of the same answer). The judge accepts answers that mean the same thing.

Usage: python judge.py --judge Qwen/Qwen2.5-7B-Instruct results/gen_*_answers.jsonl
Writes results/judged_<name>.jsonl (per answer) and results/judge_summary.jsonl (per condition).
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PROMPT = """You are grading answers to Urdu reading-comprehension questions.
Question: {q}
Reference answer: {gold}
Model answer: {pred}

Does the model answer give the same answer as the reference? Accept synonyms, different spellings,
different word forms (e.g. plural/oblique case), digits vs. number words, and extra words, as long as
the core answer is correct. Reject answers that are wrong, missing, or only partially overlap.
Reply with exactly one word: YES or NO."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--judge", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.judge)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    llm = AutoModelForCausalLM.from_pretrained(a.judge, torch_dtype=torch.float16, device_map="auto")
    yes_ids = {tok.encode(w, add_special_tokens=False)[0] for w in ["YES", "Yes", " YES", " Yes"]}
    no_ids = {tok.encode(w, add_special_tokens=False)[0] for w in ["NO", "No", " NO", " No"]}

    def judge(rows):
        out = []
        for i in range(0, len(rows), a.batch):
            msgs = [tok.apply_chat_template(
                [{"role": "user", "content": PROMPT.format(q=r["question"], gold=r["gold"], pred=r["pred"])}],
                tokenize=False, add_generation_prompt=True) for r in rows[i:i + a.batch]]
            enc = tok(msgs, return_tensors="pt", padding=True).to(llm.device)
            with torch.no_grad():
                logits = llm(**enc).logits[:, -1, :].float()
            p_yes = torch.logsumexp(logits[:, list(yes_ids)], 1)
            p_no = torch.logsumexp(logits[:, list(no_ids)], 1)
            out += (p_yes > p_no).tolist()
        return out

    summary = ROOT / "results/judge_summary.jsonl"
    for f in a.files:
        rows = [json.loads(l) for l in open(f, encoding="utf-8")]
        verdicts = judge(rows)
        name = Path(f).name.replace("gen_", "").replace("_answers.jsonl", "")
        with open(ROOT / f"results/judged_{name}.jsonl", "w", encoding="utf-8") as fo:
            for r, v in zip(rows, verdicts):
                fo.write(json.dumps({**r, "judge_correct": bool(v)}, ensure_ascii=False) + "\n")
        rng = np.random.default_rng(0)
        for cond in dict.fromkeys(r["condition"] for r in rows):
            v = np.array([x for r, x in zip(rows, verdicts) if r["condition"] == cond], dtype=float)
            bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(1000)]
            row = {"file": name, "condition": cond, "judge": a.judge, "n": len(v),
                   "accuracy": round(float(100 * v.mean()), 2),
                   "ci95": [round(float(100 * np.percentile(bs, 2.5)), 2), round(float(100 * np.percentile(bs, 97.5)), 2)]}
            with open(summary, "a", encoding="utf-8") as fs:
                fs.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(row, flush=True)


if __name__ == "__main__":
    main()
