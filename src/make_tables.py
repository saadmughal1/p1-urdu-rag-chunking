"""Generate LaTeX tables for the paper directly from result files (no hand-copied numbers).

Usage: python make_tables.py RESULTS_DIR OUT_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np

R, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
MODELS = [("minilm", "MiniLM-L12 (118M)"), ("e5-small", "mE5-small (118M)"), ("e5-base", "mE5-base (278M)"),
          ("e5-large", "mE5-large (560M)"), ("bge-m3", "BGE-M3 (568M)"), ("qwen3-0.6b", "Qwen3-Emb-0.6B")]
FAMS = [("fixed", "Fixed"), ("breakpoint", "Breakpoint"), ("clustering", "Clustering")]
DEFAULT = "fixed(size=3,overlap=0)"


def rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")] if path.exists() else []


def short(cfg):
    c = cfg["cfg_chunker"]
    if c == "fixed":
        return f"{cfg['cfg_size']}s" + (f"+{cfg['cfg_overlap']}" if cfg.get("cfg_overlap") else "")
    if c == "breakpoint":
        return f"{cfg['cfg_kind'][:4]} {cfg['cfg_value']:g}"
    return f"$\\lambda$={cfg['cfg_lam']:g}, $\\le${cfg['cfg_max_size']}s"


def best_by_family(test_rows, best_cfgs):
    out = {}
    for fam, _ in FAMS:
        names = [r for r in test_rows if r["cfg_chunker"] == fam and r["config"] != DEFAULT] or \
                [r for r in test_rows if r["cfg_chunker"] == fam]
        out[fam] = names[0] if names else None
    return out


# ---------- Table 1: retrieval (budget-matched hit@200w, plus base-paper ev_f1@5) ----------
lines = [r"\begin{table*}[t]\centering\small{", r"\begin{tabular}{l ccc c | ccc}", r"\toprule",
         r" & \multicolumn{4}{c|}{Evidence Hit@200 words (\%) $\uparrow$} & \multicolumn{3}{c}{Evidence F1@5 (\%), base-paper metric} \\",
         r"Embedding model & Fixed & Breakpoint & Clustering & Fixed-3 (default) & Fixed & Breakpoint & Clustering \\", r"\midrule"]
summary = {}
for key, label in MODELS:
    t = rows(R / f"{key}_test.jsonl")
    if not t:
        continue
    fam = best_by_family(t, None)
    default = next((r for r in t if r["config"] == DEFAULT), None)
    hits = {f: fam[f]["ev_hit@200w"] for f, _ in FAMS if fam[f]}
    top = max(hits.values())
    cells = []
    for f, _ in FAMS:
        v = hits[f]
        cells.append((r"\textbf{%.1f}" % v) if v == top else "%.1f" % v)
    f1 = [fam[f]["ev_f1@5"] for f, _ in FAMS]
    cells += ["%.1f" % default["ev_hit@200w"] if default else "--"] + ["%.1f" % v for v in f1]
    lines.append(f"{label} & " + " & ".join(cells[:3] + [cells[3]] + cells[4:]) + r" \\")
    summary[key] = {f: short(fam[f]) for f, _ in FAMS}
lines += [r"\bottomrule", r"\end{tabular}}",
          r"\caption{Retrieval on the UQA test articles (35 documents, 11,116 questions). For each chunker family, the "
          r"setting chosen on the separate tuning articles is shown. Best family per model in bold. Hit@200w: the evidence "
          r"sentence lies within the first 200 words of retrieved text (budget-matched, so it is comparable across chunk sizes).}",
          r"\label{tab:retrieval}", r"\end{table*}"]
(OUT / "tab_retrieval.tex").write_text("\n".join(lines))

# ---------- Table: chosen settings ----------
lines = [r"\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{4pt}{", r"\begin{tabular}{lccc}", r"\toprule",
         r"Model & Fixed & Breakpoint & Clustering \\", r"\midrule"]
for key, label in MODELS:
    if key in summary:
        s = summary[key]
        lines.append(f"{label.split(' (')[0]} & {s['fixed']} & {s['breakpoint']} & {s['clustering']} \\\\")
lines += [r"\bottomrule", r"\end{tabular}}",
          r"\caption{Settings selected on the tuning articles. ``3s+1'' = 3 sentences with 1-sentence overlap; "
          r"``perc 50'' = break at distances above the 50th percentile; $\lambda$ weights positional vs.\ semantic distance.}",
          r"\label{tab:settings}", r"\end{table}"]
(OUT / "tab_settings.tex").write_text("\n".join(lines))

# ---------- Table: answer generation (token F1 / EM, and LLM-judge accuracy if available) ----------
judge = {}
for p in [R / "judge_summary.jsonl", R / "judge_qwen25" / "summary_qwen25.jsonl"]:
    for r in rows(p):
        judge.setdefault(r["judge"], {})[(r["file"], r["condition"])] = r
ORDER = ["Qwen2.5-7B", "Qwen2.5-3B", "Qwen3-4B", "Phi-3.5", "Mistral"]
gen_files = sorted(R.glob("gen_*_B400.jsonl"),
                   key=lambda f: next((i for i, o in enumerate(ORDER) if o in f.name), len(ORDER)))
conds = [("none", "None"), ("fixed(size=2,overlap=0)", "Fixed"),
         ("breakpoint(kind=percentile,value=50)", "Breakpoint"),
         ("clustering(lam=0.75,max_size=3)", "Clustering"), ("fixed(size=3,overlap=0)", "Fixed-3"),
         ("oracle", "Gold")]
llm_rows = []


def nice(m):
    return (m.replace("-Instruct-2507", "").replace("-Instruct-v0.3", "-v0.3").replace("-Instruct", "")
             .replace("-instruct", ""))


for f in gen_files:
    g = {r["condition"]: r for r in rows(f)}
    if "oracle" not in g:
        continue
    name = f.name.replace("gen_", "").replace("_B400.jsonl", "")
    llm = name.split("_", 1)[1]
    llm_rows.append((llm, name, g))
judges = sorted(judge)
if llm_rows:
    head = "LLM & Metric & " + " & ".join(c[1] for c in conds) + r" \\"
    lines = [r"\begin{table*}[t]\centering\small\setlength{\tabcolsep}{5pt}{", r"\begin{tabular}{ll" + "c" * len(conds) + "}", r"\toprule", head,
             r"\midrule"]
    for llm, name, g in llm_rows:
        lines.append(f"{nice(llm)} & token F1 & " + " & ".join("%.1f" % g[c]["f1"] if c in g else "--" for c, _ in conds) + r" \\")
        for j in judges:
            vals = [judge[j].get((name + "_B400", c)) for c, _ in conds]
            if any(vals):
                jl = nice(j.split("/")[-1])
                lines.append(f" & judge ({jl}) & " + " & ".join("%.1f" % v["accuracy"] if v else "--" for v in vals) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}}",
              r"\caption{Answer generation on 1,000 test questions with BGE-M3 retrieval and a 400-word context budget. "
              r"Columns: no retrieval (None), the best setting of each chunker family, the default of three sentences "
              r"(Fixed-3), and the gold paragraph (Gold). "
              r"Token F1 is SQuAD-style after Urdu normalisation; judge = share of answers an LLM judge rated equivalent "
              r"to the reference.}", r"\label{tab:generation}", r"\end{table*}"]
    (OUT / "tab_generation.tex").write_text("\n".join(lines))

# ---------- Table: splitter ablation ----------
abl = []
for key, label in MODELS:
    u, n = rows(R / f"abl_urdu_{key}.jsonl"), rows(R / f"abl_naive_{key}.jsonl")
    if u and n:
        abl.append((label, u, n))
if abl:
    lines = [r"\begin{table}[t]\centering\small{", r"\begin{tabular}{lcc}", r"\toprule",
             r"Model & Urdu-aware & English-style \\", r"\midrule"]
    for label, u, n in abl:
        bu, bn = max(u, key=lambda r: r["ev_hit@200w"]), max(n, key=lambda r: r["ev_hit@200w"])
        lines.append(f"{label.split(' (')[0]} & {bu['ev_hit@200w']:.1f} ({short(bu)}) & {bn['ev_hit@200w']:.1f} ({short(bn)}) \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}",
              r"\caption{Sentence splitter ablation: best fixed-size result (Hit@200w, \%) when sentences are split on the "
              r"Urdu full stop (\ur{۔}) vs.\ an English-style splitter (``.'', ``?'', ``!'' only).}",
              r"\label{tab:splitter}", r"\end{table}"]
    (OUT / "tab_splitter.tex").write_text("\n".join(lines))

# ---------- Significance (paired bootstrap on per-question hits) ----------
sig = {}
for key, _ in MODELS:
    p = R / f"perq_rerun_{key}_test.npz"
    if not p.exists():
        continue
    z = np.load(p)
    names = [k for k in z.files if k not in ("qids", "budgets")]
    bi = list(z["budgets"]).index(200)
    best = max(names, key=lambda k: z[k][:, bi].mean())
    rng = np.random.default_rng(0)
    for k in names:
        if k == best:
            continue
        d = z[best][:, bi] - z[k][:, bi]
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        sig[f"{key}: {best} - {k}"] = [round(100 * float(d.mean()), 2), round(100 * float(np.percentile(bs, 2.5)), 2),
                                       round(100 * float(np.percentile(bs, 97.5)), 2)]
(OUT / "significance.json").write_text(json.dumps(sig, indent=1))
print("tables written:", sorted(p.name for p in OUT.iterdir()))
