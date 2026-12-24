"""Step 1: inspect the UQA dataset (Urdu SQuAD 2.0).

Answers: how big is it, are article titles kept, how long are paragraphs
and articles (in sentences), and does the Urdu sentence mark '۔' work for splitting.
"""
import glob
import re
import sys

import pandas as pd
import pyarrow as pa

RAW = sys.argv[1]  # path to data/raw/UQA

# 1. The HF-format validation split (Arrow file)
with pa.memory_map(f"{RAW}/UQA/validation/data-00000-of-00001.arrow") as src:
    try:
        tbl = pa.ipc.open_stream(src).read_all()
    except pa.ArrowInvalid:
        tbl = pa.ipc.open_file(src).read_all()
val = tbl.to_pandas()
print("=== UQA/validation (arrow) ===")
print("rows:", len(val), "| columns:", list(val.columns))
print(val.iloc[0].to_dict())

# 2. The per-article CSV files in SQuAD-UR
for split in ["dev-v2.0", "train-v2.0"]:
    files = glob.glob(f"{RAW}/SQuAD-UR/{split}/*.csv")
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    print(f"\n=== SQuAD-UR/{split} ===")
    print("csv files:", len(files), "| rows (questions):", len(df))
    print("columns:", list(df.columns))
    print("unanswerable share:", round(df["is_impossible"].astype(str).eq("True").mean(), 3))
    n_articles = df["data_num"].nunique()
    paras = df.drop_duplicates(["data_num", "paragraph_num"])
    print("articles:", n_articles, "| unique paragraphs:", len(paras))

    # sentence counts using Urdu full stop / question mark / exclamation
    split_re = re.compile(r"(?<=[۔؟!?])\s+")
    paras = paras.assign(n_sent=paras["context"].astype(str).map(lambda t: len(split_re.split(t.strip()))))
    print("sentences per paragraph: mean %.1f, median %d, max %d"
          % (paras.n_sent.mean(), paras.n_sent.median(), paras.n_sent.max()))
    art = paras.groupby("data_num").agg(title=("title", "first"), n_para=("paragraph_num", "nunique"),
                                        n_sent=("n_sent", "sum"))
    print("paragraphs per article: mean %.1f, min %d, max %d"
          % (art.n_para.mean(), art.n_para.min(), art.n_para.max()))
    print("sentences per article (joined): mean %.1f, median %d, min %d, max %d"
          % (art.n_sent.mean(), art.n_sent.median(), art.n_sent.min(), art.n_sent.max()))
    print("sample titles:", art.title.head(8).tolist())
    print("contexts with answer marker '••':", round(df["context"].astype(str).str.contains("••").mean(), 3))
    print("'review' column values:", df["review"].value_counts().to_dict())
