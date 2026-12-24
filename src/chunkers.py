"""The three chunkers from the base paper (Qu et al., NAACL 2025 Findings), adapted to Urdu.

Every chunker takes one document as a list of sentences (+ their L2-normalised embeddings)
and returns a list of chunks; each chunk is a sorted list of sentence indices.
"""
import math

import numpy as np


# ---------- 1. Fixed-size: N sentences per chunk, optional overlap ----------
def fixed_size(n_sent: int, size: int, overlap: int = 0, **_) -> list[list[int]]:
    step = max(size - overlap, 1)
    chunks = []
    for start in range(0, n_sent, step):
        chunks.append(list(range(start, min(start + size, n_sent))))
        if start + size >= n_sent:
            break
    return chunks


# ---------- 2. Breakpoint-based semantic: cut where neighbouring sentences differ ----------
def breakpoint(n_sent: int, emb: np.ndarray, kind: str, value: float, **_) -> list[list[int]]:
    """kind in {percentile, std, iqr, gradient} (same threshold types as LangChain SemanticChunker)."""
    if n_sent < 2:
        return [list(range(n_sent))]
    d = 1.0 - np.sum(emb[:-1] * emb[1:], axis=1)          # cosine distance between neighbours
    if kind == "percentile":
        score, thr = d, np.percentile(d, value)
    elif kind == "std":
        score, thr = d, d.mean() + value * d.std()
    elif kind == "iqr":
        q1, q3 = np.percentile(d, [25, 75])
        score, thr = d, d.mean() + value * (q3 - q1)
    elif kind == "gradient":
        score = np.gradient(d) if len(d) > 1 else d
        thr = np.percentile(score, value)
    else:
        raise ValueError(kind)
    chunks, cur = [], [0]
    for i in range(1, n_sent):
        if score[i - 1] > thr:
            chunks.append(cur)
            cur = []
        cur.append(i)
    chunks.append(cur)
    return chunks


# ---------- 3. Clustering-based semantic: group sentences close in meaning AND position ----------
def clustering(n_sent: int, emb: np.ndarray, lam: float, max_size: int,
               stop_dist: float = 0.5, **_) -> list[list[int]]:
    """Single-linkage agglomerative clustering with a max chunk size (base paper, Eq. 1-3):
    d(a,b) = lam * |a-b|/n + (1-lam) * (1 - max(cos(a,b), 0)). Chunks may be non-contiguous."""
    if n_sent < 2:
        return [list(range(n_sent))]
    idx = np.arange(n_sent)
    d_pos = np.abs(idx[:, None] - idx[None, :]) / n_sent
    d_cos = 1.0 - np.clip(emb @ emb.T, 0.0, None)
    dist = lam * d_pos + (1 - lam) * d_cos
    iu = np.triu_indices(n_sent, k=1)
    order = np.argsort(dist[iu], kind="stable")

    parent, size = list(range(n_sent)), [1] * n_sent

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    target_min_chunks = math.ceil(n_sent / max_size)
    n_clusters = n_sent
    for o in order:
        a, b = int(iu[0][o]), int(iu[1][o])
        if dist[a, b] > stop_dist or n_clusters <= target_min_chunks:
            break
        ra, rb = find(a), find(b)
        if ra == rb or size[ra] + size[rb] > max_size:
            continue
        parent[rb] = ra
        size[ra] += size[rb]
        n_clusters -= 1
    groups: dict[int, list[int]] = {}
    for i in range(n_sent):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: g[0])


CHUNKERS = {"fixed": fixed_size, "breakpoint": breakpoint, "clustering": clustering}
NEEDS_EMBEDDINGS = {"fixed": False, "breakpoint": True, "clustering": True}


def config_grid() -> list[dict]:
    """Hyper-parameter grid searched on the tuning split."""
    grid = []
    for size in [2, 3, 5, 8, 12]:
        for overlap in ([0, 1] if size > 2 else [0]):
            grid.append({"chunker": "fixed", "size": size, "overlap": overlap})
    for kind, values in [("percentile", [50, 70, 90, 95]), ("std", [1, 1.5, 2]),
                         ("iqr", [0.5, 1, 1.5]), ("gradient", [70, 90, 95])]:
        for v in values:
            grid.append({"chunker": "breakpoint", "kind": kind, "value": v})
    for lam in [0.0, 0.25, 0.5, 0.75]:
        for max_size in [3, 5, 8]:
            grid.append({"chunker": "clustering", "lam": lam, "max_size": max_size})
    return grid


def config_name(cfg: dict) -> str:
    return cfg["chunker"] + "(" + ",".join(f"{k}={v}" for k, v in cfg.items() if k != "chunker") + ")"
