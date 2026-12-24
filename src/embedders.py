"""Multilingual embedding models (all support Urdu), with an on-disk cache."""
import hashlib
import pickle
from pathlib import Path

import numpy as np

# name -> (HF model id, query prefix, passage prefix, extra encode kwargs for queries, max_seq_length)
MODELS = {
    "minilm":     ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "", "", {}, 128),
    "e5-small":   ("intfloat/multilingual-e5-small", "query: ", "passage: ", {}, 512),
    "e5-base":    ("intfloat/multilingual-e5-base", "query: ", "passage: ", {}, 512),
    "e5-large":   ("intfloat/multilingual-e5-large", "query: ", "passage: ", {}, 512),
    "bge-m3":     ("BAAI/bge-m3", "", "", {}, 1024),
    "qwen3-0.6b": ("Qwen/Qwen3-Embedding-0.6B", "", "", {"prompt_name": "query"}, 1024),
}


class Embedder:
    def __init__(self, name: str, cache_dir: Path, batch_size: int = 32):
        from sentence_transformers import SentenceTransformer
        self.name = name
        model_id, self.q_prefix, self.p_prefix, self.q_kwargs, max_len = MODELS[name]
        self.model = SentenceTransformer(model_id, device="cpu" if not _cuda() else "cuda")
        self.model.max_seq_length = max_len
        self.batch_size = batch_size
        self.cache_path = Path(cache_dir) / f"{name}.pkl"
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache = pickle.loads(self.cache_path.read_bytes()) if self.cache_path.exists() else {}
        self.n_encoded = 0  # texts actually sent through the model (cache misses)

    def _encode(self, texts: list[str], kind: str) -> np.ndarray:
        prefix = self.q_prefix if kind == "q" else self.p_prefix
        keys = [hashlib.sha1(f"{kind}|{t}".encode()).hexdigest() for t in texts]
        missing = sorted({k: t for k, t in zip(keys, texts) if k not in self.cache}.items())
        if missing:
            kw = self.q_kwargs if kind == "q" else {}
            vecs = self.model.encode([prefix + t for _, t in missing], batch_size=self.batch_size,
                                     normalize_embeddings=True, show_progress_bar=False, **kw)
            for (k, _), v in zip(missing, vecs):
                self.cache[k] = v.astype(np.float32)
            self.n_encoded += len(missing)
        return np.stack([self.cache[k] for k in keys]) if keys else np.zeros((0, 1), np.float32)

    def queries(self, texts):
        return self._encode(texts, "q")

    def passages(self, texts):
        return self._encode(texts, "p")

    def save(self):
        self.cache_path.write_bytes(pickle.dumps(self.cache))


def _cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False
