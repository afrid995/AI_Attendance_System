from __future__ import annotations
from typing import Tuple, List
import numpy as np

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover
    faiss = None


class FaissHelper:
    def __init__(self) -> None:
        if faiss is None:
            raise RuntimeError("faiss not available; install faiss-cpu and enable USE_FAISS=1")
        self.index = None
        self.ids: List[int] = []

    def build(self, embeddings: np.ndarray) -> None:
        if embeddings.size == 0:
            self.index = None
            self.ids = []
            return
        dim = embeddings.shape[1]
        # Cosine similarity via inner product on normalized vectors
        xb = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9)
        index = faiss.IndexFlatIP(dim)
        index.add(xb.astype(np.float32))
        self.index = index
        self.ids = list(range(xb.shape[0]))

    def search(self, queries: np.ndarray, topk: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        if self.index is None or queries.size == 0:
            return np.empty((0, topk), dtype=np.int64), np.empty((0, topk), dtype=np.float32)
        q = queries / (np.linalg.norm(queries, axis=1, keepdims=True) + 1e-9)
        scores, idxs = self.index.search(q.astype(np.float32), topk)
        return idxs, scores
