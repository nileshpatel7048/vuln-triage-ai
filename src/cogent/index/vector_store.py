"""Pluggable dense-vector backends behind one `search()` interface.

Two implementations, selected by config (`retriever_backend`):

* MemoryVectorStore — exact brute-force cosine over a NumPy matrix. The right
  default at this corpus size (~1k-12k chunks): sub-millisecond, no approximation,
  no external process.
* FaissVectorStore — FAISS HNSW (approximate NN). The same interface, exercised by
  a real second implementation, so the "we can scale out" claim is demonstrated
  rather than asserted. HNSW graph is rebuilt from the persisted vectors on load
  (instant at this size); for very large corpora `faiss.write_index` could persist
  the graph directly.

Both filter on `allowed_ids` (a set of chunk ids) so metadata pre-filtering is
backend-agnostic. Vectors are L2-normalized, so inner product == cosine.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np


class VectorBackend(Protocol):
    ids: list[str]

    def search(
        self, query_vec: np.ndarray, k: int, allowed_ids: set[str] | None = None
    ) -> list[tuple[str, float]]: ...

    def __len__(self) -> int: ...


class MemoryVectorStore:
    """Exact cosine via normalized dot product."""

    def __init__(self, vectors: np.ndarray, ids: list[str]):
        assert vectors.shape[0] == len(ids)
        self.vectors = vectors
        self.ids = ids
        self._id_to_row = {cid: i for i, cid in enumerate(ids)}

    def search(self, query_vec, k, allowed_ids=None):
        sims = self.vectors @ query_vec
        if allowed_ids is not None:
            rows = [self._id_to_row[c] for c in allowed_ids if c in self._id_to_row]
            mask = np.full(sims.shape[0], -np.inf, dtype=np.float32)
            if rows:
                mask[np.asarray(rows, dtype=np.int64)] = sims[rows]
            sims = mask
        k = min(k, sims.shape[0])
        if k <= 0:
            return []
        idx = np.argpartition(-sims, k - 1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        return [(self.ids[i], float(sims[i])) for i in idx if np.isfinite(sims[i])]

    def __len__(self):
        return len(self.ids)


class FaissVectorStore:
    """FAISS HNSW (approximate) with the same interface.

    Filtering strategy: HNSW subset search is awkward, so we over-fetch and
    post-filter to `allowed_ids`. The over-fetch factor keeps recall high when a
    filter is narrow.
    """

    def __init__(self, vectors: np.ndarray, ids: list[str],
                 hnsw_m: int = 32, ef_search: int = 64):
        # macOS-only: faiss-cpu and torch each bundle an OpenMP runtime; loading
        # both aborts unless duplicates are allowed. This does not occur on the
        # Linux deployment target (single OpenMP). We scope the flag to the faiss
        # import and verify correctness against the exact backend in tests/eval.
        import os

        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        import faiss

        assert vectors.shape[0] == len(ids)
        self.ids = ids
        self._id_to_row = {cid: i for i, cid in enumerate(ids)}
        dim = vectors.shape[1]
        index = faiss.IndexHNSWFlat(dim, hnsw_m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efSearch = ef_search
        index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        self._index = index

    def search(self, query_vec, k, allowed_ids=None):
        fetch = k if allowed_ids is None else min(len(self.ids), max(k * 10, 50))
        q = np.ascontiguousarray(query_vec.reshape(1, -1), dtype=np.float32)
        scores, idxs = self._index.search(q, fetch)
        out = []
        for score, i in zip(scores[0], idxs[0]):
            if i < 0:
                continue
            cid = self.ids[i]
            if allowed_ids is not None and cid not in allowed_ids:
                continue
            out.append((cid, float(score)))
            if len(out) >= k:
                break
        return out

    def __len__(self):
        return len(self.ids)


def build_vector_store(backend: str, vectors: np.ndarray, ids: list[str]) -> VectorBackend:
    if backend == "memory":
        return MemoryVectorStore(vectors, ids)
    if backend == "faiss":
        return FaissVectorStore(vectors, ids)
    raise ValueError(f"unknown retriever_backend: {backend!r} (expected 'memory' or 'faiss')")
