"""Hybrid retriever: BM25 (lexical) + dense (semantic) fused with RRF.

One shared index over one chunked corpus. Each workflow uses as much of it as it
needs:
  * blast radius / prioritization -> metadata joins, retrieval optional
  * remediation / asset mitigation -> full hybrid retrieval + rerank

`mode` toggles bm25 / dense / hybrid so the tradeoff is demonstrable rather than
asserted. Reciprocal Rank Fusion (RRF) is used instead of score normalization
because BM25 and cosine live on different scales; RRF only needs the rank order,
which makes the fusion robust and parameter-light.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from ..config import get_settings
from ..data.loaders import Corpus
from ..models import Chunk, RetrievedChunk
from .bm25_store import BM25Store
from .chunking import build_chunks
from .embeddings import embed_documents, embed_query
from .vector_store import build_vector_store

Filters = dict  # {category, cwes(set), exclude_doc_ids(set), known_exploit(bool)}


def _passes(meta: dict, filters: Filters | None) -> bool:
    if not filters:
        return True
    if (cat := filters.get("category")) and meta.get("category") != cat:
        return False
    if (cwes := filters.get("cwes")):
        if not (set(meta.get("cwes") or []) & set(cwes)):
            return False
    if filters.get("known_exploit") and not meta.get("known_exploit"):
        return False
    if (ex := filters.get("exclude_doc_ids")) and meta.get("cve_id") in ex:
        return False
    return True


class HybridIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, backend: str | None = None):
        self.chunks = chunks
        self.chunk_ids = [c.chunk_id for c in chunks]
        self._by_id = {c.chunk_id: c for c in chunks}
        self.backend = backend or get_settings().retriever_backend
        self.vectors = build_vector_store(self.backend, vectors, self.chunk_ids)
        self.bm25 = BM25Store([c.text for c in chunks], self.chunk_ids)
        self._raw_vectors = vectors

    # ---- build / persist ------------------------------------------------
    @classmethod
    def build(cls, corpus: Corpus) -> "HybridIndex":
        chunks = build_chunks(corpus)
        vectors = embed_documents([c.text for c in chunks])
        return cls(chunks, vectors)

    def save(self, cache_dir: Path) -> None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(cache_dir / "vectors.npy", self._raw_vectors)
        with open(cache_dir / "chunks.pkl", "wb") as fh:
            pickle.dump(self.chunks, fh)

    @classmethod
    def load(cls, cache_dir: Path) -> "HybridIndex":
        vectors = np.load(cache_dir / "vectors.npy")
        with open(cache_dir / "chunks.pkl", "rb") as fh:
            chunks = pickle.load(fh)
        return cls(chunks, vectors)

    @classmethod
    def load_or_build(cls, corpus: Corpus, cache_dir: Path | None = None) -> "HybridIndex":
        cache_dir = cache_dir or get_settings().cache_path
        if (cache_dir / "vectors.npy").exists() and (cache_dir / "chunks.pkl").exists():
            try:
                return cls.load(cache_dir)
            except Exception:
                pass
        idx = cls.build(corpus)
        idx.save(cache_dir)
        return idx

    # ---- retrieval ------------------------------------------------------
    def _allowed_ids(self, filters: Filters | None) -> set[str] | None:
        if not filters:
            return None
        return {c.chunk_id for c in self.chunks if _passes(c.metadata, filters)}

    def retrieve(
        self,
        query: str,
        k: int | None = None,
        mode: str = "hybrid",
        filters: Filters | None = None,
    ) -> list[RetrievedChunk]:
        s = get_settings()
        k = k or s.default_top_k
        allowed_ids = self._allowed_ids(filters)

        bm25_hits: list[tuple[str, float]] = []
        dense_hits: list[tuple[str, float]] = []

        if mode in ("bm25", "hybrid"):
            bm25_hits = self.bm25.search(query, s.candidate_k, allowed_ids=allowed_ids)
        if mode in ("dense", "hybrid"):
            qv = embed_query(query)
            dense_hits = self.vectors.search(qv, s.candidate_k, allowed_ids=allowed_ids)

        bm25_rank = {cid: r for r, (cid, _) in enumerate(bm25_hits)}
        dense_rank = {cid: r for r, (cid, _) in enumerate(dense_hits)}

        if mode == "bm25":
            fused = [(cid, 1.0 / (1 + r)) for cid, r in bm25_rank.items()]
        elif mode == "dense":
            fused = [(cid, 1.0 / (1 + r)) for cid, r in dense_rank.items()]
        else:  # RRF
            all_ids = set(bm25_rank) | set(dense_rank)
            fused = []
            for cid in all_ids:
                score = 0.0
                if cid in bm25_rank:
                    score += 1.0 / (s.rrf_k + bm25_rank[cid])
                if cid in dense_rank:
                    score += 1.0 / (s.rrf_k + dense_rank[cid])
                fused.append((cid, score))

        fused.sort(key=lambda x: x[1], reverse=True)
        out: list[RetrievedChunk] = []
        for cid, score in fused[:k]:
            out.append(
                RetrievedChunk(
                    chunk=self._by_id[cid],
                    score=score,
                    bm25_rank=bm25_rank.get(cid),
                    dense_rank=dense_rank.get(cid),
                )
            )
        return out
