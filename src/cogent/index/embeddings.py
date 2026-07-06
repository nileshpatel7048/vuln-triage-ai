"""Local dense embeddings via sentence-transformers.

bge-small-en-v1.5: 384-dim, CPU-friendly, no external API. The model is loaded
lazily and cached process-wide. bge models recommend an instruction prefix on
the *query* side for retrieval; we apply it only to queries, not documents.
"""
from __future__ import annotations

import numpy as np

from ..config import get_settings

_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_model = None


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(get_settings().embed_model)
    return _model


def embed_documents(texts: list[str], batch_size: int = 64) -> np.ndarray:
    model = _get_model()
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,   # cosine == dot product
        show_progress_bar=len(texts) > 500,
        convert_to_numpy=True,
    )
    return np.asarray(vecs, dtype=np.float32)


def embed_query(text: str) -> np.ndarray:
    model = _get_model()
    vec = model.encode(
        _BGE_QUERY_PREFIX + text,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return np.asarray(vec, dtype=np.float32)
