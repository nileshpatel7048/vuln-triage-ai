"""Turn documents into indexable chunks.

Design note: at CVE granularity most docs are one chunk (~300 tokens), but the
`diagnosis` field can carry long lists of patched package versions, so we split
on paragraph/sentence boundaries with overlap rather than mid-token. Structured
signals (CVSS, EPSS, CWE, category) travel as chunk *metadata*, never embedded,
so lexical/dense search operates on prose while filters operate on fields.
"""
from __future__ import annotations

from ..config import get_settings
from ..data.loaders import Corpus
from ..models import Chunk


def _split(text: str, size: int, overlap: int) -> list[str]:
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []
    # Prefer paragraph boundaries; fall back to hard char windows with overlap.
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    chunks: list[str] = []
    buf = ""
    for p in paras:
        if len(buf) + len(p) + 1 <= size:
            buf = f"{buf}\n{p}".strip()
        else:
            if buf:
                chunks.append(buf)
            if len(p) <= size:
                buf = p
            else:
                # single oversized paragraph -> sliding window
                start = 0
                while start < len(p):
                    chunks.append(p[start : start + size])
                    start += size - overlap
                buf = ""
    if buf:
        chunks.append(buf)
    return chunks


def _cve_metadata(doc) -> dict:
    return {
        "doc_type": "cve",
        "cve_id": doc.cve_id,
        "title": doc.title,
        "category": doc.category,
        "cwes": doc.cwes,
        "cvss": doc.max_cvss,
        "epss": doc.epss,
        "epss_percentile": doc.epss_percentile,
        "known_exploit": doc.known_exploit,
        "cogent_risk": doc.max_cogent_risk,
        "affected_asset_count": len(doc.affected_asset_ids),
    }


def build_chunks(corpus: Corpus, granularity: str | None = None) -> list[Chunk]:
    s = get_settings()
    granularity = granularity or s.index_granularity
    chunks: list[Chunk] = []

    if granularity == "cve":
        for cve_id, doc in corpus.cve_docs.items():
            for i, part in enumerate(_split(doc.retrieval_text, s.chunk_size, s.chunk_overlap)):
                chunks.append(
                    Chunk(
                        chunk_id=f"{cve_id}::{i}",
                        doc_id=cve_id,
                        text=part,
                        metadata=_cve_metadata(doc),
                    )
                )
    else:  # finding granularity
        for f in corpus.findings:
            if not f.retrieval_text:
                continue
            meta = {
                "doc_type": "finding",
                "cve_id": f.cve_id,
                "qid": f.qid,
                "title": f.title,
                "category": f.category,
                "cwes": f.cwes,
                "cvss": f.cvss_base_score,
                "epss": f.epss,
                "known_exploit": f.known_exploit,
                "cogent_risk": f.cogent_risk_score,
                "asset_id": f.asset_id,
            }
            for i, part in enumerate(_split(f.retrieval_text, s.chunk_size, s.chunk_overlap)):
                chunks.append(
                    Chunk(chunk_id=f"{f.qid}:{f.asset_id}:{i}", doc_id=f.qid, text=part, metadata=meta)
                )
    return chunks
