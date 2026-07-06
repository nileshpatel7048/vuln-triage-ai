"""FastAPI service exposing all four workflows over one shared index.

The corpus and index are loaded once at startup via the lifespan hook and
shared across requests. Run: `uvicorn cogent.api.app:app` (see scripts/ or README).
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

import logging

from ..config import get_settings, setup_logging
from ..data.loaders import Corpus
from ..index.hybrid import HybridIndex
from ..workflows import blast_radius as bl
from ..workflows import mitigate_asset as ma
from ..workflows import prioritize as pr
from ..workflows import remediate as rm
from .schemas import (
    MitigateAssetRequest,
    RemediateRequest,
    RetrieveRequest,
)

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    setup_logging()
    log = logging.getLogger("cogent")
    settings.validate_runtime(require_data=True)   # fail fast before serving
    log.info("resolved config: %s", settings.resolved())
    corpus = Corpus.load()
    index = HybridIndex.load_or_build(corpus)
    log.info(
        "ready: %d chunks, backend=%s, %s", len(index.chunks), index.backend, corpus.stats()
    )
    STATE["corpus"] = corpus
    STATE["index"] = index
    yield
    STATE.clear()


app = FastAPI(
    title="Cogent Vulnerability RAG",
    version="1.0",
    description="RAG over asset + vulnerability data: blast radius, prioritization, "
    "remediation, and per-asset mitigation.",
    lifespan=lifespan,
)


def _corpus() -> Corpus:
    return STATE["corpus"]


def _index() -> HybridIndex:
    return STATE["index"]


@app.get("/health")
def health():
    return {"status": "ok", "llm_enabled": get_settings().has_llm}


@app.get("/stats")
def stats():
    return _corpus().stats()


@app.post("/retrieve")
def retrieve(req: RetrieveRequest):
    hits = _index().retrieve(req.query, k=req.k, mode=req.mode)
    return {
        "query": req.query,
        "mode": req.mode,
        "results": [
            {
                "cve_id": h.chunk.metadata.get("cve_id"),
                "title": h.chunk.metadata.get("title"),
                "score": round(h.score, 4),
                "bm25_rank": h.bm25_rank,
                "dense_rank": h.dense_rank,
                "text": h.chunk.text[:400],
            }
            for h in hits
        ],
    }


@app.get("/prioritize")
def prioritize(top_n: int = 20, min_cvss: float | None = None):
    return {"results": pr.prioritize(_corpus(), top_n=top_n, min_cvss=min_cvss)}


@app.get("/blast-radius/{cve_id}")
def blast_radius(cve_id: str, asset_limit: int = 50):
    result = bl.blast_radius(_corpus(), cve_id, asset_limit=asset_limit)
    if not result.get("found"):
        raise HTTPException(status_code=404, detail=result.get("error"))
    return result


@app.post("/remediate")
def remediate(req: RemediateRequest):
    return rm.remediate(
        _corpus(), _index(), cve_id=req.cve_id, query=req.query,
        top_k=req.top_k, mode=req.mode, prefer_llm=req.use_llm,
    )


@app.post("/mitigate-asset")
def mitigate_asset(req: MitigateAssetRequest):
    result = ma.mitigate_asset(
        _corpus(), _index(), req.asset_id, top_vulns=req.top_vulns, prefer_llm=req.use_llm
    )
    if not result.get("found"):
        raise HTTPException(status_code=404, detail=result.get("error"))
    return result
