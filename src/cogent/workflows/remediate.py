"""Workflow 3 — recommend remediation for a CVE (the RAG spine).

`how_to_fix` is empty across the dataset, so remediation guidance cannot be looked
up — it must be *retrieved and synthesized*. Pipeline:

  decompose -> guided hybrid retrieval (per sub-query) -> merge/dedup
            -> rerank with justification -> grounded Claude generation w/ citations

Retrieval and reranking run with or without an API key; only the final synthesis
needs Claude. Without a key we return the reranked evidence and a structured
extractive fallback so the endpoint still produces something useful.
"""
from __future__ import annotations

from ..data.loaders import Corpus
from ..index.hybrid import HybridIndex
from ..llm.claude import ClaudeClient
from ..models import RetrievedChunk
from ..rerank.reranker import get_reranker
from . import decompose

_GEN_SYSTEM = (
    "You are a senior security remediation engineer. Using ONLY the retrieved context "
    "provided, produce actionable remediation guidance for the given vulnerability. "
    "Do not invent versions, CVEs, or vendor advisories not present in the context. "
    "If the context lacks a concrete patch, say so and recommend compensating controls. "
    "Output these sections: (1) Summary, (2) Prioritized remediation steps, "
    "(3) Compensating controls if patching is delayed, (4) Evidence used (cite the CVE "
    "IDs of the passages you relied on)."
)


def _guided_retrieve(index: HybridIndex, subs: list[dict], meta: dict,
                     per_query_k: int, mode: str) -> tuple[list[RetrievedChunk], dict[str, list[str]]]:
    """Run each sub-query, merge, dedup by chunk keeping the best score.

    Returns the deduped hits plus a chunk_id -> matched-intents map. We track
    intents in a local dict rather than on `chunk.metadata`, because chunk objects
    are shared with the index and mutating them would leak state across requests.
    """
    best: dict[str, RetrievedChunk] = {}
    intents: dict[str, list[str]] = {}
    for sub in subs:
        for h in index.retrieve(sub["query"], k=per_query_k, mode=mode):
            cid = h.chunk.chunk_id
            lst = intents.setdefault(cid, [])
            if sub["intent"] not in lst:
                lst.append(sub["intent"])
            prev = best.get(cid)
            if prev is None or h.score > prev.score:
                best[cid] = h
    return list(best.values()), intents


def _diversify(hits: list[RetrievedChunk], max_per_cve: int = 2) -> list[RetrievedChunk]:
    counts: dict[str, int] = {}
    out: list[RetrievedChunk] = []
    for h in hits:
        cve = h.chunk.metadata.get("cve_id")
        if counts.get(cve, 0) >= max_per_cve:
            continue
        counts[cve] = counts.get(cve, 0) + 1
        out.append(h)
    return out


def _format_context(hits: list[RetrievedChunk]) -> str:
    blocks = []
    for h in hits:
        m = h.chunk.metadata
        blocks.append(
            f"[CVE {m.get('cve_id')} | CWE {m.get('cwes')} | category {m.get('category')}]\n"
            f"{h.chunk.text}"
        )
    return "\n\n---\n\n".join(blocks)


def remediate(
    corpus: Corpus,
    index: HybridIndex,
    cve_id: str | None = None,
    query: str | None = None,
    top_k: int = 5,
    mode: str = "hybrid",
    prefer_llm: bool = True,
) -> dict:
    # Resolve the target: a known CVE (guided decomposition) or a free-text query.
    doc = corpus.cve_docs.get(cve_id) if cve_id else None
    if doc:
        subs = decompose.decompose_remediation(doc)
        meta = decompose.query_meta(doc)
        display_query = doc.title
    elif query:
        subs = [{"query": query, "intent": "free-text query"}]
        meta = {}
        display_query = query
    else:
        return {"error": "provide either a known cve_id or a free-text query"}

    candidates, intents = _guided_retrieve(index, subs, meta, per_query_k=8, mode=mode)
    reranker = get_reranker(prefer_llm=prefer_llm)
    # Rerank everything, then diversify: at most 2 chunks per CVE (keeps the target's
    # description + patch/diagnosis chunks but stops one CVE's near-duplicate chunks
    # from crowding out other evidence), then take the top_k.
    ranked_all = reranker.rerank(display_query, candidates, query_meta=meta, top_k=None)
    ranked = _diversify(ranked_all, max_per_cve=2)[:top_k]

    sources = [
        {
            "cve_id": h.chunk.metadata.get("cve_id"),
            "cwes": h.chunk.metadata.get("cwes"),
            "category": h.chunk.metadata.get("category"),
            "matched_intents": intents.get(h.chunk.chunk_id, []),
            "retrieval_score": round(h.score, 4),
            "rerank_score": round(h.rerank_score, 4) if h.rerank_score is not None else None,
            "rerank_justification": h.rerank_justification,
            "text": h.chunk.text[:500],
        }
        for h in ranked
    ]

    client = ClaudeClient()
    generation = None
    generation_mode = "none"
    if prefer_llm and client.available:
        context = _format_context(ranked)
        user = f"Vulnerability: {display_query}\n\nRetrieved context:\n\n{context}"
        try:
            generation = client.complete(_GEN_SYSTEM, user)
            generation_mode = "llm"
        except Exception as e:  # pragma: no cover - network/runtime guard
            generation = f"(LLM generation failed: {e})"
            generation_mode = "error"
    else:
        generation = _extractive_fallback(doc, ranked)
        generation_mode = "extractive_fallback"

    return {
        "target": cve_id or query,
        "query_decomposition": subs,
        "retrieval_mode": mode,
        "generation_mode": generation_mode,
        "remediation": generation,
        "sources": sources,
    }


def _extractive_fallback(doc, ranked: list[RetrievedChunk]) -> str:
    """No-LLM structured summary from the top evidence (keeps endpoint useful)."""
    lines = ["(No LLM key configured — extractive summary of top retrieved evidence.)", ""]
    if doc and doc.diagnosis:
        lines += ["Patch/version guidance from the CVE record:", doc.diagnosis[:600], ""]
    lines.append("Most relevant retrieved passages:")
    for h in ranked[:3]:
        m = h.chunk.metadata
        lines.append(f"- {m.get('cve_id')} ({m.get('category')}): {h.chunk.text[:200]}")
    return "\n".join(lines)
