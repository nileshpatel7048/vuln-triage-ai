"""Context reranking with justification.

Two strategies behind one interface:
  * LLMReranker   — Claude scores each candidate's relevance to the query and
                    returns a short justification for each. One batched call for
                    all candidates.
  * HeuristicReranker — no-LLM fallback: fuse retrieval rank with metadata signals
                    (CWE overlap, category match, CVSS/EPSS). Deterministic, free,
                    and used when no API key is present or for fast eval runs.

Both re-order in place and populate `rerank_score` / `rerank_justification` on the
RetrievedChunk so downstream generation and the API can surface *why* a passage
was chosen.
"""
from __future__ import annotations

from ..config import get_settings
from ..llm.claude import ClaudeClient
from ..models import RetrievedChunk

_RERANK_SYSTEM = (
    "You are a security analyst reranking retrieved passages for relevance to a "
    "vulnerability-management query. Score each passage 0.0-1.0 for how directly it "
    "helps answer the query (same weakness class, same affected technology, actionable "
    "detail). Return a JSON array of objects: "
    '[{"index": <int>, "relevance": <float>, "justification": "<one sentence>"}].'
)


class HeuristicReranker:
    """Cheap deterministic reranker using retrieval score + metadata overlap."""

    def rerank(self, query: str, hits: list[RetrievedChunk], query_meta: dict | None = None,
               top_k: int | None = None) -> list[RetrievedChunk]:
        query_meta = query_meta or {}
        q_cwes = set(query_meta.get("cwes") or [])
        q_cat = query_meta.get("category")
        for h in hits:
            m = h.chunk.metadata
            score = h.score
            reasons = []
            if q_cwes and (set(m.get("cwes") or []) & q_cwes):
                score += 0.5
                reasons.append("shared CWE")
            if q_cat and m.get("category") == q_cat:
                score += 0.2
                reasons.append("same category")
            if m.get("known_exploit"):
                score += 0.1
                reasons.append("known exploited")
            h.rerank_score = score
            h.rerank_justification = (
                "; ".join(reasons) if reasons else "lexical/semantic match to query"
            )
        hits.sort(key=lambda x: x.rerank_score or 0.0, reverse=True)
        return hits[: top_k or len(hits)]


class LLMReranker:
    def __init__(self, client: ClaudeClient | None = None):
        self.client = client or ClaudeClient()
        self._fallback = HeuristicReranker()

    def rerank(self, query: str, hits: list[RetrievedChunk], query_meta: dict | None = None,
               top_k: int | None = None) -> list[RetrievedChunk]:
        if not hits:
            return hits
        if not self.client.available:
            return self._fallback.rerank(query, hits, query_meta, top_k)

        passages = []
        for i, h in enumerate(hits):
            m = h.chunk.metadata
            passages.append(
                f"[{i}] CVE={m.get('cve_id')} CWE={m.get('cwes')} category={m.get('category')}\n"
                f"{h.chunk.text[:600]}"
            )
        user = f"Query: {query}\n\nCandidate passages:\n\n" + "\n\n".join(passages)
        try:
            scored = self.client.complete_json(_RERANK_SYSTEM, user)
            by_index = {int(o["index"]): o for o in scored if "index" in o}
            for i, h in enumerate(hits):
                o = by_index.get(i)
                if o:
                    h.rerank_score = float(o.get("relevance", 0.0))
                    h.rerank_justification = o.get("justification", "")
                else:
                    h.rerank_score = 0.0
                    h.rerank_justification = "not scored by reranker"
            hits.sort(key=lambda x: x.rerank_score or 0.0, reverse=True)
            return hits[: top_k or len(hits)]
        except Exception:
            # any parsing/API issue -> deterministic fallback, never crash a request
            return self._fallback.rerank(query, hits, query_meta, top_k)


class NoopReranker:
    """Passthrough — keep retrieval order (rerank_strategy='off')."""

    def rerank(self, query, hits, query_meta=None, top_k=None):
        for h in hits:
            h.rerank_score = h.score
            h.rerank_justification = "reranking disabled (passthrough)"
        return hits[: top_k or len(hits)]


def get_reranker(prefer_llm: bool = True):
    """Select the reranker from config `rerank_strategy`, honoring an explicit
    `prefer_llm=False` (used by cheap sub-evidence passes) as a downgrade."""
    strategy = get_settings().rerank_strategy
    if not prefer_llm and strategy == "llm":
        strategy = "heuristic"
    if strategy == "off":
        return NoopReranker()
    if strategy == "llm" and ClaudeClient().available:
        return LLMReranker()
    return HeuristicReranker()
