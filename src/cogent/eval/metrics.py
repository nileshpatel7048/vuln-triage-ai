"""Evaluation metrics — measured, not asserted.

Three families, all runnable without an API key:

1. Retrieval quality (known-item search): use each CVE's own title+description as
   the query and measure whether we retrieve that CVE back (MRR, recall@k). Run for
   bm25 / dense / hybrid so the fusion benefit is a number, not a claim.
2. Related-context precision: CWE-precision@k — of the *other* CVEs retrieved, what
   fraction share a CWE weakness class (a proxy for "relevant neighbor").
3. Prioritization: Spearman rank correlation + top-N overlap between our transparent
   risk score and the held-out proprietary `cogent_risk_score`.
"""
from __future__ import annotations

import numpy as np

from ..data.loaders import Corpus
from ..index.hybrid import HybridIndex
from ..workflows.decompose import primary_query
from ..workflows.prioritize import score_cve


def spearman(x: list[float], y: list[float]) -> float:
    if len(x) < 3:
        return float("nan")
    ax = np.argsort(np.argsort(np.asarray(x, dtype=float)))
    ay = np.argsort(np.argsort(np.asarray(y, dtype=float)))
    ax = ax - ax.mean()
    ay = ay - ay.mean()
    denom = np.sqrt((ax**2).sum() * (ay**2).sum())
    return float((ax * ay).sum() / denom) if denom else float("nan")


def retrieval_quality(index: HybridIndex, corpus: Corpus, k: int = 5,
                      sample: int | None = 150) -> dict:
    cve_ids = list(corpus.cve_docs.keys())
    if sample and len(cve_ids) > sample:
        # deterministic stride sample (no RNG) for reproducibility
        step = len(cve_ids) / sample
        cve_ids = [cve_ids[int(i * step)] for i in range(sample)]

    report = {}
    for mode in ("bm25", "dense", "hybrid"):
        rr_sum = 0.0
        recall_hits = 0
        cwe_prec_sum = 0.0
        cwe_prec_n = 0
        for cid in cve_ids:
            doc = corpus.cve_docs[cid]
            hits = index.retrieve(primary_query(doc), k=k, mode=mode)
            ranked_cves = [h.chunk.metadata.get("cve_id") for h in hits]
            # known-item: rank of the query's own CVE
            rank = next((i for i, c in enumerate(ranked_cves) if c == cid), None)
            if rank is not None:
                rr_sum += 1.0 / (rank + 1)
                recall_hits += 1
            # CWE-precision over the *other* retrieved CVEs
            q_cwes = set(doc.cwes)
            others = [(c, h) for c, h in zip(ranked_cves, hits) if c != cid]
            if q_cwes and others:
                rel = sum(
                    1 for _, h in others if set(h.chunk.metadata.get("cwes") or []) & q_cwes
                )
                cwe_prec_sum += rel / len(others)
                cwe_prec_n += 1
        n = len(cve_ids)
        report[mode] = {
            "mrr@%d" % k: round(rr_sum / n, 4),
            "recall@%d" % k: round(recall_hits / n, 4),
            "cwe_precision@%d" % k: round(cwe_prec_sum / cwe_prec_n, 4) if cwe_prec_n else None,
            "n": n,
        }
    return report


def prioritization_quality(corpus: Corpus, top_n: int = 25) -> dict:
    ours, labels, ids = [], [], []
    for doc in corpus.cve_docs.values():
        if doc.max_cogent_risk is None:
            continue
        s = score_cve(doc, corpus)
        ours.append(s["risk_score"])
        labels.append(doc.max_cogent_risk)
        ids.append(doc.cve_id)

    rho = spearman(ours, labels)
    # top-N overlap: do we agree on what the riskiest CVEs are?
    order_ours = [ids[i] for i in np.argsort(ours)[::-1][:top_n]]
    order_lab = [ids[i] for i in np.argsort(labels)[::-1][:top_n]]
    overlap = len(set(order_ours) & set(order_lab)) / top_n
    return {
        "n_labeled": len(labels),
        "spearman_rho": round(rho, 4),
        "top_%d_overlap" % top_n: round(overlap, 4),
        "note": (
            "Score is NOT fit to the label; correlation measures how well a transparent "
            "a-priori risk model tracks the proprietary score."
        ),
    }


def groundedness(remediation_text: str, source_texts: list[str]) -> float:
    """Lexical groundedness proxy: fraction of content tokens in the generated
    remediation that also appear in the retrieved sources. No LLM required."""
    import re

    def toks(t):
        return set(re.findall(r"[a-z0-9]{4,}", t.lower()))

    gen = toks(remediation_text)
    src = set().union(*[toks(s) for s in source_texts]) if source_texts else set()
    if not gen:
        return float("nan")
    stop = {"this", "that", "with", "from", "have", "your", "must", "should", "which"}
    gen -= stop
    return round(len(gen & src) / len(gen), 4) if gen else float("nan")
