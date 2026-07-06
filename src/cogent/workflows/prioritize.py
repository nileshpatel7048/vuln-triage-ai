"""Workflow 1 — prioritize vulnerabilities by risk.

A transparent, explainable risk score combining exploitability (EPSS, known-
exploited), technical severity (CVSS), and business/asset context (criticality,
internet exposure, PCI). Every component is surfaced so an operator can see *why*
something ranks where it does — the opposite of an opaque model.

The dataset ships a proprietary `cogent_risk_score`; we treat it as held-out
ground truth and report rank correlation (see eval/) rather than fitting to it,
so the score stays interpretable and honest.
"""
from __future__ import annotations

from ..data.loaders import Corpus
from ..models import CVEDoc

# Weights chosen a priori from standard vuln-prioritization practice (exploit
# signals dominate severity, which dominates static context). Not tuned to the
# label — see eval/metrics.py for the measured correlation.
WEIGHTS = {
    "cvss": 0.30,
    "epss": 0.30,
    "known_exploit": 0.20,
    "asset_criticality": 0.12,
    "internet_facing": 0.05,
    "pci": 0.03,
}


def _asset_context(doc: CVEDoc, corpus: Corpus) -> dict:
    max_crit = 0
    internet = False
    pci = False
    for aid in doc.affected_asset_ids:
        a = corpus.assets.get(aid)
        if a:
            max_crit = max(max_crit, a.criticality)
            internet = internet or a.internet_facing
    # pci flag lives on findings
    for qid in doc.finding_qids:
        f = corpus.findings_by_qid.get(qid)
        if f and f.pci_flag:
            pci = True
            break
    return {"max_criticality": max_crit, "internet_facing": internet, "pci": pci}


def score_cve(doc: CVEDoc, corpus: Corpus) -> dict:
    ctx = _asset_context(doc, corpus)
    components = {
        "cvss": (doc.max_cvss or 0.0) / 10.0,
        "epss": doc.epss or 0.0,
        "known_exploit": 1.0 if doc.known_exploit else 0.0,
        "asset_criticality": (ctx["max_criticality"] or 0) / 5.0,
        "internet_facing": 1.0 if ctx["internet_facing"] else 0.0,
        "pci": 1.0 if ctx["pci"] else 0.0,
    }
    risk = sum(WEIGHTS[k] * v for k, v in components.items()) * 10.0  # 0-10 scale
    return {
        "cve_id": doc.cve_id,
        "title": doc.title,
        "risk_score": round(risk, 2),
        "components": {k: round(v, 4) for k, v in components.items()},
        "context": ctx,
        "affected_asset_count": len(doc.affected_asset_ids),
        "cogent_risk_score": doc.max_cogent_risk,  # ground-truth for comparison
        "explanation": _explain(components, ctx, doc),
    }


def _explain(components: dict, ctx: dict, doc: CVEDoc) -> str:
    bits = []
    if components["known_exploit"]:
        bits.append("actively exploited in the wild (KEV)")
    if (doc.epss or 0) >= 0.1:
        bits.append(f"elevated exploit probability (EPSS {doc.epss:.2f})")
    if (doc.max_cvss or 0) >= 7:
        bits.append(f"high technical severity (CVSS {doc.max_cvss})")
    if ctx["internet_facing"]:
        bits.append("exposed on internet-facing assets")
    if ctx["max_criticality"] >= 5:
        bits.append("affects business-critical hosts")
    if ctx["pci"]:
        bits.append("in PCI scope")
    return "; ".join(bits) if bits else "low aggregate risk signals"


def prioritize(corpus: Corpus, top_n: int = 20, min_cvss: float | None = None) -> list[dict]:
    scored = []
    for doc in corpus.cve_docs.values():
        if min_cvss is not None and (doc.max_cvss or 0) < min_cvss:
            continue
        scored.append(score_cve(doc, corpus))
    scored.sort(key=lambda x: x["risk_score"], reverse=True)
    return scored[:top_n]
