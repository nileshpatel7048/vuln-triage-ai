"""Workflow 2 — blast radius of a vulnerability.

Given a CVE, enumerate the affected assets and characterize exposure: how many
hosts, how many critical, how many internet-facing, which OSes/ports. This is a
structured join over the asset<->finding linkage (retrieval is not needed), and
it feeds the other workflows with the "who is affected" context.
"""
from __future__ import annotations

from ..data.loaders import Corpus


def blast_radius(corpus: Corpus, cve_id: str, asset_limit: int = 50) -> dict:
    doc = corpus.cve_docs.get(cve_id)
    if not doc:
        return {"cve_id": cve_id, "found": False, "error": "CVE not present in dataset"}

    assets = []
    critical = internet = 0
    os_counts: dict[str, int] = {}
    for aid in doc.affected_asset_ids:
        a = corpus.assets.get(aid)
        if not a:
            continue
        if a.criticality >= 5:
            critical += 1
        if a.internet_facing:
            internet += 1
        os_counts[a.os or "unknown"] = os_counts.get(a.os or "unknown", 0) + 1
        assets.append(
            {
                "asset_id": a.id,
                "name": a.name,
                "criticality": a.criticality,
                "internet_facing": a.internet_facing,
                "os": a.os,
                "open_ports": a.port_summary,
            }
        )
    # most exposed first: internet-facing then criticality
    assets.sort(key=lambda x: (x["internet_facing"], x["criticality"]), reverse=True)

    return {
        "cve_id": cve_id,
        "found": True,
        "title": doc.title,
        "cvss": doc.max_cvss,
        "epss": doc.epss,
        "known_exploit": doc.known_exploit,
        "cwes": doc.cwes,
        "summary": {
            "total_affected_assets": len(doc.affected_asset_ids),
            "critical_assets": critical,
            "internet_facing_assets": internet,
            "os_breakdown": os_counts,
        },
        "exposure_narrative": (
            f"{len(doc.affected_asset_ids)} asset(s) affected; {critical} business-critical, "
            f"{internet} internet-facing."
            + (" Actively exploited (KEV) — treat as urgent." if doc.known_exploit else "")
        ),
        "assets": assets[:asset_limit],
    }
