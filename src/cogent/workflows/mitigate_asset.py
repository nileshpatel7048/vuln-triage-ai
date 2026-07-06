"""Workflow 4 — recommend mitigations for a vulnerable asset.

Given an asset, gather its findings, prioritize them (reuse the risk model), and
for the top vulnerabilities retrieve+rerank mitigation evidence and synthesize a
per-asset action plan that accounts for the host's exposure (OS, open ports,
internet-facing, criticality). This is the asset-centric complement to the
CVE-centric remediation workflow.
"""
from __future__ import annotations

from ..data.loaders import Corpus
from ..index.hybrid import HybridIndex
from ..llm.claude import ClaudeClient
from .prioritize import score_cve
from .remediate import remediate

_PLAN_SYSTEM = (
    "You are a security engineer producing a remediation plan for a single host. "
    "Using ONLY the provided per-vulnerability evidence and the host context, write a "
    "prioritized, host-specific action plan. Account for the host's exposure (internet-"
    "facing, open ports, OS, criticality). Do not invent fixes not supported by the "
    "evidence. Output: (1) Host risk summary, (2) Ordered remediation actions with the "
    "CVE each addresses, (3) Quick wins vs. scheduled work."
)


def mitigate_asset(
    corpus: Corpus,
    index: HybridIndex,
    asset_id: str,
    top_vulns: int = 5,
    prefer_llm: bool = True,
) -> dict:
    asset = corpus.assets.get(asset_id)
    if not asset:
        return {"asset_id": asset_id, "found": False, "error": "asset not in inventory"}

    findings = corpus.findings_by_asset.get(asset_id, [])
    # rank this host's CVEs by the shared risk model
    seen: set[str] = set()
    ranked_cves = []
    for f in findings:
        if not f.cve_id or f.cve_id in seen:
            continue
        seen.add(f.cve_id)
        doc = corpus.cve_docs.get(f.cve_id)
        if doc:
            ranked_cves.append(score_cve(doc, corpus))
    ranked_cves.sort(key=lambda x: x["risk_score"], reverse=True)
    top = ranked_cves[:top_vulns]

    # retrieve mitigation evidence for each top CVE (retrieval always runs)
    per_vuln = []
    for entry in top:
        r = remediate(
            corpus, index, cve_id=entry["cve_id"], top_k=3,
            prefer_llm=False,  # gather evidence only; host-level synthesis happens once below
        )
        per_vuln.append(
            {
                "cve_id": entry["cve_id"],
                "risk_score": entry["risk_score"],
                "explanation": entry["explanation"],
                "evidence": r["sources"],
            }
        )

    host_context = {
        "asset_id": asset.id,
        "name": asset.name,
        "criticality": asset.criticality,
        "internet_facing": asset.internet_facing,
        "os": asset.os,
        "open_ports": asset.port_summary,
        "total_findings": len(findings),
    }

    client = ClaudeClient()
    plan = None
    plan_mode = "none"
    if prefer_llm and client.available:
        evidence_txt = "\n\n".join(
            f"CVE {v['cve_id']} (risk {v['risk_score']}, {v['explanation']}):\n"
            + "\n".join(f"  - {s['cve_id']}: {s['text'][:200]}" for s in v["evidence"])
            for v in per_vuln
        )
        user = (
            f"Host context: {host_context}\n\n"
            f"Top vulnerabilities and evidence:\n\n{evidence_txt}"
        )
        try:
            plan = client.complete(_PLAN_SYSTEM, user)
            plan_mode = "llm"
        except Exception as e:  # pragma: no cover
            plan = f"(LLM plan generation failed: {e})"
            plan_mode = "error"
    else:
        plan = _plan_fallback(host_context, top)
        plan_mode = "extractive_fallback"

    return {
        "asset_id": asset_id,
        "found": True,
        "host_context": host_context,
        "top_vulnerabilities": per_vuln,
        "plan_mode": plan_mode,
        "remediation_plan": plan,
    }


def _plan_fallback(host_context: dict, top: list[dict]) -> str:
    lines = [
        "(No LLM key — deterministic prioritized plan.)",
        f"Host {host_context['name']} (criticality {host_context['criticality']}, "
        f"internet_facing={host_context['internet_facing']}, os={host_context['os']}).",
        "",
        "Address in this order:",
    ]
    for i, v in enumerate(top, 1):
        lines.append(f"{i}. {v['cve_id']} (risk {v['risk_score']}) — {v['explanation']}")
    return "\n".join(lines)
