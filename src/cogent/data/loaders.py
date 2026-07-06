"""Load and normalize the raw scan JSON into domain models.

We parse it once, extract only the fields we need, and build:
  * findings:  list[Finding]
  * assets:    dict[asset_id -> Asset]
  * cve_docs:  dict[cve_id -> CVEDoc]   (dedup, the retrieval corpus)
"""
from __future__ import annotations

import json
from pathlib import Path

from ..config import get_settings
from ..models import Asset, CVEDoc, Finding


def _extract_cwes(cve_json: dict) -> list[str]:
    out: list[str] = []
    for w in (cve_json or {}).get("weaknesses", []) or []:
        for d in w.get("description", []) or []:
            v = d.get("value")
            if v and v.startswith("CWE-") and v not in out:
                out.append(v)
    return out


def _extract_cpes(cve_json: dict, limit: int = 25) -> list[str]:
    out: list[str] = []
    for cfg in (cve_json or {}).get("configurations", []) or []:
        for node in cfg.get("nodes", []) or []:
            for m in node.get("cpeMatch", []) or []:
                c = m.get("criteria")
                if c and c not in out:
                    out.append(c)
                    if len(out) >= limit:
                        return out
    return out


import re

# Qualys prose carries formatting tags (<BR>, <P>, <UL>/<LI>). Convert block tags
# to newlines and drop the rest. We deliberately only strip a known formatting
# whitelist rather than all `<...>` so that angle brackets inside exploit/PoC
# snippets (e.g. XSS payloads) are preserved.
_BLOCK_TAG = re.compile(r"</?(?:br|p|ul|ol|li|div|tr|table)\s*/?>", re.IGNORECASE)
_INLINE_TAG = re.compile(r"</?(?:b|i|em|strong|span|font|a|code|pre)\b[^>]*>", re.IGNORECASE)


def _clean(text: str | None) -> str:
    if not text:
        return ""
    text = _BLOCK_TAG.sub("\n", text)
    text = _INLINE_TAG.sub("", text)
    # collapse runs of blank lines / trailing whitespace
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_assets(path: Path) -> dict[str, Asset]:
    raw = json.loads(path.read_text())
    assets: dict[str, Asset] = {}
    for a in raw:
        tags = [t.get("name", "") for t in a.get("tags", []) or []]
        internet = any("internet facing" in t.lower() for t in tags) or bool(
            a.get("sourceInfo", {}).get("publicIpAddress")
        )
        try:
            crit = int(a.get("criticalityScore") or 0)
        except (TypeError, ValueError):
            crit = 0
        assets[a["id"]] = Asset(
            id=a["id"],
            name=a.get("name", ""),
            criticality=crit,
            os=a.get("os"),
            tags=tags,
            open_ports=a.get("openPorts", []) or [],
            internet_facing=internet,
            fqdn=a.get("fqdn"),
            public_ip=a.get("sourceInfo", {}).get("publicIpAddress"),
            cloud_provider=a.get("cloudProvider"),
            qid_findings=[v.get("qid") for v in a.get("vulnerabilities", []) or []],
        )
    return assets


def load_findings(path: Path) -> list[Finding]:
    raw = json.loads(path.read_text())
    findings: list[Finding] = []
    for r in raw:
        cve_json = r.get("cve_json") or {}
        asset = r.get("asset") or {}
        findings.append(
            Finding(
                qid=str(r.get("qid", "")),
                cve_id=r.get("cve_id"),
                title=r.get("title") or "",
                description=_clean(r.get("description")),
                diagnosis=_clean(r.get("diagnosis")),
                category=r.get("category"),
                cvss_base_score=r.get("cvss_base_score"),
                epss=r.get("epss"),
                epss_percentile=r.get("epss_percentile"),
                cogent_risk_score=r.get("cogent_risk_score"),
                severity_level=r.get("severity_level"),
                known_exploit=bool(r.get("known_exploit")),
                ease_of_exploit=r.get("ease_of_exploit"),
                likelihood_of_exploit=r.get("likelihood_of_exploit"),
                attack_vector=r.get("attack_vector"),
                pci_flag=int(r.get("pci_flag") or 0),
                cwes=_extract_cwes(cve_json),
                cpes=_extract_cpes(cve_json),
                asset_id=asset.get("id"),
            )
        )
    return findings


def build_cve_docs(findings: list[Finding]) -> dict[str, CVEDoc]:
    """Aggregate findings into one document per CVE."""
    docs: dict[str, CVEDoc] = {}
    for f in findings:
        if not f.cve_id:
            continue
        d = docs.get(f.cve_id)
        if d is None:
            d = CVEDoc(
                cve_id=f.cve_id,
                title=f.title,
                description=f.description,
                diagnosis=f.diagnosis,
                category=f.category,
                cwes=list(f.cwes),
                cpes=list(f.cpes),
                max_cvss=f.cvss_base_score,
                epss=f.epss,
                epss_percentile=f.epss_percentile,
                known_exploit=f.known_exploit,
                max_cogent_risk=f.cogent_risk_score,
            )
            docs[f.cve_id] = d
        else:
            # keep the richest prose seen and the strongest signals
            if len(f.description) > len(d.description):
                d.description = f.description
            if len(f.diagnosis) > len(d.diagnosis):
                d.diagnosis = f.diagnosis
            for c in f.cwes:
                if c not in d.cwes:
                    d.cwes.append(c)
            if f.cvss_base_score and (d.max_cvss is None or f.cvss_base_score > d.max_cvss):
                d.max_cvss = f.cvss_base_score
            if f.cogent_risk_score and (
                d.max_cogent_risk is None or f.cogent_risk_score > d.max_cogent_risk
            ):
                d.max_cogent_risk = f.cogent_risk_score
            d.known_exploit = d.known_exploit or f.known_exploit
        if f.asset_id:
            d.affected_asset_ids.add(f.asset_id)
        d.finding_qids.add(f.qid)
    return docs


class Corpus:
    """Loaded, normalized dataset + the lookups the workflows need."""

    def __init__(self, findings: list[Finding], assets: dict[str, Asset]):
        self.findings = findings
        self.assets = assets
        self.cve_docs = build_cve_docs(findings)
        # qid -> representative finding (for asset -> vuln joins)
        self.findings_by_qid: dict[str, Finding] = {}
        for f in findings:
            self.findings_by_qid.setdefault(f.qid, f)
        # asset_id -> its findings
        self.findings_by_asset: dict[str, list[Finding]] = {}
        for f in findings:
            if f.asset_id:
                self.findings_by_asset.setdefault(f.asset_id, []).append(f)

    @classmethod
    def load(cls) -> "Corpus":
        s = get_settings()
        findings = load_findings(s.data_path / "vulns_data_scrubbed.json")
        assets = load_assets(s.data_path / "asset_data_scrubbed.json")
        return cls(findings, assets)

    def stats(self) -> dict:
        return {
            "findings": len(self.findings),
            "assets": len(self.assets),
            "unique_cves": len(self.cve_docs),
            "findings_with_cve": sum(1 for f in self.findings if f.cve_id),
            "known_exploit_cves": sum(1 for d in self.cve_docs.values() if d.known_exploit),
        }
