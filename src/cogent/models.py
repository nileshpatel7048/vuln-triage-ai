"""Domain models for the vulnerability-management corpus.

Two source files drive everything:
  * vulns_data_scrubbed.json  -> one record per (asset, vulnerability) finding
  * asset_data_scrubbed.json  -> one record per asset (EC2 host inventory)

We normalize those into `Finding` and `Asset`, then derive `CVEDoc`
(one aggregated document per unique CVE) as the retrieval unit.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Asset:
    """A host/asset from the Qualys+AWS inventory."""

    id: str
    name: str
    criticality: int          # 3 or 5 in this dataset; higher = more critical
    os: str | None
    tags: list[str] = field(default_factory=list)
    open_ports: list[dict] = field(default_factory=list)
    internet_facing: bool = False
    fqdn: str | None = None
    public_ip: str | None = None
    cloud_provider: str | None = None
    qid_findings: list[str] = field(default_factory=list)  # qids seen on this host

    @property
    def port_summary(self) -> str:
        parts = []
        for p in self.open_ports:
            svc = p.get("serviceName") or "?"
            parts.append(f"{p.get('port')}/{p.get('protocol')} ({svc})")
        return ", ".join(parts) if parts else "none reported"


@dataclass
class Finding:
    """A single (asset, vulnerability) finding from vulns_data."""

    qid: str
    cve_id: str | None
    title: str
    description: str
    diagnosis: str
    category: str | None
    # scores / signals
    cvss_base_score: float | None
    epss: float | None
    epss_percentile: float | None
    cogent_risk_score: float | None   # proprietary label — used as eval ground truth
    severity_level: int | None
    known_exploit: bool
    ease_of_exploit: str | None
    likelihood_of_exploit: str | None
    attack_vector: str | None
    pci_flag: int
    cwes: list[str] = field(default_factory=list)
    cpes: list[str] = field(default_factory=list)
    asset_id: str | None = None

    @property
    def retrieval_text(self) -> str:
        """Unstructured prose we index (NOT the structured signals)."""
        parts = [self.title or "", self.description or "", self.diagnosis or ""]
        return "\n".join(p for p in parts if p).strip()


@dataclass
class CVEDoc:
    """One aggregated document per unique CVE — the primary retrieval unit.

    Descriptions/diagnoses repeat across the many findings that share a CVE, so we
    dedup to CVE level for the corpus and keep the set of affected assets for the
    blast-radius join.
    """

    cve_id: str
    title: str
    description: str
    diagnosis: str
    category: str | None
    cwes: list[str] = field(default_factory=list)
    cpes: list[str] = field(default_factory=list)
    max_cvss: float | None = None
    epss: float | None = None
    epss_percentile: float | None = None
    known_exploit: bool = False
    max_cogent_risk: float | None = None
    affected_asset_ids: set[str] = field(default_factory=set)
    finding_qids: set[str] = field(default_factory=set)

    @property
    def retrieval_text(self) -> str:
        cwe = (" Weaknesses: " + ", ".join(self.cwes)) if self.cwes else ""
        parts = [self.title or "", self.description or "", self.diagnosis or "", cwe]
        return "\n".join(p for p in parts if p).strip()


@dataclass
class Chunk:
    """A unit of indexed text, tied back to its source doc + structured metadata."""

    chunk_id: str
    doc_id: str            # cve_id (or finding qid at finding granularity)
    text: str
    metadata: dict         # cwes, category, cvss, epss, known_exploit, etc.


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    # provenance for debugging / the "show the tradeoff" story in the README
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rerank_score: float | None = None
    rerank_justification: str | None = None
