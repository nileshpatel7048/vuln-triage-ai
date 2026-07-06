"""Workflow decomposition for guided retrieval.

Rather than firing one vague query at the index, we decompose a high-level task
("how do I remediate CVE-X") into targeted sub-queries, retrieve for each, and
merge. This raises recall on the parts that matter (patched versions, weakness
class, affected technology) and mirrors how an analyst actually investigates.
"""
from __future__ import annotations

from ..models import CVEDoc

# Human-readable names for the CWE classes that actually appear in this dataset,
# so a sub-query about a weakness reads as prose (better for dense retrieval)
# rather than an opaque "CWE-200".
CWE_NAMES = {
    "CWE-200": "information exposure / sensitive data disclosure",
    "CWE-79": "cross-site scripting",
    "CWE-89": "SQL injection",
    "CWE-125": "out-of-bounds read",
    "CWE-787": "out-of-bounds write",
    "CWE-416": "use after free",
    "CWE-476": "null pointer dereference",
    "CWE-20": "improper input validation",
    "CWE-119": "memory buffer bounds error",
    "CWE-362": "race condition",
    "CWE-noinfo": "unspecified weakness",
}


def cwe_phrase(cwes: list[str]) -> str:
    named = [CWE_NAMES.get(c, c) for c in cwes]
    return ", ".join(named)


def query_meta(doc: CVEDoc) -> dict:
    return {"cwes": doc.cwes, "category": doc.category, "cve_id": doc.cve_id}


def primary_query(doc: CVEDoc) -> str:
    """The single best query if you only get one shot (used for eval)."""
    return f"{doc.title}. {doc.description[:300]}"


def decompose_remediation(doc: CVEDoc) -> list[dict]:
    """Return [{'query': str, 'intent': str}] sub-queries for guided retrieval."""
    subs: list[dict] = [
        {"query": primary_query(doc), "intent": "the vulnerability itself"},
    ]
    if doc.cwes:
        subs.append(
            {
                "query": f"mitigation and compensating controls for {cwe_phrase(doc.cwes)}",
                "intent": "weakness-class mitigation",
            }
        )
    if doc.diagnosis:
        subs.append(
            {
                "query": f"patched versions and upgrade fix: {doc.diagnosis[:200]}",
                "intent": "patch / fixed versions",
            }
        )
    if doc.category:
        subs.append(
            {
                "query": f"{doc.category} hardening for {doc.title}",
                "intent": "category-level hardening",
            }
        )
    return subs
