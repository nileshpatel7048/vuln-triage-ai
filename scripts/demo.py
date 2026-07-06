"""CLI demo of all four workflows. Usage: python scripts/demo.py

Runs without an API key (uses retrieval + deterministic fallbacks). Set
ANTHROPIC_API_KEY to see the Claude-generated remediation/plan text.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cogent.data.loaders import Corpus  # noqa: E402
from cogent.index.hybrid import HybridIndex  # noqa: E402
from cogent.workflows import blast_radius, mitigate_asset, prioritize, remediate  # noqa: E402


def section(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


def main():
    corpus = Corpus.load()
    index = HybridIndex.load_or_build(corpus)

    section("1) PRIORITIZE — top 8 vulnerabilities by risk")
    for p in prioritize.prioritize(corpus, top_n=8):
        print(f"  {p['cve_id']:16} risk={p['risk_score']:<5} (label {p['cogent_risk_score']})  {p['explanation'][:60]}")

    example_cve = prioritize.prioritize(corpus, top_n=1)[0]["cve_id"]

    section(f"2) BLAST RADIUS — {example_cve}")
    br = blast_radius.blast_radius(corpus, example_cve)
    print(" ", br["exposure_narrative"])
    print("  summary:", json.dumps(br["summary"]))

    section(f"3) REMEDIATE — {example_cve}")
    r = remediate.remediate(corpus, index, cve_id=example_cve, top_k=4)
    print("  decomposed into", len(r["query_decomposition"]), "sub-queries; generation:", r["generation_mode"])
    for s in r["sources"][:4]:
        print(f"    - {s['cve_id']} (rerank {s['rerank_score']}): {s['rerank_justification']}")
    print("\n  Remediation:\n")
    print("   " + str(r["remediation"]).replace("\n", "\n   ")[:800])

    section("4) MITIGATE ASSET — busiest host")
    aid = max(corpus.findings_by_asset, key=lambda k: len(corpus.findings_by_asset[k]))
    m = mitigate_asset.mitigate_asset(corpus, index, aid, top_vulns=4)
    print("  host:", m["host_context"]["name"], "| findings:", m["host_context"]["total_findings"])
    print("  plan:\n   " + str(m["remediation_plan"]).replace("\n", "\n   ")[:600])


if __name__ == "__main__":
    main()
