"""Smoke tests — structure and invariants, runnable without an API key.

Run: `PYTHONPATH=src pytest tests/ -q`  (uses the cached index; ~5s warm).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cogent.config import Settings
from cogent.data.loaders import Corpus
from cogent.index.hybrid import HybridIndex
from cogent.workflows import blast_radius, mitigate_asset, prioritize, remediate


@pytest.fixture(scope="session")
def corpus():
    return Corpus.load()


@pytest.fixture(scope="session")
def index(corpus):
    return HybridIndex.load_or_build(corpus)


def test_corpus_loaded(corpus):
    # Thresholds hold for the committed sample fixture (all 512 CVEs, subset of
    # findings) and for the full dataset alike.
    s = corpus.stats()
    assert s["findings"] > 300
    assert s["unique_cves"] > 400
    assert s["assets"] > 1000


def test_retrieval_modes_return_hits(index):
    for mode in ("bm25", "dense", "hybrid"):
        hits = index.retrieve("openssl weak cipher TLS", k=5, mode=mode)
        assert hits, f"no hits for mode {mode}"
        assert all(h.chunk.text for h in hits)


def test_retrieval_no_state_leak(index):
    """Metadata must not accumulate across calls (regression: _matched_intents)."""
    index.retrieve("kernel use after free", k=5, mode="hybrid")
    for c in index.chunks[:20]:
        assert "_matched_intents" not in c.metadata


def test_blast_radius(corpus):
    # pick a CVE known to affect many assets
    cve = max(corpus.cve_docs.values(), key=lambda d: len(d.affected_asset_ids)).cve_id
    r = blast_radius.blast_radius(corpus, cve)
    assert r["found"]
    assert r["summary"]["total_affected_assets"] > 0
    assert isinstance(r["assets"], list)


def test_blast_radius_missing():
    c = Corpus.load()
    assert blast_radius.blast_radius(c, "CVE-0000-0000")["found"] is False


def test_prioritize_sorted(corpus):
    res = prioritize.prioritize(corpus, top_n=10)
    scores = [r["risk_score"] for r in res]
    assert scores == sorted(scores, reverse=True)
    assert all("components" in r and "explanation" in r for r in res)


def test_remediate_structure_and_diversity(corpus, index):
    r = remediate.remediate(corpus, index, cve_id="CVE-2016-2183", top_k=5, prefer_llm=False)
    assert r["sources"]
    assert len(r["query_decomposition"]) >= 2  # decomposed
    # diversity cap: no CVE appears more than twice in sources
    from collections import Counter
    counts = Counter(s["cve_id"] for s in r["sources"])
    assert max(counts.values()) <= 2


def test_remediate_free_text(corpus, index):
    r = remediate.remediate(corpus, index, query="remote code execution in apache httpd", prefer_llm=False)
    assert r["sources"]


def test_config_enum_validation():
    for bad in ("retriever_backend", "rerank_strategy", "index_granularity"):
        with pytest.raises(Exception):
            Settings(**{bad: "bogus"})


def test_faiss_backend_matches_memory():
    """The FAISS scale-out backend must return the same top results as the exact
    in-memory backend at this corpus size (correctness of the swap).

    Run in an isolated subprocess: on macOS, faiss-cpu and torch each bundle an
    OpenMP runtime and coexisting in one interpreter can crash the process. The
    Linux deployment target does not have this issue; isolating the check keeps
    the suite deterministic while still validating correctness.
    """
    import subprocess

    root = Path(__file__).resolve().parents[1]
    code = (
        "import warnings; warnings.filterwarnings('ignore');"
        "from cogent.data.loaders import Corpus;"
        "from cogent.index.hybrid import HybridIndex;"
        "c=Corpus.load(); i=HybridIndex.load_or_build(c);"
        "f=HybridIndex(i.chunks, i._raw_vectors, backend='faiss');"
        "q='openssl weak cipher TLS';"
        "m=[h.chunk.chunk_id for h in i.retrieve(q,k=5,mode='dense')];"
        "g=[h.chunk.chunk_id for h in f.retrieve(q,k=5,mode='dense')];"
        "print('MATCH' if m==g else 'MISMATCH')"
    )
    env = {**os.environ, "PYTHONPATH": str(root / "src"), "KMP_DUPLICATE_LIB_OK": "TRUE"}
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=180
    )
    assert "MATCH" in out.stdout, f"faiss/memory mismatch or crash:\n{out.stdout}\n{out.stderr}"


def test_mitigate_asset(corpus, index):
    aid = max(corpus.findings_by_asset, key=lambda k: len(corpus.findings_by_asset[k]))
    r = mitigate_asset.mitigate_asset(corpus, index, aid, top_vulns=3, prefer_llm=False)
    assert r["found"]
    assert len(r["top_vulnerabilities"]) <= 3
    assert r["host_context"]["asset_id"] == aid
