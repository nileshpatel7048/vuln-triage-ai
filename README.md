# Vulnerability Triage AI

A retrieval-augmented system over real asset + vulnerability data that answers four
security-operations questions from one shared index:

1. **Blast radius** — which assets does a given CVE expose, and how badly?
2. **Prioritization** — which vulnerabilities should we fix first, and why?
3. **Remediation** — how do we fix a given CVE? (retrieval-grounded, with citations)
4. **Asset mitigation** — what's the prioritized fix plan for a specific host?

The emphasis is production judgment: honest evaluation, explainable outputs, graceful
degradation, and design decisions justified against the data rather than by default.

---

## TL;DR results (measured, reproducible via `python -m cogent.eval.run_eval`)

| Metric | bm25 | dense | hybrid |
|---|---|---|---|
| Known-item recall@5 | 1.00 | 1.00 | 1.00 |
| Known-item MRR@5 | 0.997 | 1.00 | 0.997 |
| CWE-precision@5 (neighbor quality) | 0.338 | 0.386 | 0.371 |

**Prioritization vs. the proprietary `cogent_risk_score` label:** Spearman **ρ = 0.888**
(n = 512), top-25 overlap 0.56 — from a transparent, hand-weighted model that is **not
fit** to the label.

---

## The data (what actually shipped, verified on load)

> **What's in the repo:** `sample_data/` ships a **committed fixture** — all **512 CVEs**
> with a subset of findings (662 findings, ~24 MB) — so a fresh clone runs `demo.py` and the
> tests out of the box. Because the retrieval corpus dedups to one doc per CVE, the fixture
> reproduces the **retrieval** eval identically and **prioritization** near-identically. The
> **full** dataset (6,005 findings, ~350 MB) is *not* committed (exceeds GitHub's file limit and
> is customer data); point `COGENT_DATA_DIR` at it to reproduce every number exactly. Figures
> below describe the full dataset.

Two source files (`sample_data/`):

- `vulns_data_scrubbed.json` (~350 MB) — **6,005 findings**, one per (asset, vulnerability)
  pair, covering **512 unique CVEs**. Each finding embeds a full NVD record (CVSS v2/v3
  vectors, CWE weaknesses, CPE configurations) plus operational signals: `epss`,
  `epss_percentile`, `known_exploit` (KEV), `cogent_risk_score` (proprietary), `severity_level`,
  `pci_flag`, and prose fields `description` (~990 chars) and `diagnosis` (~294 chars,
  patched-version guidance).
- `asset_data_scrubbed.json` (~16 MB) — **1,273 assets** (Qualys + AWS EC2 hosts):
  criticality, tags (incl. "Internet Facing Assets"), OS, open ports, and back-links to
  findings by `qid`.

**Findings that shaped the design:**

- `how_to_fix` is `"N/A"`/null on **all 6,005 findings**. Remediation guidance cannot be
  looked up — it *must* be retrieved and synthesized. This is what makes remediation a
  genuine RAG problem rather than a database join.
- `news_json`, `gh_exploit_poc_json`, `exploit_db_poc_json`, `x_tweet_json` are **empty on
  every record** despite existing in the schema — so they are not usable as a retrieval
  corpus. The real prose corpus is `title + description + diagnosis`.
- `cogent_risk_score` is present on 5,317 findings and behaves like a held-out ground-truth
  risk label — perfect for evaluating prioritization honestly.
- The asset↔finding linkage is clean, so blast radius is a reliable structured join.

---

## Data in production

`sample_data/` is a **dev/test fixture** (a small committed subset), not how the system is fed
in production. In a real deployment, data does not live in the repo — the change is small
because the data path and the data *source* are both boundaries:

1. **The path is config, not code.** `COGENT_DATA_DIR` (env / `config.yaml`) points the loader
   at wherever the files actually live — a mounted volume, a sidecar sync from object storage
   (S3/GCS), or an NFS share. No code change to move from laptop to cluster.

2. **The loader is an adapter seam.** `data/loaders.py` is the *only* module that knows the raw
   JSON shape; everything downstream depends on the `Corpus`/`Finding`/`Asset` domain models,
   not the file format. To go live you replace the file reader with a source adapter behind the
   same `Corpus` interface — e.g. pull from the scanner API (Qualys/Tenable), a warehouse query,
   or a Kafka/S3 ingestion — and the index, workflows, API, and eval are untouched.

3. **Two update cadences, decoupled.** Structured signals (EPSS refreshes daily, KEV as CISA
   publishes, new affected assets) are metadata updates with **zero embedding cost** — a
   scheduled job refreshes them. Only genuinely new prose (a new CVE description) is embedded,
   and only that one document (the model is frozen; existing vectors never change). See
   *What's next → incremental ingestion*.

4. **Index lifecycle.** The index is built **offline** (`scripts/build_index.py`), persisted
   (`.index_cache/`, or an object store in prod), and loaded **read-only** by stateless API
   replicas at startup — so serving never blocks on embedding and replicas scale horizontally.
   An index **manifest** (`embed_model`, chunk config, doc count, built-at) tells you when an
   incremental append suffices vs. when a model/chunking change forces a full re-embed. Rolling
   a new index = build new version → flip replicas to it → roll back by pointing at the prior
   version.

In short: this repo ships data in-tree for reproducibility; production points the same
config at a live source and swaps one adapter module. Nothing else moves.

---

## Architecture

```
                         ┌─────────────────────────────┐
   sample_data/     ───► │  Loaders → Corpus            │
   (vulns + assets)      │  Finding / Asset / CVEDoc    │
                         └──────────────┬──────────────┘
                                        │  chunk (prose only; signals → metadata)
                                        ▼
                         ┌─────────────────────────────┐
                         │  HybridIndex (in-memory)     │
                         │   • BM25Okapi   (lexical)    │
                         │   • bge-small   (dense)      │
                         │   • RRF fusion + filters     │
                         └──────────────┬──────────────┘
        query ──► decompose ──► retrieve ──► rerank (+justification) ──► generate (Claude)
                                        │
        ┌───────────────┬──────────────┼──────────────────┐
        ▼               ▼              ▼                    ▼
   blast_radius     prioritize     remediate         mitigate_asset
   (join only)   (scoring only)  (full RAG)          (asset-level RAG)
                                        │
                                   FastAPI service
```

One shared index; each workflow uses as much of it as it needs. Blast radius and
prioritization are structured operations (retrieval optional); remediation and asset
mitigation are the RAG-heavy paths.

---

## Design decisions & tradeoffs

### Which workflows need which retrieval

| Workflow | Term-based (BM25) | Embedding (dense) | Rationale |
|---|---|---|---|
| Blast radius | metadata join | — | Exact `cve_id → assets` lookup; no semantic search. |
| Prioritization | light | light | Ranking is driven by structured signals; retrieval only justifies. |
| Remediation | **required** | **required** | Query carries exact tokens (CVE, cipher, package version) *and* needs semantically-similar neighbors whose prose shares no tokens. **Hybrid.** |
| Asset mitigation | **required** | **required** | Same as remediation, plus host-context (OS/ports/product) that is heavily lexical. |

So two workflows need only one retriever (or none); two genuinely need hybrid. Building
hybrid once lets each workflow draw down what it needs.

### Why hybrid (BM25 + dense), and the tradeoff made visible

Security text is keyword-dense: CVE IDs, package/version strings (`openssl1-1.0.1g`),
cipher names (`sweet32`, `3des`), CWE IDs. Dense embeddings blur these; BM25 nails them.
Conversely, dense recovers conceptually-related findings that share no tokens. Real example
from `/retrieve` on *"weak 3DES cipher birthday attack TLS"*:

| Result | BM25 rank | Dense rank | What it shows |
|---|---|---|---|
| CVE-2016-2183 (Sweet32/3DES) | 0 | 0 | Both agree on the exact match. |
| CVE-2023-48795 (Terrapin/SSH) | 11 | 1 | **Dense recovers** a semantic neighbor BM25 nearly missed. |
| CVE-2024-36489 (kernel `tls_init`) | 1 | — | **BM25 false positive** (lexical "tls"); dense ignores it, hybrid down-ranks it. |

Fusion uses **Reciprocal Rank Fusion** (not score normalization) because BM25 and cosine
live on different scales; RRF only needs rank order, making it robust and parameter-light.

Honest note: on the CWE-precision proxy, *dense* (0.386) slightly edges *hybrid* (0.371).
Hybrid trades a hair of average neighbor-precision for lexical robustness on exact tokens
(the kernel-`tls` case above). For remediation, where missing the exact CVE/version is
costly, that trade is worth it — but it is a trade, not a free win.

### Structured signals are metadata, never embedded

CVSS vectors, EPSS, CWE IDs, CPE strings, criticality, ports, and PCI flags go into chunk
**metadata for filtering**, not into the embedded text. Embedding a CVSS string is noise;
filtering on it is precise. Retrieval operates on prose, filters operate on fields.

### In-memory store by default; no ANN, no Elasticsearch — but the swap is real

At ~1,081 chunks (or ~12k at finding granularity), exact brute-force cosine over a NumPy
matrix is sub-millisecond and returns *true* nearest neighbors — an ANN index would add
approximation error for no latency benefit. BM25Okapi scores the whole corpus in a few ms,
so Elasticsearch would be pure operational overhead (a JVM service, index lifecycle, mapping
config) at this scale. Defaulting to that infrastructure would be over-provisioning, not a
production win.

**The scale-out path is proven, not just asserted.** Dense retrieval sits behind a
`VectorBackend` interface with two implementations, selected by config:

| `retriever_backend` | Implementation | When |
|---|---|---|
| `memory` (default) | exact NumPy cosine | ≤ ~10⁵ chunks; exact, no server |
| `faiss` | FAISS **HNSW** (approximate NN) | scale-out; same interface, same results here |

A test (`test_faiss_backend_matches_memory`) asserts the FAISS backend returns the **same
top-k** as the exact backend on this corpus, so switching is a config change (`COGENT_RETRIEVER_BACKEND=faiss`),
not a rewrite. The BM25 path is analogously swappable for OpenSearch/ES when lexical search
must be distributed. Both live behind a `search(query, k, allowed_ids)` signature so metadata
filtering is backend-agnostic.


### One embedding model, not one per workflow

The corpus is identical across workflows, so it is embedded **once** (`bge-small-en-v1.5`,
384-dim, local, no API cost). Workflows differ in *query construction and reranking*, not in
embeddings. A domain-tuned security embedding is a real production lever, noted under
"what's next."

### Workflow decomposition (guided retrieval)

Instead of one vague query, remediation decomposes the task into targeted sub-queries — the
vulnerability itself, weakness-class mitigation, patched-version guidance, category-level
hardening — retrieves for each, and merges. CWE IDs are expanded to prose ("CWE-200" →
"information exposure / sensitive data disclosure") because dense retrieval works better on
natural language than opaque codes.

### Reranking with justification

After retrieval, an **LLM reranker** (Claude) scores each candidate's relevance and returns a
one-sentence justification, surfaced in the API response so a user sees *why* a passage was
chosen. A deterministic **heuristic reranker** (retrieval rank + CWE/category overlap + KEV)
runs when no API key is present, so the pipeline never hard-depends on the LLM. Results are
also **diversified** (≤2 chunks per CVE) so one CVE's near-duplicate chunks don't crowd out
other evidence.

### Graceful degradation

Retrieval, prioritization, blast radius, reranking (heuristic), and the entire eval suite run
**with no API key**. Only the final natural-language synthesis needs Claude; without it, the
endpoints return the reranked evidence plus a structured extractive fallback. `GET /health`
reports `llm_enabled`.

---

## Evaluation methodology

All metrics run without an API key and are reproducible.

- **Retrieval — known-item search:** each CVE's own title+description is used as a query; we
  measure whether that CVE is retrieved back (MRR, recall@5), across bm25/dense/hybrid. This
  is a sanity check (near-1.0 as expected) confirming no indexing/ID bugs.
- **Retrieval — neighbor quality:** CWE-precision@5 — of the *other* CVEs retrieved, the
  fraction sharing a CWE weakness class. This is the discriminating metric.
- **Prioritization:** Spearman rank correlation + top-N overlap between our transparent risk
  score and the held-out `cogent_risk_score`. The score is **not fit** to the label, so ρ =
  0.888 measures how well a defensible a-priori model tracks the proprietary one.
- **Groundedness** (`eval.metrics.groundedness`): lexical overlap between generated
  remediation and its retrieved sources — a cheap, no-LLM faithfulness proxy for when the
  generation path is enabled.

Honest limitations of the eval: known-item retrieval is easy by construction; CWE-precision
is a proxy (no human relevance labels); groundedness is lexical, not semantic. A production
version would add a small human-labeled relevance set and an LLM-graded faithfulness rubric.

---

## Configuration

Config loads from three layers, highest priority first: **process env → `.env` →
`config.yaml` → field defaults** (`src/cogent/config.py`, `pydantic-settings`). Set a
baseline in `config.yaml`, override per-environment with `COGENT_*` env vars, no code edits.

Enum-like fields (`retriever_backend`, `rerank_strategy`, `index_granularity`, `log_level`)
are **validated at construction** — a bad value raises immediately rather than failing deep in
a request. At startup the API/scripts call `validate_runtime()` (data files present, cache
writable) and log the fully-resolved config for auditing.

Key knobs:

| Setting | Env | Values | Default |
|---|---|---|---|
| Dense backend | `COGENT_RETRIEVER_BACKEND` | `memory` \| `faiss` | `memory` |
| Reranking | `COGENT_RERANK_STRATEGY` | `llm` \| `heuristic` \| `off` | `llm`* |
| Index granularity | `COGENT_INDEX_GRANULARITY` | `cve` \| `finding` | `cve` |
| Log level | `COGENT_LOG_LEVEL` | standard levels | `INFO` |

\* `llm` auto-falls back to `heuristic` when no `ANTHROPIC_API_KEY` is set.

## Setup

Requires Python 3.11+ (verified on 3.14, Apple Silicon).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# The sample_data/ fixture is already committed — nothing to download.
cp .env.example .env          # optional: add ANTHROPIC_API_KEY to enable Claude synthesis
python scripts/build_index.py # ~25s cold (embeds corpus), then cached to .index_cache/
python scripts/demo.py        # runs all four workflows on the fixture
```

The embedding model (`bge-small-en-v1.5`, ~130 MB) downloads from Hugging Face on first run.
To run against the **full** dataset instead, point `COGENT_DATA_DIR` at the folder holding the
full `vulns_data_scrubbed.json` / `asset_data_scrubbed.json`; `build_index.py` fails fast with a
clear message if data files are missing.

## Usage

**CLI demo (all four workflows):**
```bash
python scripts/demo.py
```

**Evaluation report:**
```bash
python -m cogent.eval.run_eval
```

**API:**
```bash
PYTHONPATH=src uvicorn cogent.api.app:app --port 8077
# interactive docs at http://127.0.0.1:8077/docs
```

| Endpoint | Purpose |
|---|---|
| `GET /health`, `GET /stats` | liveness + corpus stats |
| `POST /retrieve` | raw hybrid retrieval; `mode` = bm25\|dense\|hybrid (demo the tradeoff) |
| `GET /prioritize?top_n=&min_cvss=` | ranked vulnerabilities with score breakdown |
| `GET /blast-radius/{cve_id}` | affected assets + exposure summary |
| `POST /remediate` | grounded remediation for a `cve_id` or free-text `query` |
| `POST /mitigate-asset` | prioritized fix plan for an `asset_id` |

```bash
curl -s localhost:8077/blast-radius/CVE-2016-2183
curl -s -X POST localhost:8077/retrieve -H 'content-type: application/json' \
     -d '{"query":"weak 3DES cipher birthday attack TLS","mode":"hybrid","k":3}'
curl -s -X POST localhost:8077/remediate -H 'content-type: application/json' \
     -d '{"cve_id":"CVE-2023-48795","top_k":4}'
```

**Tests:** `PYTHONPATH=src pytest tests/ -q`

---

## Sample requests & responses

Real responses captured from a running instance. Long prose fields are trimmed with `…`.
Reranking + `remediation` prose require `ANTHROPIC_API_KEY`; without it those steps use the
deterministic fallback and `generation_mode` reads `extractive_fallback`.

### `GET /health`
```jsonc
{ "status": "ok", "llm_enabled": true }
```

### `POST /retrieve` — hybrid retrieval, showing the lexical-vs-semantic tradeoff
```bash
curl -s -X POST localhost:8077/retrieve -H 'content-type: application/json' \
  -d '{"query":"weak 3DES cipher birthday attack TLS","mode":"hybrid","k":3}'
```
```jsonc
{
  "query": "weak 3DES cipher birthday attack TLS",
  "mode": "hybrid",
  "results": [
    { "cve_id": "CVE-2016-2183", "title": "Sweet32 Attack on DES and Triple DES Ciphers in Protocols",
      "score": 0.0333, "bm25_rank": 0, "dense_rank": 0, "text": "Sweet32 Attack on DES and Triple DES …" },
    { "cve_id": "CVE-2023-48795", "title": "SSH Protocol Vulnerability Allows Remote Attackers to Bypass Integrity Checks",
      "score": 0.0305, "bm25_rank": 11, "dense_rank": 2, "text": "The Terrapin attack exploits weaknesses …" },
    { "cve_id": "CVE-2024-45410", "title": "Traefik HTTP Header Manipulation Vulnerability",
      "score": 0.0164, "bm25_rank": null, "dense_rank": 1, "text": "…" }
  ]
}
```
> `bm25_rank`/`dense_rank` expose *why* each result surfaced: Sweet32 is agreed by both; the
> Terrapin/SSH result is recovered by dense (rank 2) despite a poor BM25 rank (11); Traefik is
> dense-only (`bm25_rank: null`). That is the hybrid fusion earning its place.

### `GET /prioritize?top_n=3`
```jsonc
{
  "results": [
    {
      "cve_id": "CVE-2023-48795",
      "title": "SSH Protocol Vulnerability Allows Remote Attackers to Bypass Integrity Checks",
      "risk_score": 6.66,
      "components": { "cvss": 0.59, "epss": 0.9647, "known_exploit": 0.0,
                      "asset_criticality": 1.0, "internet_facing": 1.0, "pci": 1.0 },
      "context": { "max_criticality": 5, "internet_facing": true, "pci": true },
      "affected_asset_count": 4,
      "cogent_risk_score": 10.0,
      "explanation": "elevated exploit probability (EPSS 0.96); exposed on internet-facing assets; affects business-critical hosts; in PCI scope"
    }
    // … CVE-2024-36971 (risk 5.36, label 7.8), CVE-2022-23943 (risk 5.25, label 9.3)
  ]
}
```

### `GET /blast-radius/CVE-2016-2183`
```jsonc
{
  "cve_id": "CVE-2016-2183", "found": true,
  "title": "Sweet32 Attack on DES and Triple DES Ciphers in Protocols",
  "cvss": 7.5, "epss": 0.00528, "known_exploit": false, "cwes": ["CWE-200"],
  "summary": {
    "total_affected_assets": 8, "critical_assets": 1, "internet_facing_assets": 1,
    "os_breakdown": { "windows": 1, "Ubuntu Linux 20.04.6": 7 }
  },
  "exposure_narrative": "8 asset(s) affected; 1 business-critical, 1 internet-facing.",
  "assets": [
    { "asset_id": "296949652", "name": "dev-okta-radius-agent", "criticality": 5,
      "internet_facing": true, "os": "windows",
      "open_ports": "139/TCP (?), 135/TCP (DCERPC_Endpoint_Mapper), 445/TCP (SMBv2), …" }
    // … 7 more, most-exposed first
  ]
}
```

### `POST /remediate` — guided decomposition → reranked citations → grounded generation
```bash
curl -s -X POST localhost:8077/remediate -H 'content-type: application/json' \
  -d '{"cve_id":"CVE-2016-2183","top_k":4}'
```
```jsonc
{
  "target": "CVE-2016-2183",
  "query_decomposition": [
    { "query": "Sweet32 Attack on DES and Triple DES …", "intent": "the vulnerability itself" },
    { "query": "mitigation and compensating controls for information exposure …", "intent": "weakness-class mitigation" },
    { "query": "patched versions and upgrade fix: …", "intent": "patch / fixed versions" },
    { "query": "General remote services hardening for Sweet32 …", "intent": "category-level hardening" }
  ],
  "retrieval_mode": "hybrid",
  "generation_mode": "llm",
  "sources": [
    { "cve_id": "CVE-2016-2183", "cwes": ["CWE-200"], "category": "General remote services",
      "matched_intents": ["the vulnerability itself", "patch / fixed versions"],
      "retrieval_score": 0.0333, "rerank_score": 1.0,
      "rerank_justification": "Exact match: the CVE-2016-2183 Sweet32 passage describing DES/3DES birthday attack on TLS, SSH, IPSec.",
      "text": "Sweet32 Attack on DES and Triple DES Ciphers …" },
    { "cve_id": "CVE-2023-48795", "rerank_score": 0.1,
      "rerank_justification": "Terrapin attack on SSH integrity checks, unrelated cipher weakness class.", "text": "…" }
    // … reranked, diversified to ≤2 chunks per CVE
  ],
  "remediation": "## (1) Summary\nThe system offers DES / Triple DES (3DES) cipher suites … Sweet32 birthday attack (CVE-2016-2183) …\n## (2) Prioritized remediation steps\n1. Disable DES/3DES (and 64-bit block ciphers) from all TLS/SSH/IPSec configs …\n2. Patch per the versions in the CVE record: OPENSSL1-1.0.1G-0.52.1, … (verify against your vendor advisory)\n## (3) Compensating controls …\n## (4) Evidence used\n- CVE-2016-2183 — primary source … (CVE-2023-48795 was retrieved but is an unrelated SSH issue)"
}
```
> The generation cites the **exact patched package versions from the retrieved `diagnosis`**
> and explicitly flags where the context lacks data instead of inventing it — the anti-
> hallucination instruction working.

### `POST /mitigate-asset` — prioritized fix plan for one host
```bash
curl -s -X POST localhost:8077/mitigate-asset -H 'content-type: application/json' \
  -d '{"asset_id":"296949652","top_vulns":3}'
```
```jsonc
{
  "asset_id": "296949652", "found": true,
  "host_context": { "name": "dev-okta-radius-agent", "os": "windows",
    "internet_facing": true, "criticality": 5, "total_findings": 1 },
  "top_vulnerabilities": [
    { "cve_id": "CVE-2016-2183", "risk_score": 3.97,
      "explanation": "high technical severity (CVSS 7.5); exposed on internet-facing assets",
      "evidence": [ /* reranked remediation sources per CVE */ ] }
  ],
  "plan_mode": "llm",
  "remediation_plan": "# Remediation Plan — dev-okta-radius-agent …"
}
```

### Error handling
```bash
curl -s -o /dev/null -w "%{http_code}\n" localhost:8077/blast-radius/CVE-0000-0000   # 404 (unknown CVE)
curl -s -o /dev/null -w "%{http_code}\n" -X POST localhost:8077/remediate \
     -H 'content-type: application/json' -d '{}'                                       # 422 (needs cve_id or query)
```
```jsonc
// 404
{ "detail": "CVE not present in dataset" }
// 422 — pydantic validation
{ "detail": [ { "type": "value_error", "loc": ["body"], "input": {},
               "msg": "Value error, provide either cve_id or query" } ] }
```

---

## Project layout

```
src/cogent/
  config.py              typed settings (env / .env)
  models.py              Finding, Asset, CVEDoc, Chunk, RetrievedChunk
  data/loaders.py        normalize raw JSON → Corpus + lookups
  index/
    chunking.py          prose→chunks; signals→metadata
    embeddings.py        local bge-small dense embeddings
    vector_store.py      pluggable dense backends: memory (exact) | faiss (HNSW)
    bm25_store.py        in-process BM25 lexical search
    hybrid.py            RRF fusion + metadata filtering + persistence
  rerank/reranker.py     LLM reranker (+justification) & heuristic fallback
  llm/claude.py          thin Claude wrapper, degrades w/o key
  workflows/
    decompose.py         guided-retrieval sub-query decomposition
    blast_radius.py      (1) affected-asset join
    prioritize.py        (3) transparent risk scoring
    remediate.py         (4) RAG remediation w/ citations
    mitigate_asset.py    (2) per-asset mitigation plan
  eval/metrics.py        retrieval + prioritization + groundedness metrics
  api/app.py             FastAPI service
  api/schemas.py         request/response models
config.py                layered settings + validation (see Configuration)
config.yaml              optional baseline config
scripts/                 build_index.py, demo.py
tests/                   smoke tests (11, incl. backend-parity + config validation)
```

---

## What I'd do next

- **Relevance-labeled eval set** — a few hundred human-judged (query, passage) pairs to
  replace the CWE-precision proxy, plus an LLM-graded faithfulness rubric for generation.
- **Domain-tuned embeddings** — fine-tune or swap in a security-specific embedding; measure
  CWE-precision lift before/after.
- **Cross-encoder reranker** — a local cross-encoder as a middle tier between retrieval and
  the (costlier) LLM reranker.
- **Scale-out** — the FAISS-HNSW backend already exists behind the `VectorBackend` interface;
  next would be an OpenSearch adapter for distributed lexical search and `faiss.write_index`
  persistence once rebuild-from-vectors gets slow.
- **Caching + streaming** — cache LLM syntheses per (cve, evidence-hash); stream generation to
  the API for responsiveness.

## Known limitations

- Corpus is a static snapshot (512 CVEs); no live feed ingestion.
- `known_exploit` is populated on only one CVE in this scrub, so the KEV signal is
  under-exercised (the scoring path is correct; the data is thin).
- Generation quality is only as good as the retrieved evidence; when the dataset lacks a
  concrete patch, the model is instructed to say so and recommend compensating controls
  rather than fabricate versions.
