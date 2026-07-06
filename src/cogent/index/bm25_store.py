"""In-process term-based retrieval (BM25Okapi).

Lexical search matters a lot for security text: exact tokens like CVE IDs,
package/version strings (`openssl1-1.0.1g`), cipher names (`sweet32`, `3des`),
port numbers and CWE IDs are precisely what a dense embedding blurs together.
BM25 over ~500-12k short docs scores in a few ms, so Elasticsearch would be
pure operational overhead at this scale (documented as a scale-out path in the
README).
"""
from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-_][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    # Keep dotted/hyphenated tokens intact (cve-2016-2183, openssl1-1.0.1g).
    return _TOKEN.findall(text.lower())


class BM25Store:
    def __init__(self, texts: list[str], ids: list[str]):
        assert len(texts) == len(ids)
        self.ids = ids
        self._tokenized = [tokenize(t) for t in texts]
        self.bm25 = BM25Okapi(self._tokenized)

    def search(self, query: str, k: int, allowed_ids: set[str] | None = None):
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out = []
        for i in ranked:
            if scores[i] <= 0:
                break
            cid = self.ids[i]
            if allowed_ids is not None and cid not in allowed_ids:
                continue
            out.append((cid, float(scores[i])))
            if len(out) >= k:
                break
        return out
