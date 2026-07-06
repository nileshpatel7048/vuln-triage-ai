"""Run the evaluation suite and print a report. `python -m cogent.eval.run_eval`."""
from __future__ import annotations

import json

from ..data.loaders import Corpus
from ..index.hybrid import HybridIndex
from . import metrics


def main() -> dict:
    corpus = Corpus.load()
    index = HybridIndex.load_or_build(corpus)

    report = {
        "corpus": corpus.stats(),
        "retrieval_quality": metrics.retrieval_quality(index, corpus, k=5),
        "prioritization_quality": metrics.prioritization_quality(corpus),
    }
    print(json.dumps(report, indent=2, default=str))
    return report


if __name__ == "__main__":
    main()
