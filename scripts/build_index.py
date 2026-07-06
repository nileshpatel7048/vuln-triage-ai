"""Build (or rebuild) the retrieval index and cache it to disk.

Usage:
    python scripts/build_index.py [--force]

Loading the corpus + embedding the chunks takes ~25s cold; after this the API and
eval start instantly from the cache in .index_cache/.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cogent.config import get_settings, setup_logging  # noqa: E402
from cogent.data.loaders import Corpus  # noqa: E402
from cogent.index.hybrid import HybridIndex  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="rebuild even if cache exists")
    args = ap.parse_args()

    setup_logging()
    s = get_settings()
    s.validate_runtime(require_data=True)
    print(f"resolved config: {s.resolved()}")
    if args.force and s.cache_path.exists():
        shutil.rmtree(s.cache_path)

    t = time.time()
    corpus = Corpus.load()
    print(f"corpus loaded in {time.time()-t:.1f}s: {corpus.stats()}")

    t = time.time()
    index = HybridIndex.load_or_build(corpus)
    print(f"index ready in {time.time()-t:.1f}s: {len(index.chunks)} chunks -> {s.cache_path}")


if __name__ == "__main__":
    main()
