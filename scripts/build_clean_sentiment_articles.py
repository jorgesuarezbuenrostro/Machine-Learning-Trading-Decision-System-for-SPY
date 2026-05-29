#!/usr/bin/env python
"""D3: Clean raw GDELT articles and assign NYSE close-aligned signal dates.

Reads raw GDELT parquet, applies clean_articles(), writes:
  data/processed/sentiment/articles_<config_hash>.parquet

Usage:
    python scripts/build_clean_sentiment_articles.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd  # noqa: E402

from spy_v2.sentiment.clean import clean_articles  # noqa: E402
from spy_v2.sentiment.queries import load_query_config, query_hash  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> int:
    config_dir = REPO_ROOT / "config"
    cfg = load_query_config(config_dir)
    qhash = query_hash(cfg)

    raw_path = REPO_ROOT / "data" / "raw" / "sentiment" / "gdelt" / f"gdelt_{qhash}.parquet"
    if not raw_path.exists():
        logger.error("Raw GDELT parquet not found: %s", raw_path)
        logger.error("Run: python scripts/collect_gdelt.py")
        return 1

    logger.info("Loading raw GDELT articles from %s", raw_path.relative_to(REPO_ROOT))
    raw = pd.read_parquet(raw_path)
    logger.info("Raw rows: %d", len(raw))

    cleaned = clean_articles(raw)
    logger.info("Cleaned rows: %d", len(cleaned))

    out_dir = REPO_ROOT / "data" / "processed" / "sentiment"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"articles_{qhash}.parquet"
    cleaned.to_parquet(out_path, index=False)
    logger.info("Wrote cleaned articles to %s", out_path.relative_to(REPO_ROOT))

    # Non-empty text rate
    rate = (cleaned["title"].str.strip() != "").mean()
    logger.info("Non-empty title rate: %.1f%%", rate * 100)
    if rate < 0.90:
        logger.error("Non-empty title rate < 90%% — FAIL")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
