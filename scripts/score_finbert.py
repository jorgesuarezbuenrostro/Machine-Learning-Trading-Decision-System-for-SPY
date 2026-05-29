#!/usr/bin/env python
"""D4: Score cleaned articles with FinBERT (SHA-pinned).

Reads data/processed/sentiment/articles_<hash>.parquet, scores each article's
title with FinBERT, and writes:
  data/processed/sentiment/finbert_scores_<hash>.parquet
  data/processed/sentiment/finbert_scores_<hash>.meta.json

Resume semantics: articles already present in the output (keyed on article_hash)
are skipped — safe to re-run after interruption.

Usage:
    python scripts/score_finbert.py [--batch-size N]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from spy_v2.sentiment.queries import load_query_config, query_hash  # noqa: E402
from spy_v2.sentiment.scoring import load_finbert_config, score_texts  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    args = parser.parse_args()

    config_dir = REPO_ROOT / "config"
    cfg = load_query_config(config_dir)
    qhash = query_hash(cfg)
    finbert_cfg = load_finbert_config(config_dir)

    proc_dir = REPO_ROOT / "data" / "processed" / "sentiment"
    articles_path = proc_dir / f"articles_{qhash}.parquet"
    out_path = proc_dir / f"finbert_scores_{qhash}.parquet"
    meta_path = proc_dir / f"finbert_scores_{qhash}.meta.json"

    if not articles_path.exists():
        logger.error("Cleaned articles not found: %s", articles_path)
        logger.error("Run: python scripts/build_clean_sentiment_articles.py")
        return 1

    logger.info("Loading cleaned articles from %s", articles_path.relative_to(REPO_ROOT))
    articles = pd.read_parquet(articles_path)
    logger.info("Articles: %d", len(articles))

    # Resume: skip already-scored articles
    already_scored: set[str] = set()
    if out_path.exists():
        existing = pd.read_parquet(out_path)
        already_scored = set(existing["article_hash"].tolist())
        logger.info(
            "Resuming: %d already scored, %d remaining",
            len(already_scored),
            len(articles) - len(already_scored),
        )

    to_score = articles[~articles["article_hash"].isin(already_scored)].copy()
    if to_score.empty:
        logger.info("All articles already scored — nothing to do")
        if not out_path.exists():
            # Write empty scores parquet so downstream pipeline doesn't fail on missing file
            empty = pd.DataFrame(
                columns=[
                    "article_hash",
                    "prob_positive",
                    "prob_neutral",
                    "prob_negative",
                    "sent_score",
                ]
            )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            empty.to_parquet(out_path, index=False)
            meta = {
                "model_id": finbert_cfg.model_id,
                "model_sha": finbert_cfg.model_sha,
                "torch_version": torch.__version__,
                "transformers_version": __import__("transformers").__version__,
                "device": finbert_cfg.device,
                "seed": finbert_cfg.seed,
                "row_count": 0,
                "retrieval_timestamp": datetime.now(UTC).isoformat(),
                "query_hash": qhash,
            }
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            logger.info("Wrote empty scores parquet (0 articles to score)")
        return 0

    texts = to_score["title"].fillna("").tolist()
    batch_size = args.batch_size or finbert_cfg.batch_size
    logger.info("Scoring %d articles (batch_size=%d) ...", len(texts), batch_size)
    scores = score_texts(texts, cfg=finbert_cfg, batch_size=batch_size)

    scored_df = to_score[["article_hash"]].copy().reset_index(drop=True)
    scored_df["prob_positive"] = [s["prob_positive"] for s in scores]
    scored_df["prob_neutral"] = [s["prob_neutral"] for s in scores]
    scored_df["prob_negative"] = [s["prob_negative"] for s in scores]
    scored_df["sent_score"] = [s["sent_score"] for s in scores]

    # Merge with previously scored
    if already_scored:
        existing = pd.read_parquet(out_path)
        scored_df = pd.concat([existing, scored_df], ignore_index=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    scored_df.to_parquet(out_path, index=False)
    logger.info("Wrote %d scores to %s", len(scored_df), out_path.relative_to(REPO_ROOT))

    meta = {
        "model_id": finbert_cfg.model_id,
        "model_sha": finbert_cfg.model_sha,
        "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
        "device": finbert_cfg.device,
        "seed": finbert_cfg.seed,
        "row_count": len(scored_df),
        "retrieval_timestamp": datetime.now(UTC).isoformat(),
        "query_hash": qhash,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("Metadata: %s", meta_path.relative_to(REPO_ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
