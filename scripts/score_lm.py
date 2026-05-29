#!/usr/bin/env python
"""D5: Score cleaned articles with Loughran-McDonald 2020 lexicon.

Reads data/processed/sentiment/articles_<hash>.parquet, scores each article's
title using the LM 2020 master dictionary with flip-mode negation, and writes:
  data/processed/sentiment/lm_scores_<hash>.parquet
  data/processed/sentiment/lm_scores_<hash>.meta.json

Lexicon acquisition:
  Download LM 2020 Master Dictionary from:
    https://sraf.nd.edu/loughranmcdonald-master-dictionary/
  Save as: data/raw/lexicons/lm_2020_master_dict.csv

Resume semantics: articles already present in the output (keyed on article_hash)
are skipped — safe to re-run after interruption.

Usage:
    python scripts/score_lm.py
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd  # noqa: E402

from spy_v2.sentiment.lm import load_lm_config, load_lm_dictionary, score_text  # noqa: E402
from spy_v2.sentiment.queries import load_query_config, query_hash  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> int:
    config_dir = REPO_ROOT / "config"
    cfg = load_query_config(config_dir)
    qhash = query_hash(cfg)
    lm_cfg = load_lm_config(config_dir)

    proc_dir = REPO_ROOT / "data" / "processed" / "sentiment"
    articles_path = proc_dir / f"articles_{qhash}.parquet"
    out_path = proc_dir / f"lm_scores_{qhash}.parquet"
    meta_path = proc_dir / f"lm_scores_{qhash}.meta.json"

    if not articles_path.exists():
        logger.error("Cleaned articles not found: %s", articles_path)
        logger.error("Run: python scripts/build_clean_sentiment_articles.py")
        return 1

    lexicon_path = REPO_ROOT / lm_cfg.lexicon_path
    try:
        positive_words, negative_words, negating_words = load_lm_dictionary(lexicon_path)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1

    negation_words = negating_words | set(lm_cfg.negation_words)

    logger.info("Loading cleaned articles from %s", articles_path.relative_to(REPO_ROOT))
    articles = pd.read_parquet(articles_path)
    logger.info("Articles: %d", len(articles))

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
        return 0

    texts = to_score["title"].fillna("").tolist()
    logger.info("Scoring %d articles ...", len(texts))

    results = [
        score_text(
            text,
            positive_words,
            negative_words,
            negation_words,
            lm_cfg.negation_mode,
            lm_cfg.negation_window_tokens,
        )
        for text in texts
    ]

    scored_df = to_score[["article_hash"]].copy().reset_index(drop=True)
    scored_df["positive_count"] = [r["positive_count"] for r in results]
    scored_df["negative_count"] = [r["negative_count"] for r in results]
    scored_df["negation_adjusted_positive_count"] = [
        r["negation_adjusted_positive_count"] for r in results
    ]
    scored_df["negation_adjusted_negative_count"] = [
        r["negation_adjusted_negative_count"] for r in results
    ]
    scored_df["token_count"] = [r["token_count"] for r in results]
    scored_df["lm_score"] = [r["lm_score"] for r in results]

    if already_scored:
        existing = pd.read_parquet(out_path)
        scored_df = pd.concat([existing, scored_df], ignore_index=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    scored_df.to_parquet(out_path, index=False)
    logger.info("Wrote %d scores to %s", len(scored_df), out_path.relative_to(REPO_ROOT))

    meta = {
        "lexicon_version": lm_cfg.lexicon_version,
        "negation_mode": lm_cfg.negation_mode,
        "negation_window_tokens": lm_cfg.negation_window_tokens,
        "positive_word_count": len(positive_words),
        "negative_word_count": len(negative_words),
        "negating_word_count": len(negating_words),
        "row_count": len(scored_df),
        "retrieval_timestamp": datetime.now(UTC).isoformat(),
        "query_hash": qhash,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("Metadata: %s", meta_path.relative_to(REPO_ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
