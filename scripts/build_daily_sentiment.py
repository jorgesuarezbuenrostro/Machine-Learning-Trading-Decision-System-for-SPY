#!/usr/bin/env python
"""D6: Build daily sentiment feature panel (17 Phase C reserved contracts).

Reads:
  data/processed/sentiment/articles_<hash>.parquet
  data/processed/sentiment/finbert_scores_<hash>.parquet
  (optional) data/features/features_<config_hash>.parquet  — for interaction features

Writes:
  data/features/sentiment_daily_<hash>.parquet
  data/features/sentiment_daily_<hash>.meta.json

Usage:
    python scripts/build_daily_sentiment.py [--scorer finbert|lm]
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
import pandas_market_calendars as mcal  # noqa: E402

from spy_v2.config import load_config  # noqa: E402
from spy_v2.sentiment.aggregate import (  # noqa: E402
    EXPECTED_SENTIMENT_FEATURES,
    build_sentiment_panel,
    load_registry,
)
from spy_v2.sentiment.queries import load_query_config, query_hash  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scorer",
        choices=["finbert", "lm"],
        default="finbert",
        help="Which scorer's scores to aggregate (default: finbert)",
    )
    args = parser.parse_args()

    config_dir = REPO_ROOT / "config"
    cfg = load_config(config_dir)
    query_cfg = load_query_config(config_dir)
    qhash = query_hash(query_cfg)

    # Verify registry
    try:
        registry = load_registry(config_dir)
        logger.info("Registry verified: %d contracts", len(registry["contracts"]))
    except Exception as exc:
        logger.error("Registry verification failed: %s", exc)
        return 1

    proc_dir = REPO_ROOT / "data" / "processed" / "sentiment"
    articles_path = proc_dir / f"articles_{qhash}.parquet"
    score_col = "sent_score" if args.scorer == "finbert" else "lm_score"
    scores_path = proc_dir / f"{args.scorer}_scores_{qhash}.parquet"

    if not articles_path.exists():
        logger.error("Clean articles not found: %s", articles_path)
        return 1
    if not scores_path.exists():
        logger.error("%s scores not found: %s", args.scorer, scores_path)
        return 1

    articles = pd.read_parquet(articles_path)
    scores = pd.read_parquet(scores_path)
    logger.info("Articles: %d, scores: %d", len(articles), len(scores))

    # NYSE trading days for trainable window
    from datetime import timedelta  # noqa: PLC0415

    nyse = mcal.get_calendar("NYSE")
    schedule = nyse.schedule(
        start_date=cfg.data.window_start,
        end_date=cfg.data.holdout_start - timedelta(days=1),
    )
    trading_days = mcal.date_range(schedule, frequency="1D").normalize()
    logger.info(
        "Trading days: %d (%s to %s)",
        len(trading_days),
        trading_days[0].date(),
        trading_days[-1].date(),
    )

    # Try to load Phase C feature panel for interaction features
    features_dir = REPO_ROOT / "data" / "features"
    feature_panels = (
        sorted(features_dir.glob("features_*.parquet")) if features_dir.exists() else []
    )
    macro = None
    if feature_panels:
        try:
            macro = pd.read_parquet(feature_panels[-1])
            macro.index = pd.to_datetime(macro.index)
            logger.info("Loaded Phase C panel for interactions: %s", feature_panels[-1].name)
        except Exception as exc:
            logger.warning("Could not load Phase C panel: %s — interactions will be NaN", exc)

    panel = build_sentiment_panel(articles, scores, trading_days, score_col=score_col, macro=macro)
    logger.info("Sentiment panel: %d rows × %d cols", len(panel), len(panel.columns))

    out_dir = REPO_ROOT / "data" / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"sentiment_daily_{qhash}.parquet"
    panel.to_parquet(out_path)
    logger.info("Wrote: %s", out_path.relative_to(REPO_ROOT))

    meta = {
        "scorer": args.scorer,
        "score_col": score_col,
        "query_hash": qhash,
        "registry_format_version": registry["registry_format_version"],
        "contracts_count": len(registry["contracts"]),
        "feature_columns": EXPECTED_SENTIMENT_FEATURES,
        "macro_panel_used": macro is not None,
        "row_count": len(panel),
        "trading_days_start": str(trading_days[0].date()),
        "trading_days_end": str(trading_days[-1].date()),
        "retrieval_timestamp": datetime.now(UTC).isoformat(),
    }
    meta_path = out_dir / f"sentiment_daily_{qhash}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("Metadata: %s", meta_path.relative_to(REPO_ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
