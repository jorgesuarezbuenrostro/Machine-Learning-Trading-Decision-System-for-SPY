"""D6: Daily sentiment aggregation into 17 Phase C reserved contracts.

Reads clean articles (with eligible_signal_date) and FinBERT/LM scores,
groups by eligible_signal_date, and produces a daily feature panel with
exactly 17 columns matching the Phase C lag contract registry.

Missing-day policy:
  - averages: NaN
  - counts: 0
  - ratios: NaN when denominator == 0
  - rolling features: explicit min_periods (partial windows allowed)
  - interaction features: propagate NaN, never imputed

Macro column mapping (Phase C feature panel names):
  vix_z20 → sent_x_vix_z20_lag1
  move_z20 → sent_x_move_z20_lag1
  uso_z20 → sent_x_uso_z20_lag1
  vix_z20 → sent_bearish_ratio_x_vix_z20_lag1
  bollinger_width → sent_news_count_x_bollinger_width_lag1
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

EXPECTED_SENTIMENT_FEATURES = [
    "sent_avg_lag1",
    "sent_std_lag1",
    "sent_balance_lag1",
    "sent_bullish_ratio_lag1",
    "sent_bearish_ratio_lag1",
    "sent_news_count_lag1",
    "sent_change_1d_lag1",
    "sent_ma3_lag1",
    "sent_ma5_lag1",
    "sent_vol_5_lag1",
    "sent_extreme_bullish_lag1",
    "sent_extreme_bearish_lag1",
    "sent_x_vix_z20_lag1",
    "sent_x_move_z20_lag1",
    "sent_x_uso_z20_lag1",
    "sent_bearish_ratio_x_vix_z20_lag1",
    "sent_news_count_x_bollinger_width_lag1",
]

_INTERACTION_COLS = [
    "sent_x_vix_z20_lag1",
    "sent_x_move_z20_lag1",
    "sent_x_uso_z20_lag1",
    "sent_bearish_ratio_x_vix_z20_lag1",
    "sent_news_count_x_bollinger_width_lag1",
]

_REGISTRY_FILENAME = "phase_c_lag_contract_registry.yaml"
_REGISTRY_HASH_FILENAME = "phase_c_lag_contract_registry.sha256"

_EXTREME_BULLISH_THRESHOLD = 0.4
_EXTREME_BEARISH_THRESHOLD = -0.4


def load_registry(config_dir: Path) -> dict[str, Any]:
    """Load and hash-verify the Phase C lag contract registry."""
    import yaml  # noqa: PLC0415

    registry_path = config_dir / "feature_contracts" / _REGISTRY_FILENAME
    hash_path = config_dir / "feature_contracts" / _REGISTRY_HASH_FILENAME

    if not registry_path.exists():
        raise FileNotFoundError(f"Registry not found: {registry_path}")

    content = registry_path.read_bytes()
    actual_hash = hashlib.sha256(content).hexdigest()

    if hash_path.exists():
        expected_hash = hash_path.read_text(encoding="utf-8").strip()
        if actual_hash != expected_hash:
            raise ValueError(
                f"Registry hash mismatch: expected {expected_hash!r}, got {actual_hash!r}. "
                "The Phase C contract registry has been modified."
            )
        logger.debug("Registry hash verified: %s", actual_hash[:16])
    else:
        logger.warning("Registry hash file not found — skipping hash verification: %s", hash_path)

    return yaml.safe_load(content)


def aggregate_daily_sentiment(
    articles: pd.DataFrame,
    scores: pd.DataFrame,
    trading_days: pd.DatetimeIndex,
    score_col: str = "sent_score",
) -> pd.DataFrame:
    """Aggregate scored articles into 12 pure-sentiment daily features.

    Parameters
    ----------
    articles:
        Clean articles with columns: article_hash, eligible_signal_date (date objects).
    scores:
        Scored articles with columns: article_hash, <score_col>.
    trading_days:
        NYSE trading day index (DatetimeIndex) covering the full period.
    score_col:
        Column in scores to aggregate (default: sent_score for FinBERT).

    Returns
    -------
    pd.DataFrame indexed by trading day with 12 pure-sentiment columns.
    """
    merged = articles[["article_hash", "eligible_signal_date"]].merge(
        scores[["article_hash", score_col]], on="article_hash", how="inner"
    )

    # Normalise eligible_signal_date to tz-naive Timestamp for alignment with feature panel
    merged["date"] = pd.to_datetime(merged["eligible_signal_date"])

    # Strip timezone from trading_days so the skeleton index is tz-naive — matching the
    # Phase C feature panel index (datetime64[ms], no tz). mcal.date_range returns UTC.
    tz_naive_days = trading_days.tz_localize(None) if trading_days.tz is not None else trading_days

    # Build full-period skeleton (all trading days, counts default to 0)
    out = pd.DataFrame(index=tz_naive_days)
    out.index.name = "date"

    grouped = merged.groupby("date")[score_col]

    out["sent_avg_lag1"] = grouped.mean()
    out["sent_std_lag1"] = grouped.std(ddof=1)
    out["sent_news_count_lag1"] = grouped.count().reindex(tz_naive_days).fillna(0).astype(int)

    # Bullish / bearish
    bullish_counts = merged[merged[score_col] > 0].groupby("date")[score_col].count()
    bearish_counts = merged[merged[score_col] < 0].groupby("date")[score_col].count()

    bc = bullish_counts.reindex(tz_naive_days).fillna(0)
    berc = bearish_counts.reindex(tz_naive_days).fillna(0)
    n = out["sent_news_count_lag1"]

    out["sent_balance_lag1"] = (bc - berc).where(n > 0)
    out["sent_bullish_ratio_lag1"] = (bc / n).where(n > 0)
    out["sent_bearish_ratio_lag1"] = (berc / n).where(n > 0)

    # Rolling features (explicit min_periods so partial windows are computed)
    avg = out["sent_avg_lag1"]
    out["sent_change_1d_lag1"] = avg.diff(1)
    out["sent_ma3_lag1"] = avg.rolling(window=3, min_periods=1).mean()
    out["sent_ma5_lag1"] = avg.rolling(window=5, min_periods=1).mean()
    out["sent_vol_5_lag1"] = avg.rolling(window=5, min_periods=2).std(ddof=1)

    # Binary flags based on daily average
    out["sent_extreme_bullish_lag1"] = (avg > _EXTREME_BULLISH_THRESHOLD).astype(float)
    out["sent_extreme_bearish_lag1"] = (avg < _EXTREME_BEARISH_THRESHOLD).astype(float)

    # Days with NaN avg (no articles) → binary flags also NaN
    out.loc[avg.isna(), "sent_extreme_bullish_lag1"] = float("nan")
    out.loc[avg.isna(), "sent_extreme_bearish_lag1"] = float("nan")

    return out


def add_interaction_features(
    daily: pd.DataFrame,
    macro: pd.DataFrame,
) -> pd.DataFrame:
    """Add 5 interaction features using Phase C macro/technical columns.

    Parameters
    ----------
    daily:
        Output of aggregate_daily_sentiment (12 pure-sentiment features).
    macro:
        Phase C feature panel with columns: vix_z20, uso_z20, move_z20, bollinger_width.
        Indexed by trading day (DatetimeIndex).

    Returns
    -------
    DataFrame with interaction columns added. NaN propagates naturally.
    """
    joined = macro.reindex(daily.index)

    vix = joined.get("vix_z20")
    uso = joined.get("uso_z20")
    move = joined.get("move_z20")
    bw = joined.get("bollinger_width")

    avg = daily["sent_avg_lag1"]
    bear_ratio = daily["sent_bearish_ratio_lag1"]
    count = daily["sent_news_count_lag1"].astype(float)

    daily["sent_x_vix_z20_lag1"] = avg * vix if vix is not None else float("nan")
    daily["sent_x_move_z20_lag1"] = avg * move if move is not None else float("nan")
    daily["sent_x_uso_z20_lag1"] = avg * uso if uso is not None else float("nan")
    daily["sent_bearish_ratio_x_vix_z20_lag1"] = (
        bear_ratio * vix if vix is not None else float("nan")
    )
    daily["sent_news_count_x_bollinger_width_lag1"] = count * bw if bw is not None else float("nan")

    return daily


def build_sentiment_panel(
    articles: pd.DataFrame,
    scores: pd.DataFrame,
    trading_days: pd.DatetimeIndex,
    score_col: str = "sent_score",
    macro: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build complete 17-feature daily sentiment panel.

    Interaction features are NaN when macro is None.
    """
    daily = aggregate_daily_sentiment(articles, scores, trading_days, score_col)

    if macro is not None:
        daily = add_interaction_features(daily, macro)
    else:
        for col in _INTERACTION_COLS:
            daily[col] = float("nan")

    missing = [c for c in EXPECTED_SENTIMENT_FEATURES if c not in daily.columns]
    if missing:
        raise ValueError(f"Panel is missing required sentiment columns: {missing}")

    return daily[EXPECTED_SENTIMENT_FEATURES]
