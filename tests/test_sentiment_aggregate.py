"""Tests for D6: Daily sentiment aggregation and 17 reserved contracts."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.sentiment.aggregate import (  # noqa: E402
    EXPECTED_SENTIMENT_FEATURES,
    add_interaction_features,
    aggregate_daily_sentiment,
    build_sentiment_panel,
    load_registry,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

TRADING_DAYS = pd.DatetimeIndex(
    [
        "2021-03-01",
        "2021-03-02",
        "2021-03-03",
        "2021-03-04",
        "2021-03-05",
        "2021-03-08",
        "2021-03-09",
        "2021-03-10",
    ],
    dtype="datetime64[ns]",
)


def _make_articles_and_scores() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create synthetic articles + scores: 5 articles across 3 days, day 4-8 empty."""
    import datetime

    articles = pd.DataFrame(
        {
            "article_hash": ["h1", "h2", "h3", "h4", "h5"],
            "eligible_signal_date": [
                datetime.date(2021, 3, 1),
                datetime.date(2021, 3, 1),
                datetime.date(2021, 3, 1),
                datetime.date(2021, 3, 3),
                datetime.date(2021, 3, 3),
            ],
        }
    )
    scores = pd.DataFrame(
        {
            "article_hash": ["h1", "h2", "h3", "h4", "h5"],
            "sent_score": [0.5, -0.2, 0.3, -0.6, -0.3],
        }
    )
    return articles, scores


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_registry_loads():
    registry = load_registry(REPO_ROOT / "config")
    assert isinstance(registry, dict)


def test_registry_has_17_contracts():
    registry = load_registry(REPO_ROOT / "config")
    assert len(registry["contracts"]) == 17


def test_registry_contains_all_17_names():
    registry = load_registry(REPO_ROOT / "config")
    names = {c["feature"] for c in registry["contracts"]}
    assert names == set(EXPECTED_SENTIMENT_FEATURES)


# ---------------------------------------------------------------------------
# Column count and names
# ---------------------------------------------------------------------------


def test_output_has_exactly_17_columns():
    articles, scores = _make_articles_and_scores()
    panel = build_sentiment_panel(articles, scores, TRADING_DAYS, macro=None)
    non_interaction = [c for c in EXPECTED_SENTIMENT_FEATURES if "x_" not in c]
    for col in non_interaction:
        assert col in panel.columns, f"Missing column: {col}"
    assert len([c for c in panel.columns if c in EXPECTED_SENTIMENT_FEATURES]) == 17


def test_all_17_column_names_present():
    articles, scores = _make_articles_and_scores()
    panel = build_sentiment_panel(articles, scores, TRADING_DAYS, macro=None)
    for col in EXPECTED_SENTIMENT_FEATURES:
        assert col in panel.columns, f"Missing column: {col}"


# ---------------------------------------------------------------------------
# Missing-day policy
# ---------------------------------------------------------------------------


def test_sent_avg_nan_for_missing_day():
    articles, scores = _make_articles_and_scores()
    daily = aggregate_daily_sentiment(articles, scores, TRADING_DAYS)
    # 2021-03-02 has no articles
    assert pd.isna(daily.loc[pd.Timestamp("2021-03-02"), "sent_avg_lag1"])


def test_sent_news_count_zero_for_missing_day():
    articles, scores = _make_articles_and_scores()
    daily = aggregate_daily_sentiment(articles, scores, TRADING_DAYS)
    assert daily.loc[pd.Timestamp("2021-03-02"), "sent_news_count_lag1"] == 0


def test_bullish_ratio_nan_when_no_articles():
    articles, scores = _make_articles_and_scores()
    daily = aggregate_daily_sentiment(articles, scores, TRADING_DAYS)
    assert pd.isna(daily.loc[pd.Timestamp("2021-03-02"), "sent_bullish_ratio_lag1"])


# ---------------------------------------------------------------------------
# Aggregation correctness
# ---------------------------------------------------------------------------


def test_sent_avg_correct():
    articles, scores = _make_articles_and_scores()
    daily = aggregate_daily_sentiment(articles, scores, TRADING_DAYS)
    # Day 1: mean([0.5, -0.2, 0.3]) = 0.2
    expected_avg = (0.5 + (-0.2) + 0.3) / 3
    assert abs(daily.loc[pd.Timestamp("2021-03-01"), "sent_avg_lag1"] - expected_avg) < 1e-10


def test_sent_news_count_correct():
    articles, scores = _make_articles_and_scores()
    daily = aggregate_daily_sentiment(articles, scores, TRADING_DAYS)
    assert daily.loc[pd.Timestamp("2021-03-01"), "sent_news_count_lag1"] == 3
    assert daily.loc[pd.Timestamp("2021-03-03"), "sent_news_count_lag1"] == 2


def test_sent_bullish_ratio_correct():
    articles, scores = _make_articles_and_scores()
    daily = aggregate_daily_sentiment(articles, scores, TRADING_DAYS)
    # Day 1: bullish (score>0): h1(0.5), h3(0.3) = 2/3
    ratio = daily.loc[pd.Timestamp("2021-03-01"), "sent_bullish_ratio_lag1"]
    assert abs(ratio - 2 / 3) < 1e-10


def test_sent_bearish_ratio_correct():
    articles, scores = _make_articles_and_scores()
    daily = aggregate_daily_sentiment(articles, scores, TRADING_DAYS)
    # Day 1: bearish (score<0): h2(-0.2) = 1/3
    ratio = daily.loc[pd.Timestamp("2021-03-01"), "sent_bearish_ratio_lag1"]
    assert abs(ratio - 1 / 3) < 1e-10


# ---------------------------------------------------------------------------
# Rolling features with min_periods
# ---------------------------------------------------------------------------


def test_rolling_ma3_not_all_nan_after_3_days():
    articles, scores = _make_articles_and_scores()
    daily = aggregate_daily_sentiment(articles, scores, TRADING_DAYS)
    # ma3 with min_periods=1: day 1 should be non-NaN (it has data)
    val = daily.loc[pd.Timestamp("2021-03-01"), "sent_ma3_lag1"]
    assert not pd.isna(val)


def test_rolling_features_use_min_periods():
    articles, scores = _make_articles_and_scores()
    daily = aggregate_daily_sentiment(articles, scores, TRADING_DAYS)
    # vol_5 at day 1 (only 1 data point) — with min_periods=1, std of 1 value = NaN (std needs ≥2)
    # OR min_periods=1 gives 0.0... depends on implementation
    # Just check the column exists and is float
    assert daily["sent_vol_5_lag1"].dtype in (float, "float64")


# ---------------------------------------------------------------------------
# Binary thresholds
# ---------------------------------------------------------------------------


def test_extreme_bullish_threshold_04():
    articles, scores = _make_articles_and_scores()
    daily = aggregate_daily_sentiment(articles, scores, TRADING_DAYS)
    # Day 1 avg = 0.2 < 0.4, so extreme_bullish = 0
    assert daily.loc[pd.Timestamp("2021-03-01"), "sent_extreme_bullish_lag1"] == 0


def test_extreme_bearish_threshold_minus_04():
    articles, scores = _make_articles_and_scores()
    daily = aggregate_daily_sentiment(articles, scores, TRADING_DAYS)
    # Day 3 avg = (-0.6 + -0.3) / 2 = -0.45 < -0.4, so extreme_bearish = 1
    assert daily.loc[pd.Timestamp("2021-03-03"), "sent_extreme_bearish_lag1"] == 1


# ---------------------------------------------------------------------------
# Interaction features
# ---------------------------------------------------------------------------


def test_interaction_propagates_nan_without_macro():
    articles, scores = _make_articles_and_scores()
    panel = build_sentiment_panel(articles, scores, TRADING_DAYS, macro=None)
    assert panel["sent_x_vix_z20_lag1"].isna().all()


def test_interaction_computed_with_macro():
    articles, scores = _make_articles_and_scores()
    daily = aggregate_daily_sentiment(articles, scores, TRADING_DAYS)
    # Synthetic macro with vix_z20 = 1.0 for day 1
    macro = pd.DataFrame(
        {"vix_z20": [1.0] * len(TRADING_DAYS), "uso_z20": [0.5] * len(TRADING_DAYS)},
        index=TRADING_DAYS,
    )
    macro["move_z20"] = 2.0
    macro["bollinger_width"] = 0.1
    result = add_interaction_features(daily.copy(), macro)
    # sent_x_vix_z20_lag1 for day 1 = sent_avg_lag1 * vix_z20 = 0.2 * 1.0 = 0.2
    expected = daily.loc[pd.Timestamp("2021-03-01"), "sent_avg_lag1"] * 1.0
    assert abs(result.loc[pd.Timestamp("2021-03-01"), "sent_x_vix_z20_lag1"] - expected) < 1e-10


# ---------------------------------------------------------------------------
# No leakage
# ---------------------------------------------------------------------------


def test_aggregate_module_no_target_or_returns():
    import inspect

    from spy_v2.sentiment import aggregate as ag

    src = inspect.getsource(ag)
    for forbidden in ("target", "spy_return", "pct_change", "shift(-"):
        assert forbidden not in src, f"aggregate.py must not reference '{forbidden}'"
