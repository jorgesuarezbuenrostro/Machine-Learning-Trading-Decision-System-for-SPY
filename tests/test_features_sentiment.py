"""Tests for D7: Sentiment feature panel integration."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.features.sentiment import join_sentiment_panel  # noqa: E402
from spy_v2.sentiment.aggregate import EXPECTED_SENTIMENT_FEATURES  # noqa: E402

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

TRADING_DAYS = pd.DatetimeIndex(
    ["2021-03-01", "2021-03-02", "2021-03-03", "2021-03-04", "2021-03-05"],
    dtype="datetime64[ns]",
)


def _make_feature_panel() -> pd.DataFrame:
    """Minimal Phase-C-style feature panel (non-sentiment cols)."""
    return pd.DataFrame(
        {
            "spy_ret": [0.01, -0.02, 0.005, 0.015, -0.01],
            "vix_z20": [0.5, -0.3, 1.2, 0.0, -0.8],
            "uso_z20": [0.1, 0.2, -0.1, 0.3, 0.0],
            "move_z20": [-0.5, 0.4, 0.7, -0.2, 0.1],
            "bollinger_width": [0.02, 0.03, 0.025, 0.04, 0.035],
            "target": [1, 0, 1, 1, 0],
        },
        index=TRADING_DAYS,
    )


def _make_sentiment_daily() -> pd.DataFrame:
    """Minimal daily sentiment panel with all 17 cols."""
    data = {col: [0.1] * len(TRADING_DAYS) for col in EXPECTED_SENTIMENT_FEATURES}
    data["sent_news_count_lag1"] = [3, 0, 5, 2, 4]
    return pd.DataFrame(data, index=TRADING_DAYS)


# ---------------------------------------------------------------------------
# Join correctness
# ---------------------------------------------------------------------------


def test_join_adds_all_17_sentiment_columns():
    feature_panel = _make_feature_panel()
    sentiment_daily = _make_sentiment_daily()
    joined, _ = join_sentiment_panel(
        feature_panel, sentiment_daily, REPO_ROOT / "config", scorer="finbert"
    )
    for col in EXPECTED_SENTIMENT_FEATURES:
        assert col in joined.columns, f"Missing sentiment column: {col}"


def test_join_preserves_non_sentiment_columns():
    feature_panel = _make_feature_panel()
    sentiment_daily = _make_sentiment_daily()
    joined, _ = join_sentiment_panel(
        feature_panel, sentiment_daily, REPO_ROOT / "config", scorer="finbert"
    )
    for col in feature_panel.columns:
        assert col in joined.columns, f"Non-sentiment column lost: {col}"


def test_joined_panel_has_correct_row_count():
    feature_panel = _make_feature_panel()
    sentiment_daily = _make_sentiment_daily()
    joined, _ = join_sentiment_panel(
        feature_panel, sentiment_daily, REPO_ROOT / "config", scorer="finbert"
    )
    assert len(joined) == len(feature_panel)


def test_no_unregistered_sentiment_columns():
    feature_panel = _make_feature_panel()
    sentiment_daily = _make_sentiment_daily()
    joined, _ = join_sentiment_panel(
        feature_panel, sentiment_daily, REPO_ROOT / "config", scorer="finbert"
    )
    sent_cols = [c for c in joined.columns if c.startswith("sent_")]
    unregistered = set(sent_cols) - set(EXPECTED_SENTIMENT_FEATURES)
    assert not unregistered, f"Unregistered: {unregistered}"


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------


def test_metadata_contains_required_keys():
    feature_panel = _make_feature_panel()
    sentiment_daily = _make_sentiment_daily()
    _, meta = join_sentiment_panel(
        feature_panel, sentiment_daily, REPO_ROOT / "config", scorer="finbert"
    )
    for key in ("source", "scorer", "registry_hash", "sentiment_column_count"):
        assert key in meta, f"Missing metadata key: {key}"


def test_metadata_scorer_matches_argument():
    feature_panel = _make_feature_panel()
    sentiment_daily = _make_sentiment_daily()
    _, meta = join_sentiment_panel(
        feature_panel, sentiment_daily, REPO_ROOT / "config", scorer="lm"
    )
    assert meta["scorer"] == "lm"


def test_metadata_sentiment_column_count_is_17():
    feature_panel = _make_feature_panel()
    sentiment_daily = _make_sentiment_daily()
    _, meta = join_sentiment_panel(
        feature_panel, sentiment_daily, REPO_ROOT / "config", scorer="finbert"
    )
    assert meta["sentiment_column_count"] == 17


# ---------------------------------------------------------------------------
# Holdout log unchanged
# ---------------------------------------------------------------------------


def test_holdout_access_log_unchanged():
    holdout_log = REPO_ROOT / "data" / "results" / "holdout_access.log"
    if holdout_log.exists():
        before = holdout_log.read_text()
    else:
        before = ""

    feature_panel = _make_feature_panel()
    sentiment_daily = _make_sentiment_daily()
    join_sentiment_panel(feature_panel, sentiment_daily, REPO_ROOT / "config", scorer="finbert")

    after = holdout_log.read_text() if holdout_log.exists() else ""
    assert before == after, "Holdout access log was modified by D7 join"


# ---------------------------------------------------------------------------
# No leakage
# ---------------------------------------------------------------------------


def test_sentiment_feature_module_no_target_or_returns():
    import inspect

    from spy_v2.features import sentiment as sm

    src = inspect.getsource(sm)
    for forbidden in ("shift(-", "spy_return", "pct_change"):
        assert forbidden not in src, f"sentiment.py must not reference '{forbidden}'"


def test_sentiment_feature_module_no_negative_shift():
    import inspect

    from spy_v2.features import sentiment as sm

    src = inspect.getsource(sm)
    assert "shift(-" not in src
