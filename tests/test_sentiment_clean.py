"""Tests for D3: article cleaning and NYSE close alignment."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.sentiment.clean import (  # noqa: E402
    assign_eligible_signal_dates,
    clean_articles,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_RAW_COLS = [
    "article_hash",
    "url",
    "title",
    "seendate",
    "domain",
    "language",
    "sourcecountry",
    "retrieval_timestamp",
]


def _make_raw(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for col in _RAW_COLS:
        if col not in df.columns:
            # Default language to English so fixtures pass the language filter in clean_articles
            df[col] = "English" if col == "language" else ""
    return df[_RAW_COLS]


# ---------------------------------------------------------------------------
# assign_eligible_signal_dates
# ---------------------------------------------------------------------------


def test_before_close_article_gets_same_day():
    """Article published Mon 14:30 ET → eligible_signal_date = that Monday."""
    raw = _make_raw(
        [
            {
                "article_hash": "aa",
                "seendate": "20210301T193000Z",  # 14:30 ET = 19:30 UTC (Mon 2021-03-01)
                "url": "http://a.com/1",
                "title": "Market update",
            }
        ]
    )
    result = assign_eligible_signal_dates(raw)
    assert "eligible_signal_date" in result.columns
    assert str(result.iloc[0]["eligible_signal_date"]) == "2021-03-01"


def test_after_close_article_gets_next_trading_day():
    """Article published Mon 16:15 ET → eligible_signal_date = next NYSE trading day (Tue)."""
    raw = _make_raw(
        [
            {
                "article_hash": "bb",
                "seendate": "20210301T212000Z",  # 16:20 ET = 21:20 UTC (Mon 2021-03-01)
                "url": "http://a.com/2",
                "title": "After close news",
            }
        ]
    )
    result = assign_eligible_signal_dates(raw)
    assert str(result.iloc[0]["eligible_signal_date"]) == "2021-03-02"


def test_article_on_friday_after_close_gets_next_monday():
    """Friday after-close → next trading day is Monday (skip weekend)."""
    raw = _make_raw(
        [
            {
                "article_hash": "cc",
                "seendate": "20210305T215900Z",  # ~16:59 ET Fri 2021-03-05
                "url": "http://a.com/3",
                "title": "Late Friday",
            }
        ]
    )
    result = assign_eligible_signal_dates(raw)
    esd = str(result.iloc[0]["eligible_signal_date"])
    # Next NYSE trading day after Friday 2021-03-05 is Monday 2021-03-08
    assert esd == "2021-03-08"


def test_published_at_utc_is_timezone_aware():
    """published_at_utc column must be timezone-aware."""
    raw = _make_raw(
        [{"article_hash": "dd", "seendate": "20210301T193000Z", "url": "http://a.com/4"}]
    )
    result = assign_eligible_signal_dates(raw)
    assert result["published_at_utc"].dt.tz is not None


def test_utc_to_et_conversion_used():
    """UTC→ET conversion changes which side of market close an article lands on.

    20:00 UTC on 2021-03-02 = 15:00 ET on 2021-03-02 (before the ~16:00 ET close).
    A naive UTC-date interpretation might treat 20:00 UTC as after-hours and push
    the signal date to 2021-03-03. But the correct ET conversion gives 15:00 ET,
    which is before close, so eligible_signal_date = 2021-03-02.
    """
    raw = _make_raw(
        [{"article_hash": "ee", "seendate": "20210302T200000Z", "url": "http://a.com/5"}]
    )
    result = assign_eligible_signal_dates(raw)
    # 15:00 ET on 2021-03-02 is before close → eligible_signal_date = 2021-03-02
    assert str(result.iloc[0]["eligible_signal_date"]) == "2021-03-02"


# ---------------------------------------------------------------------------
# clean_articles
# ---------------------------------------------------------------------------


def test_exact_url_duplicates_removed():
    """Exact URL+hash duplicates must be removed from processed table."""
    raw = _make_raw(
        [
            {"article_hash": "ff", "url": "http://a.com/dup", "seendate": "20210301T193000Z"},
            {"article_hash": "ff", "url": "http://a.com/dup", "seendate": "20210301T193000Z"},
        ]
    )
    result = clean_articles(raw)
    assert len(result) == 1


def test_different_urls_both_kept():
    raw = _make_raw(
        [
            {"article_hash": "g1", "url": "http://a.com/1", "seendate": "20210301T193000Z"},
            {"article_hash": "g2", "url": "http://a.com/2", "seendate": "20210301T193000Z"},
        ]
    )
    result = clean_articles(raw)
    assert len(result) == 2


def test_cleaning_loads_no_target_or_returns():
    """clean_articles must not read any target or returns data."""
    import inspect

    from spy_v2.sentiment import clean as clean_mod

    src = inspect.getsource(clean_mod)
    for forbidden in ("target", "spy_return", "pct_change", "shift(-"):
        assert forbidden not in src, f"clean.py must not reference '{forbidden}'"


def test_empty_text_not_injected():
    """Non-empty text rate is reported; empty rows have empty title but are not dropped by clean."""
    raw = _make_raw(
        [
            {
                "article_hash": "h1",
                "url": "http://a.com/1",
                "seendate": "20210301T193000Z",
                "title": "",
            },
            {
                "article_hash": "h2",
                "url": "http://a.com/2",
                "seendate": "20210301T193000Z",
                "title": "News",
            },
        ]
    )
    result = clean_articles(raw)
    assert len(result) == 2
    nonempty_rate = (result["title"].str.strip() != "").mean()
    assert 0.0 <= nonempty_rate <= 1.0


def test_eligible_signal_date_is_date_type():
    raw = _make_raw(
        [{"article_hash": "i1", "url": "http://a.com/x", "seendate": "20210301T193000Z"}]
    )
    result = clean_articles(raw)
    assert hasattr(result["eligible_signal_date"].iloc[0], "year")


def test_no_hardcoded_1600_in_clean():
    """NYSE close time must come from pandas_market_calendars, not hardcoded '16:00'."""
    import inspect

    from spy_v2.sentiment import clean as clean_mod

    src = inspect.getsource(clean_mod)
    assert "16:00" not in src, "close time must not be hardcoded — use pandas_market_calendars"
    assert "1600" not in src, "close time must not be hardcoded as 1600"
