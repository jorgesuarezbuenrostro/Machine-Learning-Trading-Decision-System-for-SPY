"""D3: Article cleaning and NYSE close-time alignment.

Assigns eligible_signal_date to each article:
  - If published_at_ET < NYSE_close(date) → eligible_signal_date = date
  - If published_at_ET >= NYSE_close(date) → eligible_signal_date = next NYSE trading day

NYSE close time is obtained from pandas_market_calendars; never hardcoded.

Lag-1 convention: an article with eligible_signal_date = T can first contribute
to the feature row for T+1 (lag-1 requirement from Phase C contracts).
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Any

import pandas as pd
import pandas_market_calendars as mcal  # type: ignore[import-untyped]

logger = logging.getLogger(__name__)

_NYSE = mcal.get_calendar("NYSE")
_NY_TZ = "America/New_York"


# ---------------------------------------------------------------------------
# NYSE calendar helpers
# ---------------------------------------------------------------------------


def _get_schedule(start: date, end: date) -> pd.DataFrame:
    """Return NYSE schedule DataFrame for [start, end]."""
    return _NYSE.schedule(
        start_date=start.strftime("%Y-%m-%d"),
        end_date=end.strftime("%Y-%m-%d"),
    )


def _close_for_date(schedule: pd.DataFrame, d: date) -> pd.Timestamp | None:
    """Return the NYSE close timestamp (tz-aware) for a specific date, or None."""
    key = pd.Timestamp(d)
    if key in schedule.index:
        return schedule.at[key, "market_close"]
    return None


def _next_trading_day(schedule: pd.DataFrame, after: date) -> date | None:
    """Return the first NYSE trading day strictly after `after`."""
    after_ts = pd.Timestamp(after)
    later = schedule[schedule.index > after_ts]
    if later.empty:
        return None
    return later.index[0].date()


# ---------------------------------------------------------------------------
# Core assignment
# ---------------------------------------------------------------------------


def assign_eligible_signal_dates(raw: pd.DataFrame) -> pd.DataFrame:
    """Add published_at_utc (tz-aware) and eligible_signal_date to raw article DataFrame.

    Input must have a `seendate` column in GDELT format: YYYYMMDDTHHMMSSZ.
    """
    df = raw.copy()

    # Parse seendate → UTC datetime
    df["published_at_utc"] = pd.to_datetime(
        df["seendate"], format="%Y%m%dT%H%M%SZ", utc=True, errors="coerce"
    )

    # Convert to ET
    df["published_at_et"] = df["published_at_utc"].dt.tz_convert(_NY_TZ)

    # Build NYSE schedule covering the full article date range
    valid_mask = df["published_at_et"].notna()
    if not valid_mask.any():
        df["eligible_signal_date"] = pd.NaT
        return df

    et_series = df.loc[valid_mask, "published_at_et"]
    sched_start = et_series.dt.date.min()
    # Add a buffer of 10 calendar days to ensure next-trading-day lookup works
    import datetime  # noqa: PLC0415

    sched_end = et_series.dt.date.max() + datetime.timedelta(days=14)
    schedule = _get_schedule(sched_start, sched_end)

    esd: list[Any] = [None] * len(df)

    for idx, row in df[valid_mask].iterrows():
        pub_et: pd.Timestamp = row["published_at_et"]
        pub_date: date = pub_et.date()

        market_close = _close_for_date(schedule, pub_date)

        if market_close is None:
            # Published on a non-trading day → next trading day
            nxt = _next_trading_day(schedule, pub_date)
            esd[df.index.get_loc(idx)] = nxt
        elif pub_et < market_close:
            esd[df.index.get_loc(idx)] = pub_date
        else:
            nxt = _next_trading_day(schedule, pub_date)
            esd[df.index.get_loc(idx)] = nxt

    ts_list = [pd.Timestamp(d) if d is not None else pd.NaT for d in esd]
    df["eligible_signal_date"] = pd.array(
        [t.date() if not pd.isna(t) else None for t in ts_list],
        dtype=object,
    )

    return df


# ---------------------------------------------------------------------------
# Deduplication and cleaning
# ---------------------------------------------------------------------------


def _non_empty_text_rate(df: pd.DataFrame) -> float:
    if df.empty:
        return 1.0
    return (df["title"].str.strip() != "").mean()


def clean_articles(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean raw GDELT article records.

    Steps:
      1. Filter to English-language articles (FinBERT requires English text).
      2. Parse timestamps and assign eligible_signal_date.
      3. Remove exact URL+hash duplicates.
      4. Log non-empty text rate (>=95% pass, 90-95% warn, <90% fail).

    Returns the cleaned DataFrame with eligible_signal_date column.
    """
    df = raw.copy()

    # Keep only English articles — non-English text produces garbage FinBERT scores
    if "language" in df.columns and not df.empty:
        before_lang = len(df)
        df = df[df["language"].str.lower().str.strip() == "english"].copy()
        dropped = before_lang - len(df)
        if dropped:
            logger.info("Dropped %d non-English articles (kept %d English)", dropped, len(df))
        else:
            logger.info("Language filter: all %d articles are English", len(df))

    df = assign_eligible_signal_dates(df)

    # Remove exact duplicates on (article_hash, url)
    before = len(df)
    df = df.drop_duplicates(subset=["article_hash", "url"])
    removed = before - len(df)
    if removed:
        logger.info("Removed %d exact duplicates (url+hash)", removed)

    # Log non-empty text rate
    rate = _non_empty_text_rate(df)
    if rate >= 0.95:
        logger.info("Non-empty text rate: %.1f%% — PASS", rate * 100)
    elif rate >= 0.90:
        logger.warning("Non-empty text rate: %.1f%% — WARN (90-95%%)", rate * 100)
    else:
        logger.error("Non-empty text rate: %.1f%% — FAIL (<90%%)", rate * 100)

    return df
