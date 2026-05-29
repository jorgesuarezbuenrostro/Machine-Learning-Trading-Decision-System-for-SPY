"""V3 clean panel construction — QQQ, CL=F (oil), ^MOVE via yfinance.

V3 column order (fixed):
    spy_open, spy_high, spy_low, spy_close, spy_volume (int64),
    vix_close, qqq_close,
    tlt_open, tlt_high, tlt_low, tlt_close, tlt_volume (int64),
    move_close, oil_close, dgs10
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from spy_v2.ingest import load_raw
from spy_v2.integrity import look_once

if TYPE_CHECKING:
    from spy_v2.config import DataConfig

_V3_COLUMN_ORDER = [
    "spy_open",
    "spy_high",
    "spy_low",
    "spy_close",
    "spy_volume",
    "vix_close",
    "qqq_close",
    "tlt_open",
    "tlt_high",
    "tlt_low",
    "tlt_close",
    "tlt_volume",
    "move_close",
    "oil_close",
    "dgs10",
]


def _normalize_index(df: pd.DataFrame) -> pd.DataFrame:
    """Return df with a tz-naive DatetimeIndex normalized to midnight."""
    df = df.copy()
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    return df


def _align_source(
    source_df: pd.DataFrame,
    nyse_days: pd.DatetimeIndex,
    logical_name: str,
    max_fill: int = 1,
) -> tuple[pd.DataFrame, int]:
    """Reindex source_df to nyse_days; forward-fill at most max_fill consecutive gaps.

    Returns (aligned_df, rows_with_nan_before_fill).
    Raises ValueError if any gap remains after forward-fill (>max_fill consecutive missing).
    max_fill defaults to 1; pass max_fill=5 for MOVE which has bond-market-holiday gaps.
    """
    aligned = source_df.reindex(nyse_days)
    rows_null = int(aligned.isnull().any(axis=1).sum())

    aligned = aligned.ffill(limit=max_fill)

    still_null = aligned.isnull().any(axis=1)
    if still_null.any():
        first_bad = aligned.index[still_null][0]
        raise ValueError(
            f"'{logical_name}' has unfillable gaps (>{max_fill} consecutive day(s) missing). "
            f"First gap at {first_bad.date()}."
        )
    return aligned, rows_null


def _nyse_trading_days(start: date, end: date) -> pd.DatetimeIndex:
    import pandas_market_calendars as mcal  # noqa: PLC0415

    cal = mcal.get_calendar("NYSE")
    schedule = cal.schedule(
        start_date=start.isoformat(),
        end_date=end.isoformat(),
    )
    return pd.DatetimeIndex([pd.Timestamp(ts.date()) for ts in schedule.index])


def _log_audit(event: str, payload: dict) -> None:
    from spy_v2 import logging as log_mod  # noqa: PLC0415

    log_mod._append_audit(log_mod._current_run_id, event, payload)


def build_clean_panel_v3(cfg: DataConfig) -> pd.DataFrame:
    """Build the V3 aligned daily panel for the non-holdout window.

    Index: tz-naive DatetimeIndex of NYSE trading days in [window_start, holdout_start).
    Columns: fixed order per module docstring. Volumes are int64.
    No NaN values; SPY missing rows raise; non-SPY gaps <=1 day are forward-filled.
    """
    last_non_holdout = cfg.holdout_start - timedelta(days=1)
    nyse_days = _nyse_trading_days(cfg.window_start, last_non_holdout)
    missing_stats: dict[str, int] = {}

    # --- SPY ---
    spy_raw = _normalize_index(load_raw("spy"))
    missing_spy = nyse_days.difference(spy_raw.index)
    if len(missing_spy):
        raise ValueError(f"SPY missing {len(missing_spy)} NYSE trading day(s).")
    spy = spy_raw.reindex(nyse_days)
    missing_stats["spy"] = 0

    # --- VIX ---
    vix_raw = _normalize_index(load_raw("vix"))
    vix, n = _align_source(vix_raw[["Close"]], nyse_days, "vix")
    missing_stats["vix"] = n

    # --- QQQ ---
    qqq_raw = _normalize_index(load_raw("qqq"))
    qqq, n = _align_source(qqq_raw[["Close"]], nyse_days, "qqq")
    missing_stats["qqq"] = n

    # --- TLT ---
    tlt_raw = _normalize_index(load_raw("tlt"))
    tlt, n = _align_source(tlt_raw, nyse_days, "tlt")
    missing_stats["tlt"] = n

    # --- MOVE ---
    # MOVE index (ICE BofA) skips bond-market-only holidays; forward-fill up to 5 days.
    move_raw = _normalize_index(load_raw("move"))
    move, n = _align_source(move_raw[["Close"]], nyse_days, "move", max_fill=5)
    missing_stats["move"] = n

    # --- OIL (CL=F) ---
    oil_raw = _normalize_index(load_raw("oil"))
    oil, n = _align_source(oil_raw[["Close"]], nyse_days, "oil")
    missing_stats["oil"] = n

    # --- DGS10 (FRED may have gaps on bank holidays — forward-fill 1 day) ---
    dgs10_raw = _normalize_index(load_raw("dgs10"))
    dgs10, n = _align_source(dgs10_raw[["value"]], nyse_days, "dgs10")
    missing_stats["dgs10"] = n

    # Assemble panel
    panel = pd.DataFrame(
        {
            "spy_open": spy["Open"].astype("float64"),
            "spy_high": spy["High"].astype("float64"),
            "spy_low": spy["Low"].astype("float64"),
            "spy_close": spy["Close"].astype("float64"),
            "spy_volume": spy["Volume"].astype("int64"),
            "vix_close": vix["Close"].astype("float64"),
            "qqq_close": qqq["Close"].astype("float64"),
            "tlt_open": tlt["Open"].astype("float64"),
            "tlt_high": tlt["High"].astype("float64"),
            "tlt_low": tlt["Low"].astype("float64"),
            "tlt_close": tlt["Close"].astype("float64"),
            "tlt_volume": tlt["Volume"].astype("int64"),
            "move_close": move["Close"].astype("float64"),
            "oil_close": oil["Close"].astype("float64"),
            "dgs10": dgs10["value"].astype("float64"),
        },
        index=nyse_days,
    )

    panel.index.name = "date"
    assert list(panel.columns) == _V3_COLUMN_ORDER
    _log_audit("clean_panel_v3_built", {"rows": len(panel), "missing_pre_fill": missing_stats})
    return panel


def write_clean_panel_v3(df: pd.DataFrame, output_dir: Path, config_hash: str) -> Path:
    """Write V3 clean panel to parquet + sidecar JSON.

    Parquet is deterministic: bit-identical output for same df + config_hash.
    File: panel_<config_hash>.parquet
    Sidecar: panel_<config_hash>.json
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = output_dir / f"panel_{config_hash}.parquet"

    df_out = df.copy()
    df_out.index.name = "date"
    df_reset = df_out.reset_index()

    int_cols = {"spy_volume", "tlt_volume"}
    schema_fields = [pa.field("date", pa.date32())]
    for col in _V3_COLUMN_ORDER:
        schema_fields.append(pa.field(col, pa.int64() if col in int_cols else pa.float64()))
    schema = pa.schema(schema_fields)

    arrays = [pa.array(df_reset["date"].dt.date.tolist(), type=pa.date32())]
    for col in _V3_COLUMN_ORDER:
        arrays.append(
            pa.array(
                df_reset[col].tolist(),
                type=pa.int64() if col in int_cols else pa.float64(),
            )
        )

    table = pa.table(dict(zip(["date"] + _V3_COLUMN_ORDER, arrays)), schema=schema)
    table = table.replace_schema_metadata({})
    pq.write_table(table, parquet_path, compression="none", write_statistics=False)

    sidecar = {
        "config_hash": config_hash,
        "row_count": len(df),
        "first_date": df.index[0].date().isoformat() if len(df) else None,
        "last_date": df.index[-1].date().isoformat() if len(df) else None,
        "missing_pre_fill": {col: int(df[col].isnull().sum()) for col in _V3_COLUMN_ORDER},
    }
    (output_dir / f"panel_{config_hash}.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    return parquet_path


def load_clean_panel_v3(output_dir: Path, config_hash: str) -> pd.DataFrame:
    """Load the V3 clean panel written by write_clean_panel_v3."""
    output_dir = Path(output_dir)
    parquet_path = output_dir / f"panel_{config_hash}.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(f"V3 clean panel not found: {parquet_path}")

    table = pq.read_table(parquet_path)
    df = table.to_pandas()
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
    df.index.name = "date"

    for col in ("spy_volume", "tlt_volume"):
        df[col] = df[col].astype("int64")

    return df[_V3_COLUMN_ORDER]


@look_once("final_holdout_v3")
def load_final_holdout_panel_v3(cfg: DataConfig) -> pd.DataFrame:
    """Load the V3 final holdout panel.

    Wrapped with @look_once — may only be called ONCE (Phase F3).
    Calling this before Phase F is a methodology violation.
    """
    spy_raw = _normalize_index(load_raw("spy"))
    last_available = spy_raw.index.max().date()
    last_day = min(cfg.window_end, last_available)
    nyse_days = _nyse_trading_days(cfg.holdout_start, last_day)
    missing_stats: dict[str, int] = {}

    missing_spy = nyse_days.difference(spy_raw.index)
    if len(missing_spy):
        raise ValueError(f"SPY missing {len(missing_spy)} holdout trading day(s).")
    spy = spy_raw.reindex(nyse_days)
    missing_stats["spy"] = 0

    vix_raw = _normalize_index(load_raw("vix"))
    vix, n = _align_source(vix_raw[["Close"]], nyse_days, "vix")
    missing_stats["vix"] = n

    qqq_raw = _normalize_index(load_raw("qqq"))
    qqq, n = _align_source(qqq_raw[["Close"]], nyse_days, "qqq")
    missing_stats["qqq"] = n

    tlt_raw = _normalize_index(load_raw("tlt"))
    tlt, n = _align_source(tlt_raw, nyse_days, "tlt")
    missing_stats["tlt"] = n

    move_raw = _normalize_index(load_raw("move"))
    move, n = _align_source(move_raw[["Close"]], nyse_days, "move", max_fill=5)
    missing_stats["move"] = n

    oil_raw = _normalize_index(load_raw("oil"))
    oil, n = _align_source(oil_raw[["Close"]], nyse_days, "oil")
    missing_stats["oil"] = n

    dgs10_raw = _normalize_index(load_raw("dgs10"))
    dgs10, n = _align_source(dgs10_raw[["value"]], nyse_days, "dgs10")
    missing_stats["dgs10"] = n

    panel = pd.DataFrame(
        {
            "spy_open": spy["Open"].astype("float64"),
            "spy_high": spy["High"].astype("float64"),
            "spy_low": spy["Low"].astype("float64"),
            "spy_close": spy["Close"].astype("float64"),
            "spy_volume": spy["Volume"].astype("int64"),
            "vix_close": vix["Close"].astype("float64"),
            "qqq_close": qqq["Close"].astype("float64"),
            "tlt_open": tlt["Open"].astype("float64"),
            "tlt_high": tlt["High"].astype("float64"),
            "tlt_low": tlt["Low"].astype("float64"),
            "tlt_close": tlt["Close"].astype("float64"),
            "tlt_volume": tlt["Volume"].astype("int64"),
            "move_close": move["Close"].astype("float64"),
            "oil_close": oil["Close"].astype("float64"),
            "dgs10": dgs10["value"].astype("float64"),
        },
        index=nyse_days,
    )
    panel.index.name = "date"
    _log_audit("v3_holdout_panel_loaded", {"rows": len(panel), "missing_pre_fill": missing_stats})
    return panel
