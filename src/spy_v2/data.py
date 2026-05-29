"""Clean panel construction — aligns all raw sources to NYSE trading days.

Produces a single daily panel for the non-holdout window. The final holdout
panel is gated behind @look_once and must never be accessed before Phase F.

Column order (fixed):
    spy_open, spy_high, spy_low, spy_close, spy_volume (int64),
    vix_close, uso_close,
    tlt_open, tlt_high, tlt_low, tlt_close, tlt_volume (int64),
    move_close, dgs10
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

_COLUMN_ORDER = [
    "spy_open",
    "spy_high",
    "spy_low",
    "spy_close",
    "spy_volume",
    "vix_close",
    "uso_close",
    "tlt_open",
    "tlt_high",
    "tlt_low",
    "tlt_close",
    "tlt_volume",
    "move_close",
    "dgs10",
]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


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
) -> tuple[pd.DataFrame, int]:
    """Reindex source_df to nyse_days; forward-fill at most 1 consecutive gap.

    Returns (aligned_df, rows_with_nan_before_fill).
    Raises ValueError if any gap remains after forward-fill (≥2 consecutive missing).
    """
    aligned = source_df.reindex(nyse_days)
    rows_null = int(aligned.isnull().any(axis=1).sum())

    aligned = aligned.ffill(limit=1)

    still_null = aligned.isnull().any(axis=1)
    if still_null.any():
        first_bad = aligned.index[still_null][0]
        raise ValueError(
            f"'{logical_name}' has unfillable gaps (>1 consecutive day missing). "
            f"First gap at {first_bad.date()}. "
            "Check the raw snapshot or consider a Tier-3 substitute."
        )
    return aligned, rows_null


def _nyse_trading_days(window_start: date, last_day: date) -> pd.DatetimeIndex:
    import pandas_market_calendars as mcal  # noqa: PLC0415

    cal = mcal.get_calendar("NYSE")
    schedule = cal.schedule(
        start_date=window_start.isoformat(),
        end_date=last_day.isoformat(),
    )
    return pd.DatetimeIndex([pd.Timestamp(ts.date()) for ts in schedule.index])


def _log_audit(event: str, payload: dict) -> None:
    from spy_v2 import logging as log_mod  # noqa: PLC0415

    log_mod._append_audit(log_mod._current_run_id, event, payload)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_clean_panel(cfg: DataConfig) -> pd.DataFrame:
    """Build the aligned daily panel for the non-holdout window.

    Index: tz-naive DatetimeIndex of NYSE trading days in [window_start, holdout_start).
    Columns: fixed order per module docstring. Volumes are int64.
    No NaN values; SPY missing rows raise; non-SPY gaps ≤1 day are forward-filled.
    """
    last_non_holdout = cfg.holdout_start - timedelta(days=1)
    nyse_days = _nyse_trading_days(cfg.window_start, last_non_holdout)

    missing_stats: dict[str, int] = {}

    # --- SPY ---
    spy_raw = _normalize_index(load_raw("spy"))
    missing_spy = nyse_days.difference(spy_raw.index)
    if len(missing_spy):
        raise ValueError(
            f"SPY is missing {len(missing_spy)} NYSE trading day(s): " f"{[str(d.date()) for d in missing_spy[:5]]}"
        )
    spy = spy_raw.reindex(nyse_days)
    missing_stats["spy"] = 0

    # --- VIX ---
    vix_raw = _normalize_index(load_raw("vix"))
    vix, n = _align_source(vix_raw[["Close"]], nyse_days, "vix")
    missing_stats["vix"] = n

    # --- USO ---
    uso_raw = _normalize_index(load_raw("uso"))
    uso, n = _align_source(uso_raw[["Close"]], nyse_days, "uso")
    missing_stats["uso"] = n

    # --- TLT ---
    tlt_raw = _normalize_index(load_raw("tlt"))
    tlt, n = _align_source(tlt_raw, nyse_days, "tlt")
    missing_stats["tlt"] = n

    # --- MOVE ---
    move_raw = _normalize_index(load_raw("move"))
    move, n = _align_source(move_raw[["Close"]], nyse_days, "move")
    missing_stats["move"] = n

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
            "uso_close": uso["Close"].astype("float64"),
            "tlt_open": tlt["Open"].astype("float64"),
            "tlt_high": tlt["High"].astype("float64"),
            "tlt_low": tlt["Low"].astype("float64"),
            "tlt_close": tlt["Close"].astype("float64"),
            "tlt_volume": tlt["Volume"].astype("int64"),
            "move_close": move["Close"].astype("float64"),
            "dgs10": dgs10["value"].astype("float64"),
        },
        index=nyse_days,
    )

    panel.index.name = "date"
    assert list(panel.columns) == _COLUMN_ORDER
    _log_audit("clean_panel_built", {"rows": len(panel), "missing_pre_fill": missing_stats})
    return panel


def write_clean_panel(df: pd.DataFrame, output_dir: Path, config_hash: str) -> Path:
    """Write clean panel to parquet + sidecar JSON.

    Parquet is deterministic: bit-identical output for same df + config_hash.
    File: panel_<config_hash>.parquet
    Sidecar: panel_<config_hash>.json
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = output_dir / f"panel_{config_hash}.parquet"

    # Write index as "date" column for metadata-free determinism
    df_out = df.copy()
    df_out.index.name = "date"
    df_reset = df_out.reset_index()

    schema_fields = [pa.field("date", pa.date32())]
    for col in _COLUMN_ORDER:
        if col in ("spy_volume", "tlt_volume"):
            schema_fields.append(pa.field(col, pa.int64()))
        else:
            schema_fields.append(pa.field(col, pa.float64()))
    schema = pa.schema(schema_fields)

    arrays = [pa.array(df_reset["date"].dt.date.tolist(), type=pa.date32())]
    for col in _COLUMN_ORDER:
        if col in ("spy_volume", "tlt_volume"):
            arrays.append(pa.array(df_reset[col].tolist(), type=pa.int64()))
        else:
            arrays.append(pa.array(df_reset[col].tolist(), type=pa.float64()))

    table = pa.table(dict(zip(["date"] + _COLUMN_ORDER, arrays)), schema=schema)
    table = table.replace_schema_metadata({})
    pq.write_table(table, parquet_path, compression="none", write_statistics=False)

    # Collect per-column missing-pre-fill stats (0 for clean panel — gaps already filled)
    sidecar = {
        "config_hash": config_hash,
        "row_count": len(df),
        "first_date": df.index[0].date().isoformat() if len(df) else None,
        "last_date": df.index[-1].date().isoformat() if len(df) else None,
        "missing_pre_fill": {col: int(df[col].isnull().sum()) for col in _COLUMN_ORDER},
    }
    (output_dir / f"panel_{config_hash}.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    return parquet_path


def load_clean_panel(output_dir: Path, config_hash: str) -> pd.DataFrame:
    """Load the clean panel written by write_clean_panel."""
    output_dir = Path(output_dir)
    parquet_path = output_dir / f"panel_{config_hash}.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(f"Clean panel not found: {parquet_path}")

    table = pq.read_table(parquet_path)
    df = table.to_pandas()
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
    df.index.name = "date"

    for col in ("spy_volume", "tlt_volume"):
        df[col] = df[col].astype("int64")

    return df[_COLUMN_ORDER]


@look_once("final_holdout_panel")
def load_final_holdout_panel(cfg: DataConfig) -> pd.DataFrame:
    """Load the clean panel for the final holdout window.

    Wrapped with @look_once — may only be called ONCE per project (Phase F).
    Calling this before Phase F is a methodology violation.
    """
    spy_raw = _normalize_index(load_raw("spy"))

    # Cap last_day to the last available SPY snapshot date so that a raw
    # snapshot fetched before window_end doesn't cause a hard failure.
    last_available = spy_raw.index.max().date()
    last_day = min(cfg.window_end, last_available)
    if last_day < cfg.window_end:
        import logging as _log  # noqa: PLC0415

        _log.getLogger(__name__).warning(
            "SPY snapshot ends at %s (window_end=%s); trimming holdout to available data",
            last_day,
            cfg.window_end,
        )

    nyse_days = _nyse_trading_days(cfg.holdout_start, last_day)

    missing_stats: dict[str, int] = {}

    missing_spy = nyse_days.difference(spy_raw.index)
    if len(missing_spy):
        raise ValueError(
            f"SPY is missing {len(missing_spy)} holdout trading day(s): " f"{[str(d.date()) for d in missing_spy[:5]]}"
        )
    spy = spy_raw.reindex(nyse_days)
    missing_stats["spy"] = 0

    vix_raw = _normalize_index(load_raw("vix"))
    vix, n = _align_source(vix_raw[["Close"]], nyse_days, "vix")
    missing_stats["vix"] = n

    uso_raw = _normalize_index(load_raw("uso"))
    uso, n = _align_source(uso_raw[["Close"]], nyse_days, "uso")
    missing_stats["uso"] = n

    tlt_raw = _normalize_index(load_raw("tlt"))
    tlt, n = _align_source(tlt_raw, nyse_days, "tlt")
    missing_stats["tlt"] = n

    move_raw = _normalize_index(load_raw("move"))
    move, n = _align_source(move_raw[["Close"]], nyse_days, "move")
    missing_stats["move"] = n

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
            "uso_close": uso["Close"].astype("float64"),
            "tlt_open": tlt["Open"].astype("float64"),
            "tlt_high": tlt["High"].astype("float64"),
            "tlt_low": tlt["Low"].astype("float64"),
            "tlt_close": tlt["Close"].astype("float64"),
            "tlt_volume": tlt["Volume"].astype("int64"),
            "move_close": move["Close"].astype("float64"),
            "dgs10": dgs10["value"].astype("float64"),
        },
        index=nyse_days,
    )
    return panel[_COLUMN_ORDER]
