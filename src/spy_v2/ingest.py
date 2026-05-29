"""Raw data ingestion — snapshot-once with sha256 manifests.

This is the ONLY module that may import yfinance or fredapi. Enforced by
the verifier static check (verify_phase.py --task A6).

Design (D2): snapshot-once. Each fetch writes <fetch_date>.parquet under
data/raw/yfinance/<symbol>/ and updates manifest.json. Downstream code
reads only via load_raw(). force_refresh triggers a re-fetch and logs
yfinance_retroactive_change if any historical values differ.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from spy_v2.config import DataConfig

_RAW_DIR: Path = Path("data/raw")


# ---------------------------------------------------------------------------
# Public fetch helpers (called only from snapshot_raw)
# ---------------------------------------------------------------------------


def fetch_yfinance(
    symbol: str,
    start: date,
    end: date,
    *,
    auto_adjust: bool = True,
) -> pd.DataFrame:
    """Fetch OHLCV from yfinance. auto_adjust=True per D3 (total return series).

    Only called by snapshot_raw. Retries 3× with 2/4/8 s backoff on empty
    results; raises RuntimeError after the fourth failed attempt.
    """
    import yfinance as yf  # noqa: PLC0415

    for attempt in range(4):
        df = yf.download(
            symbol,
            start=start.isoformat(),
            end=end.isoformat(),
            auto_adjust=auto_adjust,
            progress=False,
            multi_level_index=False,
        )
        if not df.empty:
            return df
        if attempt < 3:
            time.sleep(2 ** (attempt + 1))  # 2, 4, 8 seconds

    raise RuntimeError(
        f"yfinance returned empty DataFrame for {symbol!r} after 4 attempts "
        f"(window {start} – {end})"
    )


def fetch_fred(series_id: str, start: date, end: date) -> pd.DataFrame:
    """Fetch a FRED series. Reads FRED_API_KEY from environment.

    Raises EnvironmentError if the key is missing — see .env.example.
    Returns a single-column DataFrame with column 'value' and DatetimeIndex.
    """
    api_key = os.environ.get("FRED_API_KEY")
    if not api_key:
        raise OSError(
            "FRED_API_KEY environment variable not set. "
            "Copy .env.example to .env and populate your FRED API key."
        )

    from fredapi import Fred  # noqa: PLC0415

    fred = Fred(api_key=api_key)
    series = fred.get_series(series_id, observation_start=start, observation_end=end)
    return series.rename("value").to_frame()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _coverage_ok(manifest: dict, window_start: date, window_end: date) -> bool:
    """True iff the manifest's current snapshot covers [window_start, window_end]."""
    current = manifest.get("current")
    if not current:
        return False
    snap = next((s for s in manifest.get("snapshots", []) if s["path"] == current), None)
    if not snap or not snap.get("first_date") or not snap.get("last_date"):
        return False
    first = date.fromisoformat(snap["first_date"])
    last = date.fromisoformat(snap["last_date"])
    return first <= window_start and last >= window_end


def _log_audit(event: str, payload: dict) -> None:
    from spy_v2 import logging as log_mod  # noqa: PLC0415

    log_mod._append_audit(log_mod._current_run_id, event, payload)


def _detect_retroactive_changes(
    logical_name: str, symbol: str, old_df: pd.DataFrame, new_df: pd.DataFrame
) -> None:
    """Compare old snapshot DataFrame with new fetch; log yfinance_retroactive_change on diff."""
    try:
        old_df = old_df.copy()
        old_df.index = pd.to_datetime(old_df.index)
        new_indexed = new_df.copy()
        new_indexed.index = pd.to_datetime(new_indexed.index)

        common_idx = old_df.index.intersection(new_indexed.index)
        if common_idx.empty:
            return

        old_c = old_df.loc[common_idx]
        new_c = new_indexed.loc[common_idx]

        num_cols = old_c.select_dtypes("number").columns.intersection(
            new_c.select_dtypes("number").columns
        )
        if num_cols.empty:
            return

        diff = (old_c[num_cols] - new_c[num_cols]).abs() > 1e-6
        changed = diff.any(axis=1)

        if changed.any():
            _log_audit(
                "yfinance_retroactive_change",
                {
                    "logical_name": logical_name,
                    "symbol": symbol,
                    "changed_rows": int(changed.sum()),
                    "sample_dates": [str(d) for d in changed[changed].index[:5].tolist()],
                },
            )
    except Exception:  # noqa: BLE001
        pass  # retroactive-change detection is best-effort; never block ingestion


def _snap_metadata(df: pd.DataFrame, parquet_name: str, parquet_path: Path) -> dict:
    """Build the snapshot record written into manifest['snapshots']."""
    sha = _sha256_file(parquet_path)
    first = df.index[0].date().isoformat() if len(df) else None
    last = df.index[-1].date().isoformat() if len(df) else None
    return {
        "fetch_date": datetime.now().date().isoformat(),
        "path": parquet_name,
        "sha256": sha,
        "rows": len(df),
        "first_date": first,
        "last_date": last,
    }


# ---------------------------------------------------------------------------
# Core public API
# ---------------------------------------------------------------------------


def snapshot_raw(cfg: DataConfig, force_refresh: bool = False) -> dict[str, Path]:
    """Snapshot all raw data sources defined in cfg. Idempotent.

    For each symbol in cfg.symbols:
    - '__manual__': verifies file exists, stores sha256 in manifest.
    - else: checks coverage; skips unless force_refresh; fetches if needed.
    For each series in cfg.fred_series: same manifest pattern.

    On force_refresh with changed historical data, logs yfinance_retroactive_change.

    Returns: {logical_name: parquet_path}
    """
    raw_dir = _RAW_DIR
    result: dict[str, Path] = {}
    registry: dict[str, str] = _read_json(raw_dir / "registry.json")

    # --- yfinance symbols ---
    for logical_name, source in cfg.symbols.items():
        if source == "__manual__":
            manual_path = raw_dir / "manual" / f"{logical_name}.parquet"
            if not manual_path.exists():
                raise FileNotFoundError(
                    f"Manual data file not found: {manual_path}. "
                    "See data/raw/manual/README.md for setup instructions. "
                    f"Affected logical name: '{logical_name}'"
                )
            sha = _sha256_file(manual_path)
            manifest = {
                "source": "manual",
                "logical_name": logical_name,
                "path": manual_path.name,
                "sha256": sha,
            }
            manifest_rel = f"manual/{logical_name}_manifest.json"
            _write_json(raw_dir / manifest_rel, manifest)
            registry[logical_name] = manifest_rel
            result[logical_name] = manual_path

        else:
            symbol = source
            symbol_dir = raw_dir / "yfinance" / symbol
            manifest_path = symbol_dir / "manifest.json"
            manifest = _read_json(manifest_path)

            if not force_refresh and _coverage_ok(manifest, cfg.window_start, cfg.window_end):
                _log_audit("ingest_skip", {"logical_name": logical_name, "symbol": symbol})
                current_path = symbol_dir / manifest["current"]
                manifest_rel = f"yfinance/{symbol}/manifest.json"
                registry[logical_name] = manifest_rel
                result[logical_name] = current_path
                continue

            # Load old snapshot BEFORE overwriting so retroactive comparison is possible
            old_current = manifest.get("current")
            old_df: pd.DataFrame | None = None
            if force_refresh and old_current:
                old_p = symbol_dir / old_current
                if old_p.exists():
                    try:
                        old_df = pd.read_parquet(old_p, engine="pyarrow")
                    except Exception:  # noqa: BLE001
                        pass

            df = fetch_yfinance(symbol, cfg.window_start, cfg.window_end)
            parquet_name = f"{datetime.now().date().isoformat()}.parquet"
            symbol_dir.mkdir(parents=True, exist_ok=True)
            parquet_path = symbol_dir / parquet_name
            df.to_parquet(parquet_path, engine="pyarrow", index=True)

            if force_refresh and old_df is not None:
                _detect_retroactive_changes(logical_name, symbol, old_df, df)

            snap = _snap_metadata(df, parquet_name, parquet_path)
            snapshots = [s for s in manifest.get("snapshots", []) if s["path"] != parquet_name]
            snapshots.append(snap)
            manifest = {
                "source": "yfinance",
                "symbol": symbol,
                "snapshots": snapshots,
                "current": parquet_name,
            }
            manifest_rel = f"yfinance/{symbol}/manifest.json"
            _write_json(manifest_path, manifest)
            registry[logical_name] = manifest_rel
            _log_audit(
                "ingest_snapshot",
                {"logical_name": logical_name, "symbol": symbol, "rows": len(df)},
            )
            result[logical_name] = parquet_path

    # --- FRED series ---
    for series_id in cfg.fred_series:
        series_dir = raw_dir / "fred" / series_id
        manifest_path = series_dir / "manifest.json"
        manifest = _read_json(manifest_path)
        logical = series_id.lower()

        if not force_refresh and _coverage_ok(manifest, cfg.window_start, cfg.window_end):
            _log_audit("ingest_skip", {"series_id": series_id})
            current_path = series_dir / manifest["current"]
            manifest_rel = f"fred/{series_id}/manifest.json"
            registry[logical] = manifest_rel
            result[logical] = current_path
            continue

        df = fetch_fred(series_id, cfg.window_start, cfg.window_end)
        parquet_name = f"{datetime.now().date().isoformat()}.parquet"
        series_dir.mkdir(parents=True, exist_ok=True)
        parquet_path = series_dir / parquet_name
        df.to_parquet(parquet_path, engine="pyarrow", index=True)

        snap = _snap_metadata(df, parquet_name, parquet_path)
        snapshots = [s for s in manifest.get("snapshots", []) if s["path"] != parquet_name]
        snapshots.append(snap)
        manifest = {
            "source": "fred",
            "series_id": series_id,
            "snapshots": snapshots,
            "current": parquet_name,
        }
        manifest_rel = f"fred/{series_id}/manifest.json"
        _write_json(manifest_path, manifest)
        registry[logical] = manifest_rel
        _log_audit("ingest_snapshot", {"series_id": series_id, "rows": len(df)})
        result[logical] = parquet_path

    _write_json(raw_dir / "registry.json", registry)
    return result


def load_raw(logical_name: str) -> pd.DataFrame:
    """Load the current snapshot for a logical data source.

    Verifies the sha256 checksum against the manifest. Raises ValueError on
    mismatch. This is the only function downstream code may call to access
    raw data.

    Raises:
        FileNotFoundError: if the registry does not exist (run snapshot_raw first).
        KeyError: if logical_name is not registered.
        ValueError: if the sha256 checksum does not match.
    """
    raw_dir = _RAW_DIR
    registry_path = raw_dir / "registry.json"
    if not registry_path.exists():
        raise FileNotFoundError(f"Registry not found at {registry_path}. Run snapshot_raw() first.")

    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    key = logical_name.lower()
    if key not in registry:
        raise KeyError(f"Unknown logical name: {key!r}. Available: {sorted(registry)}")

    manifest_path = raw_dir / registry[key]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    source = manifest.get("source")
    if source == "manual":
        parquet_path = manifest_path.parent / manifest["path"]
        expected_sha = manifest.get("sha256")
        if expected_sha:
            actual_sha = _sha256_file(parquet_path)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"Checksum mismatch for '{logical_name}': "
                    f"expected {expected_sha}, got {actual_sha}."
                )
        return pd.read_parquet(parquet_path, engine="pyarrow")

    # yfinance / fred — manifests with snapshots list
    current = manifest.get("current")
    if not current:
        raise FileNotFoundError(f"No current snapshot recorded for '{logical_name}'.")

    parquet_path = manifest_path.parent / current
    snap = next((s for s in reversed(manifest.get("snapshots", [])) if s["path"] == current), None)
    if snap:
        expected_sha = snap["sha256"]
        actual_sha = _sha256_file(parquet_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Checksum mismatch for '{logical_name}': "
                f"expected {expected_sha}, got {actual_sha}. "
                "The snapshot may have been tampered with."
            )

    return pd.read_parquet(parquet_path, engine="pyarrow")
