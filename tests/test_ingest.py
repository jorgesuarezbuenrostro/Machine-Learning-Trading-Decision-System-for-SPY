import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

import spy_v2.ingest as ingest_mod
import spy_v2.logging as log_mod
from spy_v2.config import load_config
from spy_v2.ingest import fetch_fred, load_raw, snapshot_raw

REPO_ROOT = Path(__file__).parent.parent
CONFIG_DIR = REPO_ROOT / "config"


@pytest.fixture
def cfg():
    return load_config(CONFIG_DIR)


@pytest.fixture(autouse=True)
def isolate_dirs(tmp_path, monkeypatch):
    """Redirect raw data dir and state dir to tmp_path for test isolation."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    monkeypatch.setattr(ingest_mod, "_RAW_DIR", raw_dir)
    monkeypatch.setattr(log_mod, "_STATE_DIR", state_dir)
    monkeypatch.setattr(log_mod, "_current_run_id", "test-run-id")


def _make_df_covering(data_cfg) -> pd.DataFrame:
    """Return minimal OHLCV DataFrame with two rows spanning the config window."""
    idx = pd.DatetimeIndex(
        [
            pd.Timestamp(data_cfg.window_start),
            pd.Timestamp(data_cfg.window_end),
        ]
    )
    return pd.DataFrame(
        {
            "Open": [100.0, 101.0],
            "High": [101.0, 102.0],
            "Low": [99.0, 100.0],
            "Close": [100.5, 101.5],
            "Volume": [1_000_000, 1_000_000],
        },
        index=idx,
    )


def _make_fred_df(data_cfg) -> pd.DataFrame:
    idx = pd.DatetimeIndex(
        [
            pd.Timestamp(data_cfg.window_start),
            pd.Timestamp(data_cfg.window_end),
        ]
    )
    return pd.DataFrame({"value": [1.5, 2.0]}, index=idx)


@pytest.fixture
def patched_ingest(cfg, monkeypatch):
    """Stub fetch functions with covering data; create manual/move.parquet."""
    monkeypatch.setattr(
        ingest_mod,
        "fetch_yfinance",
        lambda sym, *a, **kw: _make_df_covering(cfg.data),
    )
    monkeypatch.setenv("FRED_API_KEY", "fake_key")
    monkeypatch.setattr(
        ingest_mod,
        "fetch_fred",
        lambda *a, **kw: _make_fred_df(cfg.data),
    )
    manual_dir = ingest_mod._RAW_DIR / "manual"
    manual_dir.mkdir(parents=True)
    (manual_dir / "move.parquet").write_bytes(b"fake_move_parquet_data")
    return cfg


# ---------------------------------------------------------------------------
# AC: snapshot_raw creates manifest for yfinance symbol
# ---------------------------------------------------------------------------


def test_snapshot_yfinance_creates_manifest(patched_ingest):
    cfg = patched_ingest
    snapshot_raw(cfg.data)

    manifest_path = ingest_mod._RAW_DIR / "yfinance" / "SPY" / "manifest.json"
    assert manifest_path.exists(), "manifest.json not created for SPY"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["source"] == "yfinance"
    assert manifest["symbol"] == "SPY"
    assert len(manifest["snapshots"]) == 1
    assert manifest["current"] is not None


# ---------------------------------------------------------------------------
# AC: snapshot_raw creates parquet file for yfinance symbol
# ---------------------------------------------------------------------------


def test_snapshot_yfinance_creates_parquet(patched_ingest):
    cfg = patched_ingest
    snapshot_raw(cfg.data)

    spy_dir = ingest_mod._RAW_DIR / "yfinance" / "SPY"
    parquets = list(spy_dir.glob("*.parquet"))
    assert len(parquets) == 1, f"Expected 1 parquet snapshot, got {len(parquets)}"


# ---------------------------------------------------------------------------
# AC: second call without force_refresh skips all already-covered symbols
# ---------------------------------------------------------------------------


def test_snapshot_second_call_skips(patched_ingest, monkeypatch):
    cfg = patched_ingest
    call_count = {"n": 0}

    def counting_fetch(sym, *a, **kw):
        call_count["n"] += 1
        return _make_df_covering(cfg.data)

    monkeypatch.setattr(ingest_mod, "fetch_yfinance", counting_fetch)

    snapshot_raw(cfg.data)
    count_after_first = call_count["n"]
    assert count_after_first > 0, "fetch_yfinance was never called on first run"

    snapshot_raw(cfg.data)  # second call — coverage satisfied, should skip
    assert (
        call_count["n"] == count_after_first
    ), "fetch_yfinance was called again on second run without force_refresh"


# ---------------------------------------------------------------------------
# AC: force_refresh=True triggers re-fetch even when coverage is satisfied
# ---------------------------------------------------------------------------


def test_snapshot_force_refresh_refetches(patched_ingest, monkeypatch):
    cfg = patched_ingest
    call_count = {"n": 0}

    def counting_fetch(sym, *a, **kw):
        call_count["n"] += 1
        return _make_df_covering(cfg.data)

    monkeypatch.setattr(ingest_mod, "fetch_yfinance", counting_fetch)

    snapshot_raw(cfg.data)
    count_after_first = call_count["n"]

    snapshot_raw(cfg.data, force_refresh=True)
    assert call_count["n"] > count_after_first, "fetch_yfinance was not called on force_refresh"


# ---------------------------------------------------------------------------
# AC: missing manual file raises FileNotFoundError mentioning logical name
# ---------------------------------------------------------------------------


def test_snapshot_manual_missing_raises(cfg, monkeypatch):
    monkeypatch.setattr(
        ingest_mod,
        "fetch_yfinance",
        lambda sym, *a, **kw: _make_df_covering(cfg.data),
    )
    monkeypatch.setenv("FRED_API_KEY", "fake_key")
    monkeypatch.setattr(
        ingest_mod,
        "fetch_fred",
        lambda *a, **kw: _make_fred_df(cfg.data),
    )
    # Intentionally omit creating manual/move.parquet

    with pytest.raises(FileNotFoundError, match="move"):
        snapshot_raw(cfg.data)


# ---------------------------------------------------------------------------
# AC: existing manual file is registered in a manifest with sha256
# ---------------------------------------------------------------------------


def test_snapshot_manual_existing_registers(patched_ingest):
    cfg = patched_ingest
    snapshot_raw(cfg.data)

    manifest_path = ingest_mod._RAW_DIR / "manual" / "move_manifest.json"
    assert manifest_path.exists(), "manual manifest not created for move"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["source"] == "manual"
    assert "sha256" in manifest


# ---------------------------------------------------------------------------
# AC: load_raw returns DataFrame with DatetimeIndex and OHLCV columns
# ---------------------------------------------------------------------------


def test_load_raw_returns_ohlcv_dataframe(patched_ingest):
    cfg = patched_ingest
    snapshot_raw(cfg.data)
    df = load_raw("spy")

    assert isinstance(df.index, pd.DatetimeIndex), "Index must be DatetimeIndex"
    for col in ("Open", "High", "Low", "Close", "Volume"):
        assert col in df.columns, f"Missing column: {col}"


# ---------------------------------------------------------------------------
# AC: load_raw raises ValueError on sha256 checksum mismatch
# ---------------------------------------------------------------------------


def test_load_raw_raises_on_checksum_mismatch(patched_ingest):
    cfg = patched_ingest
    snapshot_raw(cfg.data)

    spy_dir = ingest_mod._RAW_DIR / "yfinance" / "SPY"
    parquet_file = next(spy_dir.glob("*.parquet"))
    parquet_file.write_bytes(b"tampered_parquet_content")

    with pytest.raises(ValueError, match="[Cc]hecksum"):
        load_raw("spy")


# ---------------------------------------------------------------------------
# AC: retroactive change detection logs yfinance_retroactive_change event
# ---------------------------------------------------------------------------


def test_retroactive_change_logs_audit_event(patched_ingest, monkeypatch):
    cfg = patched_ingest
    call_count = {"n": 0}

    def mock_fetch(sym, *a, **kw):
        call_count["n"] += 1
        df = _make_df_covering(cfg.data).copy()
        if call_count["n"] > 1:
            df["Close"] = df["Close"] + 99.0  # simulate a retroactive data revision
        return df

    monkeypatch.setattr(ingest_mod, "fetch_yfinance", mock_fetch)

    snapshot_raw(cfg.data)
    snapshot_raw(cfg.data, force_refresh=True)

    audit_path = log_mod._STATE_DIR / "audit.jsonl"
    assert audit_path.exists(), "audit.jsonl was not created"
    events = [json.loads(line) for line in audit_path.read_text().splitlines() if line.strip()]
    event_names = [e["event"] for e in events]
    assert (
        "yfinance_retroactive_change" in event_names
    ), f"yfinance_retroactive_change not found; got: {event_names}"


# ---------------------------------------------------------------------------
# AC: fetch_fred raises EnvironmentError when FRED_API_KEY is missing
# ---------------------------------------------------------------------------


def test_fetch_fred_raises_on_missing_api_key(monkeypatch):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    with pytest.raises(EnvironmentError, match="FRED_API_KEY"):
        fetch_fred("DGS10", date(2020, 1, 1), date(2021, 1, 1))


# ---------------------------------------------------------------------------
# AC: snapshot_raw creates FRED manifest under data/raw/fred/<series_id>/
# ---------------------------------------------------------------------------


def test_snapshot_fred_creates_manifest(patched_ingest):
    cfg = patched_ingest
    snapshot_raw(cfg.data)

    manifest_path = ingest_mod._RAW_DIR / "fred" / "DGS10" / "manifest.json"
    assert manifest_path.exists(), "manifest.json not created for DGS10"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["source"] == "fred"
    assert manifest["series_id"] == "DGS10"


# ---------------------------------------------------------------------------
# AC: load_raw raises before snapshot_raw has run (no registry)
# ---------------------------------------------------------------------------


def test_load_raw_raises_before_snapshot():
    # registry.json does not exist — load_raw must raise, not silently fail
    with pytest.raises((FileNotFoundError, KeyError)):
        load_raw("spy")
