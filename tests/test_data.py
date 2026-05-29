import hashlib
import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

import spy_v2.data as data_mod
import spy_v2.logging as log_mod
from spy_v2.config import DataConfig
from spy_v2.data import build_clean_panel, load_clean_panel, write_clean_panel

REPO_ROOT = Path(__file__).parent.parent

# Small test window: 5 NYSE trading days (Mon–Fri, 2021-01-04 to 2021-01-08)
_WINDOW_START = date(2021, 1, 4)
_HOLDOUT_START = date(2021, 1, 11)  # following Monday → non-holdout ends 2021-01-08
_WINDOW_END = date(2021, 3, 31)

_TRADING_DAYS = pd.DatetimeIndex(
    ["2021-01-04", "2021-01-05", "2021-01-06", "2021-01-07", "2021-01-08"]
)

EXPECTED_COLUMNS = [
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


@pytest.fixture
def small_cfg():
    return DataConfig(
        window_start=_WINDOW_START,
        window_end=_WINDOW_END,
        holdout_start=_HOLDOUT_START,
        symbols={"spy": "SPY", "vix": "^VIX", "uso": "USO", "tlt": "TLT", "move": "__manual__"},
        frequency="B",
        fred_series=["DGS10"],
    )


@pytest.fixture(autouse=True)
def isolate_state(tmp_path, monkeypatch):
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    monkeypatch.setattr(log_mod, "_STATE_DIR", state_dir)
    monkeypatch.setattr(log_mod, "_current_run_id", "test-run-id")


# ---------------------------------------------------------------------------
# Sample data helpers
# ---------------------------------------------------------------------------


def _ohlcv(dates, base=100.0, vol=1_000_000):
    n = len(dates)
    return pd.DataFrame(
        {
            "Open": [base + i * 0.1 for i in range(n)],
            "High": [base + i * 0.1 + 1 for i in range(n)],
            "Low": [base + i * 0.1 - 1 for i in range(n)],
            "Close": [base + i * 0.1 + 0.5 for i in range(n)],
            "Volume": [vol] * n,
        },
        index=pd.DatetimeIndex(dates),
    )


def _close(dates, base=50.0):
    return pd.DataFrame(
        {"Close": [base + i * 0.01 for i in range(len(dates))]},
        index=pd.DatetimeIndex(dates),
    )


def _value(dates, val=2.0):
    return pd.DataFrame(
        {"value": [val + i * 0.01 for i in range(len(dates))]},
        index=pd.DatetimeIndex(dates),
    )


def _standard_loader(dates=None):
    """Return a load_raw stub that covers all sources for the given dates."""
    if dates is None:
        dates = _TRADING_DAYS
    mapping = {
        "spy": lambda: _ohlcv(dates),
        "vix": lambda: _close(dates),
        "uso": lambda: _close(dates, base=30.0),
        "tlt": lambda: _ohlcv(dates, base=140.0),
        "move": lambda: _close(dates, base=60.0),
        "dgs10": lambda: _value(dates),
    }

    def _load(name):
        if name not in mapping:
            raise KeyError(f"No sample data for: {name!r}")
        return mapping[name]()

    return _load


# ---------------------------------------------------------------------------
# AC: correct columns in correct order
# ---------------------------------------------------------------------------


def test_build_clean_panel_has_correct_columns(small_cfg, monkeypatch):
    monkeypatch.setattr(data_mod, "load_raw", _standard_loader())
    df = build_clean_panel(small_cfg)
    assert list(df.columns) == EXPECTED_COLUMNS, f"Got: {list(df.columns)}"


# ---------------------------------------------------------------------------
# AC: tz-naive DatetimeIndex, sorted ascending, no duplicates
# ---------------------------------------------------------------------------


def test_build_clean_panel_has_clean_datetimeindex(small_cfg, monkeypatch):
    monkeypatch.setattr(data_mod, "load_raw", _standard_loader())
    df = build_clean_panel(small_cfg)

    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.tzinfo is None, "Index must be tz-naive"
    assert df.index.is_monotonic_increasing, "Index must be sorted ascending"
    assert df.index.is_unique, "Index must have no duplicates"


# ---------------------------------------------------------------------------
# AC: no NaN in output
# ---------------------------------------------------------------------------


def test_build_clean_panel_no_nan(small_cfg, monkeypatch):
    monkeypatch.setattr(data_mod, "load_raw", _standard_loader())
    df = build_clean_panel(small_cfg)
    assert not df.isnull().any().any(), "Output panel must have no NaN values"


# ---------------------------------------------------------------------------
# AC: volume columns are int64
# ---------------------------------------------------------------------------


def test_build_clean_panel_volume_columns_are_int64(small_cfg, monkeypatch):
    monkeypatch.setattr(data_mod, "load_raw", _standard_loader())
    df = build_clean_panel(small_cfg)
    assert df["spy_volume"].dtype == "int64", f"spy_volume dtype: {df['spy_volume'].dtype}"
    assert df["tlt_volume"].dtype == "int64", f"tlt_volume dtype: {df['tlt_volume'].dtype}"


# ---------------------------------------------------------------------------
# AC: non-holdout build contains no rows >= holdout_start
# ---------------------------------------------------------------------------


def test_build_clean_panel_excludes_holdout_rows(small_cfg, monkeypatch):
    monkeypatch.setattr(data_mod, "load_raw", _standard_loader())
    df = build_clean_panel(small_cfg)
    holdout_ts = pd.Timestamp(_HOLDOUT_START)
    assert (df.index < holdout_ts).all(), "Panel must not contain holdout rows"


# ---------------------------------------------------------------------------
# AC: missing SPY row raises ValueError
# ---------------------------------------------------------------------------


def test_build_clean_panel_missing_spy_row_raises(small_cfg, monkeypatch):
    spy_with_gap = _TRADING_DAYS[[0, 1, 3, 4]]  # 2021-01-06 missing

    def _load(name):
        if name == "spy":
            return _ohlcv(spy_with_gap)
        return _standard_loader()(name)

    monkeypatch.setattr(data_mod, "load_raw", _load)
    with pytest.raises(ValueError, match="[Ss][Pp][Yy]"):
        build_clean_panel(small_cfg)


# ---------------------------------------------------------------------------
# AC: 1-day gap in non-SPY asset is forward-filled (does not raise)
# ---------------------------------------------------------------------------


def test_build_clean_panel_one_day_gap_forward_filled(small_cfg, monkeypatch):
    vix_with_gap = _TRADING_DAYS[[0, 2, 3, 4]]  # 2021-01-05 missing

    def _load(name):
        if name == "vix":
            return _close(vix_with_gap)
        return _standard_loader()(name)

    monkeypatch.setattr(data_mod, "load_raw", _load)
    df = build_clean_panel(small_cfg)  # must not raise
    assert not df["vix_close"].isnull().any(), "vix_close must be NaN-free after forward-fill"


# ---------------------------------------------------------------------------
# AC: 2-consecutive-day gap in non-SPY asset raises ValueError
# ---------------------------------------------------------------------------


def test_build_clean_panel_two_day_gap_raises(small_cfg, monkeypatch):
    vix_sparse = _TRADING_DAYS[[0, 3, 4]]  # 2021-01-05 and 2021-01-06 missing

    def _load(name):
        if name == "vix":
            return _close(vix_sparse)
        return _standard_loader()(name)

    monkeypatch.setattr(data_mod, "load_raw", _load)
    with pytest.raises(ValueError, match="vix"):
        build_clean_panel(small_cfg)


# ---------------------------------------------------------------------------
# AC: DGS10 1-day gap (FRED bank holiday) is tolerated and forward-filled
# ---------------------------------------------------------------------------


def test_dgs10_one_day_gap_forward_filled(small_cfg, monkeypatch):
    dgs10_with_gap = _TRADING_DAYS[[0, 2, 3, 4]]  # 2021-01-05 missing

    def _load(name):
        if name == "dgs10":
            return _value(dgs10_with_gap)
        return _standard_loader()(name)

    monkeypatch.setattr(data_mod, "load_raw", _load)
    df = build_clean_panel(small_cfg)
    assert not df["dgs10"].isnull().any(), "dgs10 must be NaN-free after forward-fill"


# ---------------------------------------------------------------------------
# AC: write_clean_panel produces sidecar JSON with required fields
# ---------------------------------------------------------------------------


def test_write_clean_panel_produces_sidecar_json(small_cfg, monkeypatch, tmp_path):
    monkeypatch.setattr(data_mod, "load_raw", _standard_loader())
    df = build_clean_panel(small_cfg)
    write_clean_panel(df, tmp_path, "abc123")

    sidecar = tmp_path / "panel_abc123.json"
    assert sidecar.exists(), "sidecar JSON not found"
    meta = json.loads(sidecar.read_text())
    for field in ("row_count", "first_date", "last_date", "missing_pre_fill"):
        assert field in meta, f"sidecar JSON missing field: {field!r}"


# ---------------------------------------------------------------------------
# AC: write_clean_panel → load_clean_panel round-trips losslessly
# ---------------------------------------------------------------------------


def test_write_load_clean_panel_round_trips(small_cfg, monkeypatch, tmp_path):
    monkeypatch.setattr(data_mod, "load_raw", _standard_loader())
    df = build_clean_panel(small_cfg)
    write_clean_panel(df, tmp_path, "testhash")
    loaded = load_clean_panel(tmp_path, "testhash")

    assert list(loaded.columns) == list(df.columns)
    assert len(loaded) == len(df)
    pd.testing.assert_frame_equal(df, loaded, check_like=False)


# ---------------------------------------------------------------------------
# AC: write_clean_panel is deterministic (sha256 equal across two writes)
# ---------------------------------------------------------------------------


def test_write_clean_panel_is_deterministic(small_cfg, monkeypatch, tmp_path):
    monkeypatch.setattr(data_mod, "load_raw", _standard_loader())
    df = build_clean_panel(small_cfg)

    dir1 = tmp_path / "run1"
    dir2 = tmp_path / "run2"
    dir1.mkdir()
    dir2.mkdir()
    write_clean_panel(df, dir1, "hashx")
    write_clean_panel(df, dir2, "hashx")

    sha1 = hashlib.sha256((dir1 / "panel_hashx.parquet").read_bytes()).hexdigest()
    sha2 = hashlib.sha256((dir2 / "panel_hashx.parquet").read_bytes()).hexdigest()
    assert sha1 == sha2, "write_clean_panel produced non-deterministic parquet bytes"


# ---------------------------------------------------------------------------
# AC: load_final_holdout_panel has @look_once wrapper (introspectable)
# ---------------------------------------------------------------------------


def test_load_final_holdout_panel_has_look_once_wrapper():
    from spy_v2.data import load_final_holdout_panel

    assert hasattr(
        load_final_holdout_panel, "__wrapped__"
    ), "load_final_holdout_panel must be decorated with @look_once"
