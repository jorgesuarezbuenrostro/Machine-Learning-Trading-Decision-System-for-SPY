"""Tests for C9: feature panel build pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.config import load_config  # noqa: E402
from spy_v2.pipeline import (  # noqa: E402
    build_feature_panel,
    load_feature_panel,
    write_feature_panel,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_CFG = load_config(REPO_ROOT / "config")

_REQUIRED_COLS = [
    "spy_open",
    "spy_close",
    "spy_volume",
    "vix_close",
    "uso_close",
    "move_close",
    "tlt_close",
]


def _make_panel(n: int = 350, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Start well before holdout
    dates = pd.date_range("2021-01-04", periods=n, freq="B")
    spy_close = 400.0 * np.cumprod(1 + rng.normal(0.0002, 0.01, n))
    spy_open = spy_close * rng.uniform(0.998, 1.002, n)
    spy_volume = rng.integers(50_000_000, 150_000_000, n).astype(float)
    vix_close = 15.0 * np.exp(rng.normal(0, 0.05, n))
    uso_close = 60.0 * np.cumprod(1 + rng.normal(0, 0.015, n))
    move_close = 80.0 * np.exp(rng.normal(0, 0.04, n))
    tlt_close = 140.0 * np.cumprod(1 + rng.normal(0.0001, 0.005, n))
    return pd.DataFrame(
        {
            "spy_open": spy_open,
            "spy_close": spy_close,
            "spy_volume": spy_volume,
            "vix_close": vix_close,
            "uso_close": uso_close,
            "move_close": move_close,
            "tlt_close": tlt_close,
        },
        index=dates,
    )


# ---------------------------------------------------------------------------
# AC: build_feature_panel returns a DataFrame
# ---------------------------------------------------------------------------


def test_build_returns_dataframe():
    panel = _make_panel()
    result = build_feature_panel(panel, _CFG)
    assert isinstance(result, pd.DataFrame)


# ---------------------------------------------------------------------------
# AC: target column present, all non-NaN
# ---------------------------------------------------------------------------


def test_target_column_present():
    panel = _make_panel()
    result = build_feature_panel(panel, _CFG)
    assert "target" in result.columns


def test_no_nan_in_result():
    panel = _make_panel()
    result = build_feature_panel(panel, _CFG)
    assert not result.isnull().any().any(), "Feature panel must contain no NaN after build"


# ---------------------------------------------------------------------------
# AC: holdout exclusion
# ---------------------------------------------------------------------------


def test_holdout_rows_excluded():
    panel = _make_panel()
    result = build_feature_panel(panel, _CFG)
    holdout_start = _CFG.data.holdout_start
    dates_in_result = result.index.date
    assert all(d < holdout_start for d in dates_in_result), "Output panel must not contain holdout rows"


# ---------------------------------------------------------------------------
# AC: all non-sentiment features present
# ---------------------------------------------------------------------------


def test_all_non_sentiment_features_present():
    from spy_v2.integrity import get_registered_contracts
    from spy_v2.pipeline import _ALL_SIMPLE_FNS

    panel = _make_panel()
    result = build_feature_panel(panel, _CFG)
    contracts = get_registered_contracts()
    # Check only features that the V2 dispatch table declares (plus crisis_regime).
    # The global contract registry also contains V3-only features (qqq_*, oil_*,
    # price_ma100, bb_position, etc.) that are registered at module import time but
    # are not built by the V2 pipeline. Those are tested separately by the V3 gate.
    v2_declared = set(_ALL_SIMPLE_FNS.keys()) | {"crisis_regime"}
    non_sent = [n for n in contracts if not n.startswith("sent_") and n in v2_declared]
    for feat in non_sent:
        assert feat in result.columns, f"Feature '{feat}' missing from panel"


# ---------------------------------------------------------------------------
# AC: sentiment sentinel raises NotImplementedError
# ---------------------------------------------------------------------------


def test_sentiment_sentinel_raises():
    panel = _make_panel()
    with pytest.raises((NotImplementedError, ValueError)):
        build_feature_panel(panel, _CFG, regime_spec={"sent_avg": {"type": "sent_avg"}})


# ---------------------------------------------------------------------------
# AC: determinism — two runs produce identical output
# ---------------------------------------------------------------------------


def test_build_determinism():
    panel = _make_panel(seed=7)
    r1 = build_feature_panel(panel, _CFG)
    r2 = build_feature_panel(panel, _CFG)
    pd.testing.assert_frame_equal(r1, r2)


# ---------------------------------------------------------------------------
# AC: write_feature_panel → load_feature_panel round-trips losslessly
# ---------------------------------------------------------------------------


def test_write_load_round_trip(tmp_path):
    panel = _make_panel()
    fp = build_feature_panel(panel, _CFG)
    audit = {"test": "ok"}
    out_path = write_feature_panel(fp, audit, tmp_path, "abc123")
    assert out_path.exists()
    loaded, meta = load_feature_panel(tmp_path, "abc123")
    pd.testing.assert_frame_equal(fp, loaded, check_freq=False)
    assert "row_count" in meta


# ---------------------------------------------------------------------------
# AC: sha256 tamper detection raises
# ---------------------------------------------------------------------------


def test_load_raises_on_sha256_mismatch(tmp_path):
    panel = _make_panel()
    fp = build_feature_panel(panel, _CFG)
    write_feature_panel(fp, {}, tmp_path, "xyz789")
    parquet_path = tmp_path / "features_xyz789.parquet"
    parquet_path.write_bytes(parquet_path.read_bytes() + b"\x00")  # tamper
    with pytest.raises(Exception, match="sha256"):
        load_feature_panel(tmp_path, "xyz789")


# ---------------------------------------------------------------------------
# AC: metadata JSON contains required keys
# ---------------------------------------------------------------------------


def test_metadata_keys(tmp_path):
    panel = _make_panel()
    fp = build_feature_panel(panel, _CFG)
    write_feature_panel(fp, {"test": "ok"}, tmp_path, "meta_test")
    meta_path = tmp_path / "features_meta_test.meta.json"
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for key in ["row_count", "feature_count", "sha256", "date_start", "date_end"]:
        assert key in meta, f"metadata missing key: {key}"


# ---------------------------------------------------------------------------
# AC: row count is less than input panel length (cold-start + target NaN drop)
# ---------------------------------------------------------------------------


def test_row_count_less_than_panel():
    panel = _make_panel()
    result = build_feature_panel(panel, _CFG)
    assert len(result) < len(panel), "Cold-start and target NaN rows must be dropped"


# ---------------------------------------------------------------------------
# AC: missing required column raises ValueError
# ---------------------------------------------------------------------------


def test_missing_required_column_raises():
    panel = _make_panel()
    incomplete = panel.drop(columns=["vix_close"])
    with pytest.raises((ValueError, KeyError)):
        build_feature_panel(incomplete, _CFG)
