"""Tests for C3: technical features."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.features.technical import (  # noqa: E402
    _ema,
    _ma,
    bearish_ma_stack,
    bollinger_width,
    bullish_ma_stack,
    ema9_above_ma20,
    ema9_ma20_gap,
    ma20_above_ma40,
    ma20_ma40_gap,
    ma40_above_ma200,
    ma40_ma200_gap,
    price_ema9,
    price_ma20,
    price_ma40,
    price_ma200,
    return_1d,
    return_5d,
    volume_ratio,
)

# ---------------------------------------------------------------------------
# Test panel helpers
# ---------------------------------------------------------------------------

_ALL_TECHNICAL_FUNCS = [
    price_ema9,
    price_ma20,
    price_ma40,
    price_ma200,
    ema9_ma20_gap,
    ma20_ma40_gap,
    ma40_ma200_gap,
    ema9_above_ma20,
    ma20_above_ma40,
    ma40_above_ma200,
    bullish_ma_stack,
    bearish_ma_stack,
    return_1d,
    return_5d,
    volume_ratio,
    bollinger_width,
]


def _make_panel(n: int = 250, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-04", periods=n, freq="B")
    close = 400.0 * np.cumprod(1 + rng.normal(0.0002, 0.01, n))
    volume = rng.integers(50_000_000, 200_000_000, n).astype(float)
    return pd.DataFrame({"spy_close": close, "spy_volume": volume}, index=dates)


def _constant_panel(n: int = 250, price: float = 100.0) -> pd.DataFrame:
    dates = pd.date_range("2021-01-04", periods=n, freq="B")
    close = np.full(n, price)
    volume = np.full(n, 1_000_000.0)
    return pd.DataFrame({"spy_close": close, "spy_volume": volume}, index=dates)


# ---------------------------------------------------------------------------
# AC: every function output indexed identically to panel
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fn", _ALL_TECHNICAL_FUNCS, ids=lambda f: f.__name__)
def test_output_index_matches_panel(fn):
    panel = _make_panel()
    result = fn(panel)
    assert result.index.equals(panel.index), f"{fn.__name__}: index mismatch"


# ---------------------------------------------------------------------------
# AC: purity — two calls return equal Series
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fn", _ALL_TECHNICAL_FUNCS, ids=lambda f: f.__name__)
def test_purity(fn):
    panel = _make_panel(seed=1)
    r1 = fn(panel)
    r2 = fn(panel)
    pd.testing.assert_series_equal(r1, r2)


# ---------------------------------------------------------------------------
# AC: determinism — 5 random fixtures, same result on repeated calls
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fn", _ALL_TECHNICAL_FUNCS, ids=lambda f: f.__name__)
def test_determinism_random_fixtures(fn):
    for seed in range(5):
        panel = _make_panel(seed=seed)
        r1 = fn(panel)
        r2 = fn(panel)
        pd.testing.assert_series_equal(r1, r2)


# ---------------------------------------------------------------------------
# AC: determinism — real fixture
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real_panel():
    path = REPO_ROOT / "tests" / "fixtures" / "real_panel_slice.parquet"
    if not path.exists():
        pytest.skip("real_panel_slice.parquet not found; run _generate_test_fixture.py")
    return pd.read_parquet(path)


@pytest.mark.parametrize("fn", _ALL_TECHNICAL_FUNCS, ids=lambda f: f.__name__)
def test_determinism_real_fixture(fn, real_panel):
    r1 = fn(real_panel)
    r2 = fn(real_panel)
    pd.testing.assert_series_equal(r1, r2)


# ---------------------------------------------------------------------------
# AC: future-invariance — perturbing rows > t leaves output[:t+1] unchanged
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fn", _ALL_TECHNICAL_FUNCS, ids=lambda f: f.__name__)
def test_future_invariance_random_fixtures(fn):
    for seed in range(5):
        panel = _make_panel(n=260, seed=seed)
        original = fn(panel)
        t = len(panel) // 2
        perturbed = panel.copy()
        perturbed.iloc[t + 1 :] = np.nan
        rebuilt = fn(perturbed)
        orig_slice = original.iloc[: t + 1]
        new_slice = rebuilt.iloc[: t + 1]
        # Allow NaN == NaN for cold-start rows
        mask = orig_slice.notna() & new_slice.notna()
        if mask.sum() == 0:
            continue
        np.testing.assert_allclose(
            orig_slice[mask].values.astype(float),
            new_slice[mask].values.astype(float),
            err_msg=f"{fn.__name__}: future invariance failed on seed={seed}",
        )


# ---------------------------------------------------------------------------
# AC: MA convention test — constant series returns constant MA
# ---------------------------------------------------------------------------


def test_ma_constant_panel():
    panel = _constant_panel(n=250, price=100.0)
    ma20 = _ma(panel, 20)
    # First 19 rows NaN, row 19 onward = 100.0
    assert ma20.iloc[:19].isna().all()
    np.testing.assert_allclose(ma20.iloc[19:].dropna().values, 100.0)


def test_ema_constant_panel():
    panel = _constant_panel(n=250, price=100.0)
    ema9 = _ema(panel, 9)
    # After warmup period all values should be 100.0
    warm = ema9.dropna()
    np.testing.assert_allclose(warm.values, 100.0)


# ---------------------------------------------------------------------------
# AC: bullish_ma_stack consistency
# ---------------------------------------------------------------------------


def test_bullish_ma_stack_consistency():
    """If bullish_ma_stack[t]==1, then ema9_above_ma20, ma20_above_ma40, ma40_above_ma200 all==1."""
    panel = _make_panel(n=500, seed=3)
    bs = bullish_ma_stack(panel)
    e9 = ema9_above_ma20(panel)
    m2040 = ma20_above_ma40(panel)
    m40200 = ma40_above_ma200(panel)
    bullish_rows = bs[bs == 1].index
    for idx in bullish_rows:
        assert e9[idx] == 1, f"ema9_above_ma20 not 1 where bullish_ma_stack=1 at {idx}"
        assert m2040[idx] == 1, f"ma20_above_ma40 not 1 where bullish_ma_stack=1 at {idx}"
        assert m40200[idx] == 1, f"ma40_above_ma200 not 1 where bullish_ma_stack=1 at {idx}"


# ---------------------------------------------------------------------------
# AC: bearish_ma_stack consistency
# ---------------------------------------------------------------------------


def test_bearish_ma_stack_consistency():
    """If bearish_ma_stack[t]==1, then the three component flags are all 0."""
    panel = _make_panel(n=500, seed=4)
    bs = bearish_ma_stack(panel)
    e9 = ema9_above_ma20(panel)
    m2040 = ma20_above_ma40(panel)
    m40200 = ma40_above_ma200(panel)
    bearish_rows = bs[bs == 1].index
    for idx in bearish_rows:
        assert e9[idx] == 0, f"ema9_above_ma20 not 0 where bearish_ma_stack=1 at {idx}"
        assert m2040[idx] == 0, f"ma20_above_ma40 not 0 where bearish_ma_stack=1 at {idx}"
        assert m40200[idx] == 0, f"ma40_above_ma200 not 0 where bearish_ma_stack=1 at {idx}"


# ---------------------------------------------------------------------------
# AC: all functions registered in LagContract registry at module import
# ---------------------------------------------------------------------------


def test_all_functions_registered():
    from spy_v2.integrity import get_registered_contracts

    contracts = get_registered_contracts()
    expected = [
        "price_ema9",
        "price_ma20",
        "price_ma40",
        "price_ma200",
        "ema9_ma20_gap",
        "ma20_ma40_gap",
        "ma40_ma200_gap",
        "ema9_above_ma20",
        "ma20_above_ma40",
        "ma40_above_ma200",
        "bullish_ma_stack",
        "bearish_ma_stack",
        "return_1d",
        "return_5d",
        "volume_ratio",
        "bollinger_width",
    ]
    for name in expected:
        assert name in contracts, f"'{name}' not in LagContract registry"


# ---------------------------------------------------------------------------
# AC: no negative shifts in technical.py
# ---------------------------------------------------------------------------


def test_no_negative_shifts():
    import re

    tech_file = REPO_ROOT / "src" / "spy_v2" / "features" / "technical.py"
    text = tech_file.read_text(encoding="utf-8")
    for i, line in enumerate(text.splitlines(), 1):
        assert not re.search(r"\.shift\(-", line), f"Negative shift at line {i}: {line.strip()}"
