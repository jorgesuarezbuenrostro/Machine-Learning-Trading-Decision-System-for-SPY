"""Tests for C3: new V3 technical features (MA100 stack, return_10d, bb_position, crossovers)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.features.technical import (  # noqa: E402
    bb_position,
    bearish_ma_stack_v3,
    bullish_ma_stack_v3,
    ema9_cross_down_sma20,
    ema9_cross_up_sma20,
    ma40_above_ma100,
    ma40_ma100_gap,
    ma100_above_ma200,
    ma100_ma200_gap,
    price_ma100,
    return_10d,
)

_NEW_V3_TECHNICAL = [
    price_ma100,
    ma40_ma100_gap,
    ma100_ma200_gap,
    ma40_above_ma100,
    ma100_above_ma200,
    bullish_ma_stack_v3,
    bearish_ma_stack_v3,
    return_10d,
    bb_position,
    ema9_cross_up_sma20,
    ema9_cross_down_sma20,
]


def _make_panel(n: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2003-01-02", periods=n)
    prices = 100.0 * (1 + rng.normal(0, 0.01, n)).cumprod()
    volumes = rng.uniform(1e6, 5e6, n)
    return pd.DataFrame(
        {
            "spy_open": prices * rng.uniform(0.999, 1.001, n),
            "spy_close": prices,
            "spy_volume": volumes,
        },
        index=idx,
    )


def _make_trending_panel(n: int = 300) -> pd.DataFrame:
    """Panel with steadily rising prices so MA ordering is predictable."""
    idx = pd.bdate_range("2003-01-02", periods=n)
    prices = pd.Series(100.0 + np.arange(n) * 0.5, index=idx)
    volumes = pd.Series(np.ones(n) * 2e6, index=idx)
    return pd.DataFrame(
        {
            "spy_open": prices,
            "spy_close": prices,
            "spy_volume": volumes,
        },
        index=idx,
    )


class TestNewTechnicalReturnsSeries:
    def test_all_return_series(self):
        panel = _make_panel()
        for fn in _NEW_V3_TECHNICAL:
            result = fn(panel)
            assert isinstance(result, pd.Series), f"{fn.__name__} must return pd.Series"
            assert len(result) == len(panel), f"{fn.__name__} length mismatch"
            assert result.index.equals(panel.index), f"{fn.__name__} index mismatch"

    def test_no_shift_minus_used(self):
        """Regression: no shift(-n) anywhere in technical.py."""
        import re

        tech_path = REPO_ROOT / "src" / "spy_v2" / "features" / "technical.py"
        src = tech_path.read_text()
        assert not re.search(r"shift\(-", src), "shift(-n) found in technical.py"


class TestPriceMa100:
    def test_trending_panel_value(self):
        panel = _make_trending_panel()
        result = price_ma100(panel)
        # In a steadily rising series price > MA100 => positive values after warmup
        warmed = result.dropna()
        assert len(warmed) > 0
        assert (warmed > 0).all(), "price > MA100 in rising trend"

    def test_cold_start_nan(self):
        panel = _make_panel()
        result = price_ma100(panel)
        assert result.iloc[:99].isna().all(), "first 99 rows must be NaN (MA100 needs 100 points)"

    def test_no_nan_after_warmup(self):
        panel = _make_panel(n=300)
        result = price_ma100(panel)
        assert result.iloc[100:].notna().all()


class TestMa100Gaps:
    def test_ma40_ma100_gap_trending(self):
        panel = _make_trending_panel()
        result = ma40_ma100_gap(panel)
        warmed = result.dropna()
        # In rising trend MA40 > MA100 => gap > 0
        assert (warmed > 0).all()

    def test_ma100_ma200_gap_cold_start(self):
        panel = _make_panel()
        result = ma100_ma200_gap(panel)
        assert result.iloc[:199].isna().all(), "need 200 points for MA200"


class TestMa100Flags:
    def test_ma40_above_ma100_binary(self):
        panel = _make_panel()
        result = ma40_above_ma100(panel)
        assert result.dtype == "int8"
        assert set(result.dropna().unique()).issubset({0, 1})

    def test_ma100_above_ma200_binary(self):
        panel = _make_panel()
        result = ma100_above_ma200(panel)
        assert result.dtype == "int8"
        assert set(result.dropna().unique()).issubset({0, 1})

    def test_trending_ma40_above_ma100(self):
        panel = _make_trending_panel()
        result = ma40_above_ma100(panel)
        warmed = result.iloc[100:]  # MA100 warmed up
        assert (warmed == 1).all(), "in steadily rising trend MA40 > MA100"


class TestV3Stacks:
    def test_bullish_stack_v3_trending(self):
        panel = _make_trending_panel()
        result = bullish_ma_stack_v3(panel)
        assert result.dtype == "int8"
        # After full warmup (200 days), all should be 1 in rising trend
        warmed = result.iloc[200:]
        assert (warmed == 1).all(), "bullish_ma_stack_v3 should be 1 in rising trend after warmup"

    def test_bearish_stack_v3_falling(self):
        n = 300
        idx = pd.bdate_range("2003-01-02", periods=n)
        prices = pd.Series(200.0 - np.arange(n) * 0.5, index=idx)
        panel = pd.DataFrame(
            {
                "spy_open": prices,
                "spy_close": prices,
                "spy_volume": np.ones(n) * 2e6,
            },
            index=idx,
        )
        result = bearish_ma_stack_v3(panel)
        assert result.dtype == "int8"
        warmed = result.iloc[200:]
        assert (warmed == 1).all(), "bearish_ma_stack_v3 should be 1 in falling trend after warmup"

    def test_stacks_mutually_exclusive(self):
        panel = _make_panel(n=300)
        bull = bullish_ma_stack_v3(panel)
        bear = bearish_ma_stack_v3(panel)
        # They should never both be 1 on the same day
        assert ((bull == 1) & (bear == 1)).sum() == 0


class TestReturn10d:
    def test_cold_start_nan(self):
        panel = _make_panel()
        result = return_10d(panel)
        assert result.iloc[:10].isna().all(), "first 10 rows should be NaN"

    def test_value_after_warmup(self):
        n = 200
        idx = pd.bdate_range("2003-01-02", periods=n)
        prices = pd.Series(100.0 + np.arange(n) * 1.0, index=idx)
        panel = pd.DataFrame(
            {
                "spy_open": prices,
                "spy_close": prices,
                "spy_volume": np.ones(n) * 2e6,
            },
            index=idx,
        )
        result = return_10d(panel)
        # Price at t is 100+t, price at t-10 is 100+t-10
        # Return = (100+t)/(100+t-10) - 1 ≈ 10/110 ≈ 0.0909 for t=10
        assert result.iloc[10] == pytest.approx(10.0 / 100.0, rel=1e-4)


class TestBbPosition:
    def test_range_0_to_1_in_normal_market(self):
        panel = _make_panel(n=300)
        result = bb_position(panel)
        warmed = result.dropna()
        # Values should cluster near [0, 1]; allow slight overflow from price noise
        assert (warmed >= -0.5).all() and (warmed <= 1.5).all()

    def test_cold_start_nan(self):
        panel = _make_panel()
        result = bb_position(panel)
        assert result.iloc[:19].isna().all(), "need 20 points for Bollinger bands"

    def test_center_on_constant_panel(self):
        n = 100
        idx = pd.bdate_range("2003-01-02", periods=n)
        prices = pd.Series(np.ones(n) * 100.0, index=idx)
        panel = pd.DataFrame(
            {
                "spy_open": prices,
                "spy_close": prices,
                "spy_volume": np.ones(n) * 2e6,
            },
            index=idx,
        )
        result = bb_position(panel)
        # Constant series → std=0, fallback to 0.5
        warmed = result.iloc[20:]
        assert np.allclose(warmed.values, 0.5)


class TestCrossoverFlags:
    def test_cross_up_binary(self):
        panel = _make_panel()
        result = ema9_cross_up_sma20(panel)
        assert result.dtype == "int8"
        assert set(result.unique()).issubset({0, 1})

    def test_cross_down_binary(self):
        panel = _make_panel()
        result = ema9_cross_down_sma20(panel)
        assert result.dtype == "int8"
        assert set(result.unique()).issubset({0, 1})

    def test_cross_up_triggers_on_crossover(self):
        """Construct a panel where EMA9 crosses above MA20 at a known point."""
        n = 80
        idx = pd.bdate_range("2003-01-02", periods=n)
        # First 40 days: falling prices (EMA9 < MA20), next 40 days: rising prices (EMA9 > MA20)
        prices = np.concatenate(
            [
                100.0 - np.arange(40) * 0.5,
                80.0 + np.arange(40) * 0.8,
            ]
        )
        panel = pd.DataFrame(
            {
                "spy_open": prices,
                "spy_close": prices,
                "spy_volume": np.ones(n) * 2e6,
            },
            index=idx,
        )
        result_up = ema9_cross_up_sma20(panel)
        result_down = ema9_cross_down_sma20(panel)
        # There should be at least one cross_up event in the second half
        assert result_up.iloc[40:].sum() >= 1
        # Cross up and cross down should not both fire on the same day
        assert ((result_up == 1) & (result_down == 1)).sum() == 0

    def test_no_cross_in_steady_trend(self):
        panel = _make_trending_panel()
        result = ema9_cross_up_sma20(panel)
        # Steadily rising trend: after the first real cross, EMA9 stays above MA20.
        # After the initial warmup period (first ~30 days), no new cross_up events.
        # Also verify no cold-start false positive at warmup boundary (row 19).
        assert result.iloc[19] == 0, "No spurious cross_up on first valid MA20 day"
        assert result.iloc[30:].sum() == 0, "No repeated cross_up in steady uptrend"

    def test_lag_contracts_registered(self):
        from spy_v2.integrity import _CONTRACT_REGISTRY

        new_features = [
            "price_ma100",
            "ma40_ma100_gap",
            "ma100_ma200_gap",
            "ma40_above_ma100",
            "ma100_above_ma200",
            "bullish_ma_stack_v3",
            "bearish_ma_stack_v3",
            "return_10d",
            "bb_position",
            "ema9_cross_up_sma20",
            "ema9_cross_down_sma20",
        ]
        for name in new_features:
            assert name in _CONTRACT_REGISTRY, f"LagContract not registered for {name}"
