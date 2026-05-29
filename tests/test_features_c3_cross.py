"""Tests for C3: cross-asset V3 features, V3 regime variants, V3 interactions."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.features.cross_asset_v3 import spy_qqq_ratio, spy_qqq_ratio_z20  # noqa: E402
from spy_v2.features.interactions import (  # noqa: E402
    bb_width_x_move_z20,
    return5d_x_move_z20,
    tlt_ret1d_x_move_ret1d,
    volume_x_oil_v3,
)
from spy_v2.features.regimes import oil_spike_flag_v3, risk_off_flag_v3  # noqa: E402


def _make_v3_panel(n: int = 100, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2003-01-02", periods=n)
    prices = 100.0 + rng.normal(0, 1, n).cumsum()
    return pd.DataFrame(
        {
            "spy_open": prices + rng.uniform(-0.5, 0.5, n),
            "spy_close": prices,
            "spy_volume": rng.uniform(1e6, 5e6, n),
            "vix_close": 15.0 + rng.normal(0, 1, n).cumsum().clip(-5, 50),
            "qqq_close": 80.0 + rng.normal(0, 1, n).cumsum(),
            "oil_close": 50.0 + rng.normal(0, 0.5, n).cumsum(),
            "move_close": 70.0 + rng.normal(0, 2, n).cumsum().clip(-50, 100),
            "tlt_close": 90.0 + rng.normal(0, 0.5, n).cumsum(),
        },
        index=idx,
    )


class TestCrossAsset:
    def test_ratio_returns_series(self):
        panel = _make_v3_panel()
        r = spy_qqq_ratio(panel)
        assert isinstance(r, pd.Series)
        assert len(r) == len(panel)

    def test_ratio_equals_spy_over_qqq(self):
        panel = _make_v3_panel()
        r = spy_qqq_ratio(panel)
        expected = panel["spy_close"] / panel["qqq_close"]
        pd.testing.assert_series_equal(r, expected, check_names=False)

    def test_ratio_z20_cold_start(self):
        panel = _make_v3_panel()
        r = spy_qqq_ratio_z20(panel)
        assert r.iloc[:19].isna().all(), "first 19 rows should be NaN (20-day window)"

    def test_ratio_z20_constant_panel(self):
        n = 60
        idx = pd.bdate_range("2003-01-02", periods=n)
        panel = pd.DataFrame(
            {
                "spy_close": np.ones(n) * 100.0,
                "qqq_close": np.ones(n) * 80.0,
                "spy_volume": np.ones(n) * 2e6,
            },
            index=idx,
        )
        r = spy_qqq_ratio_z20(panel)
        warmed = r.iloc[20:]
        assert np.allclose(warmed.values, 0.0), "constant ratio -> z-score = 0"

    def test_lag_contracts_registered_cross_asset(self):
        import spy_v2.features.cross_asset_v3  # trigger registration  # noqa: F401
        from spy_v2.integrity import _CONTRACT_REGISTRY

        assert "spy_qqq_ratio" in _CONTRACT_REGISTRY
        assert "spy_qqq_ratio_z20" in _CONTRACT_REGISTRY


class TestOilSpikeV3:
    def test_binary_dtype(self):
        panel = _make_v3_panel()
        result = oil_spike_flag_v3(panel)
        assert result.dtype == "int8"
        assert set(result.unique()).issubset({0, 1})

    def test_triggers_on_spike(self):
        n = 40
        idx = pd.bdate_range("2003-01-02", periods=n)
        oil = np.ones(n) * 50.0
        oil[15] = 60.0  # 5-day return from row 10: 60/50 - 1 = 0.20 > 0.05
        panel = pd.DataFrame(
            {
                "spy_open": np.ones(n) * 100.0,
                "spy_close": np.ones(n) * 100.0,
                "spy_volume": np.ones(n) * 2e6,
                "oil_close": oil,
                "vix_close": np.ones(n) * 15.0,
                "move_close": np.ones(n) * 70.0,
                "qqq_close": np.ones(n) * 80.0,
                "tlt_close": np.ones(n) * 90.0,
            },
            index=idx,
        )
        result = oil_spike_flag_v3(panel)
        assert result.iloc[15] == 1

    def test_does_not_use_uso_close(self):
        panel = _make_v3_panel()
        result = oil_spike_flag_v3(panel)
        assert result is not None


class TestRiskOffV3:
    def test_binary_dtype(self):
        panel = _make_v3_panel()
        result = risk_off_flag_v3(panel)
        assert result.dtype == "int8"
        assert set(result.unique()).issubset({0, 1})

    def test_triggers_when_two_flags_active(self):
        n = 80
        idx = pd.bdate_range("2003-01-02", periods=n)
        # VIX spikes at row 65+ to trigger high_vix_flag (expanding z-score)
        vix = np.ones(n) * 10.0
        vix[65:] = 100.0
        # Oil spikes at rows 65+ to trigger oil_spike_flag_v3 (5-day return > 0.05)
        oil = np.ones(n) * 50.0
        oil[65:] = 60.0  # 5-day return from row 60: 60/50 - 1 = 0.20 > 0.05
        panel = pd.DataFrame(
            {
                "spy_open": np.ones(n) * 100.0,
                "spy_close": np.ones(n) * 100.0,
                "spy_volume": np.ones(n) * 2e6,
                "vix_close": vix,
                "move_close": np.ones(n) * 70.0,
                "qqq_close": np.ones(n) * 80.0,
                "oil_close": oil,
                "tlt_close": np.ones(n) * 90.0,
            },
            index=idx,
        )
        result = risk_off_flag_v3(panel)
        # Both high_vix_flag and oil_spike_flag_v3 are 1 at row 65 (spike onset)
        assert result.iloc[65] == 1

    def test_lag_contracts_registered_regimes(self):
        from spy_v2.integrity import _CONTRACT_REGISTRY

        assert "oil_spike_flag_v3" in _CONTRACT_REGISTRY
        assert "risk_off_flag_v3" in _CONTRACT_REGISTRY


class TestV3Interactions:
    def test_all_return_series(self):
        panel = _make_v3_panel(n=100)
        for fn in [bb_width_x_move_z20, return5d_x_move_z20, tlt_ret1d_x_move_ret1d, volume_x_oil_v3]:
            result = fn(panel)
            assert isinstance(result, pd.Series)
            assert len(result) == len(panel)

    def test_bb_width_x_move_z20_cold_start(self):
        panel = _make_v3_panel()
        result = bb_width_x_move_z20(panel)
        assert result.iloc[:19].isna().all()

    def test_volume_x_oil_v3_uses_oil_close(self):
        panel = _make_v3_panel(n=100)
        assert "uso_close" not in panel.columns
        result = volume_x_oil_v3(panel)
        assert result is not None

    def test_tlt_ret1d_x_move_ret1d_finite(self):
        panel = _make_v3_panel(n=100)
        result = tlt_ret1d_x_move_ret1d(panel)
        warmed = result.dropna()
        assert np.isfinite(warmed).all()

    def test_lag_contracts_registered_interactions(self):
        from spy_v2.integrity import _CONTRACT_REGISTRY

        expected = [
            "volume_x_oil_v3",
            "bb_width_x_move_z20",
            "return5d_x_move_z20",
            "tlt_ret1d_x_move_ret1d",
        ]
        for name in expected:
            assert name in _CONTRACT_REGISTRY, f"LagContract not registered for {name}"
