"""Tests for C3: new V3 macro features (QQQ and oil transforms)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.features.macro import (  # noqa: E402
    oil_dist_ma10,
    oil_ret_1d,
    oil_ret_5d,
    oil_vol_10,
    oil_z20,
    qqq_dist_ma10,
    qqq_ret_1d,
    qqq_ret_5d,
    qqq_vol_10,
    qqq_z20,
)

_NEW_V3_MACRO = [
    qqq_ret_1d,
    qqq_ret_5d,
    qqq_dist_ma10,
    qqq_z20,
    qqq_vol_10,
    oil_ret_1d,
    oil_ret_5d,
    oil_dist_ma10,
    oil_z20,
    oil_vol_10,
]


def _make_v3_panel(n: int = 100, seed: int = 42) -> pd.DataFrame:
    """Minimal V3 panel with qqq_close and oil_close."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2003-01-02", periods=n)
    return pd.DataFrame(
        {
            "spy_open": 100.0 + rng.normal(0, 1, n).cumsum(),
            "spy_close": 100.0 + rng.normal(0, 1, n).cumsum(),
            "spy_volume": rng.uniform(1e6, 5e6, n),
            "vix_close": 15.0 + rng.normal(0, 1, n).cumsum().clip(-10, 40),
            "qqq_close": 80.0 + rng.normal(0, 1, n).cumsum(),
            "oil_close": 50.0 + rng.normal(0, 0.5, n).cumsum(),
            "move_close": 70.0 + rng.normal(0, 2, n).cumsum().clip(-50, 100),
            "tlt_close": 90.0 + rng.normal(0, 0.5, n).cumsum(),
        },
        index=idx,
    )


class TestNewMacroReturnsSeries:
    def test_all_return_series(self):
        panel = _make_v3_panel()
        for fn in _NEW_V3_MACRO:
            result = fn(panel)
            assert isinstance(result, pd.Series), f"{fn.__name__} must return pd.Series"
            assert len(result) == len(panel)
            assert result.index.equals(panel.index)

    def test_no_uso_close_dependency(self):
        """New macro functions must not reference uso_close."""
        import re

        macro_path = REPO_ROOT / "src" / "spy_v2" / "features" / "macro.py"
        src = macro_path.read_text()
        new_fn_names = ["qqq_ret_1d", "qqq_ret_5d", "oil_ret_1d", "oil_ret_5d"]
        for name in new_fn_names:
            # Find the function body (crude: check lines between def name and next def)
            match = re.search(rf"def {name}\(panel.*?\n(.*?)(?=\ndef |\Z)", src, re.DOTALL)
            if match:
                body = match.group(1)
                assert "uso_close" not in body, f"{name} must not use uso_close"


class TestQqqFeatures:
    def test_qqq_ret_1d_cold_start(self):
        panel = _make_v3_panel()
        result = qqq_ret_1d(panel)
        assert pd.isna(result.iloc[0]), "first row must be NaN"

    def test_qqq_ret_5d_cold_start(self):
        panel = _make_v3_panel()
        result = qqq_ret_5d(panel)
        assert result.iloc[:5].isna().all()

    def test_qqq_dist_ma10_cold_start(self):
        panel = _make_v3_panel()
        result = qqq_dist_ma10(panel)
        assert result.iloc[:9].isna().all()

    def test_qqq_z20_cold_start(self):
        panel = _make_v3_panel()
        result = qqq_z20(panel)
        assert result.iloc[:19].isna().all()

    def test_qqq_vol_10_cold_start(self):
        panel = _make_v3_panel()
        result = qqq_vol_10(panel)
        assert result.iloc[:10].isna().all()

    def test_qqq_z20_constant_is_zero(self):
        """z-score of constant series should be 0, not NaN."""
        n = 60
        panel = _make_v3_panel(n=n)
        panel = panel.copy()
        panel["qqq_close"] = 100.0  # constant
        result = qqq_z20(panel)
        warmed = result.iloc[20:]
        assert np.allclose(warmed.values, 0.0), "constant qqq z-score should be 0.0"


class TestOilFeatures:
    def test_oil_ret_1d_cold_start(self):
        panel = _make_v3_panel()
        result = oil_ret_1d(panel)
        assert pd.isna(result.iloc[0])

    def test_oil_z20_warm(self):
        panel = _make_v3_panel(n=100)
        result = oil_z20(panel)
        assert result.iloc[20:].notna().all()

    def test_oil_vol_10_non_negative(self):
        panel = _make_v3_panel(n=100)
        result = oil_vol_10(panel)
        assert (result.dropna() >= 0).all()

    def test_lag_contracts_registered(self):
        from spy_v2.integrity import _CONTRACT_REGISTRY

        expected = [
            "qqq_ret_1d",
            "qqq_ret_5d",
            "qqq_dist_ma10",
            "qqq_z20",
            "qqq_vol_10",
            "oil_ret_1d",
            "oil_ret_5d",
            "oil_dist_ma10",
            "oil_z20",
            "oil_vol_10",
        ]
        for name in expected:
            assert name in _CONTRACT_REGISTRY, f"LagContract not registered for {name}"
