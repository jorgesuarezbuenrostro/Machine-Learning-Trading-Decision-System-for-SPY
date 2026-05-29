"""Smoke tests for pipeline_v3.build_feature_panel_v3."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def _make_v3_panel(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2003-01-02", periods=n)
    prices = 100.0 * (1 + rng.normal(0, 0.01, n)).cumprod()
    return pd.DataFrame(
        {
            "spy_open": prices * (1 + rng.uniform(-0.002, 0.002, n)),
            "spy_close": prices,
            "spy_volume": rng.uniform(1e6, 5e6, n),
            "vix_close": (15.0 + rng.normal(0, 0.5, n).cumsum()).clip(5, 80),
            "qqq_close": 80.0 * (1 + rng.normal(0, 0.01, n)).cumprod(),
            "oil_close": (50.0 + rng.normal(0, 0.3, n).cumsum()).clip(10, 200),
            "move_close": (70.0 + rng.normal(0, 1, n).cumsum()).clip(20, 300),
            "tlt_close": 90.0 * (1 + rng.normal(0, 0.005, n)).cumprod(),
        },
        index=idx,
    )


@pytest.fixture
def v3_config_dir(tmp_path):
    """Minimal v3 config directory for tests."""
    cfg_dir = tmp_path / "v3"
    cfg_dir.mkdir()
    (cfg_dir / "data.yaml").write_text(
        'window_start: "2003-01-02"\nwindow_end: "2010-12-31"\n'
        'holdout_start: "2008-01-02"\nsymbols:\n  spy: SPY\n'
        "frequency: B\nfred_series: [DGS10]\nallow_yfinance_move: true\n"
    )
    (cfg_dir / "splits.yaml").write_text(
        "min_train_days: 252\ntest_fold_days: 63\nembargo_days: 10\nrefit_frequency: M\n"
    )
    (cfg_dir / "costs.yaml").write_text("roundtrip_bps_sweep:\n  - 0\n  - 10\n")
    (cfg_dir / "strategy.yaml").write_text(
        "vol_target_annual: 0.15\nmax_leverage: 1.5\nvol_halflife_days: 20\nvol_min_days: 20\ncold_start_weight: 0.0\n"
    )
    (cfg_dir / "regimes.yaml").write_text(
        "crisis_regime:\n  dd_threshold: -0.20\n  pre_window_peak_lookup:\n"
        "    value: 153.0\nvix_tercile:\n  cold_start_days: 60\n"
        "high_vix_flag:\n  threshold_z: 1.0\n  cold_start_days: 60\n"
        "oil_spike_flag:\n  threshold_5d: 0.05\nmove_stress_flag:\n  threshold_z: 1.0\n"
        "spy_trend:\n  ma_window: 200\n  slope_window: 20\n  cold_start_days: 220\n"
    )
    (cfg_dir / "feature_overrides.yaml").write_text("overrides: {}\n")
    return cfg_dir


@pytest.fixture
def v3_config(v3_config_dir):
    from spy_v2.config import load_config

    return load_config(v3_config_dir)


class TestBuildFeaturePanelV3:
    def test_returns_dataframe(self, v3_config, v3_config_dir):
        from spy_v2.pipeline_v3 import build_feature_panel_v3

        panel = _make_v3_panel(n=400)
        holdout_ts = pd.Timestamp(v3_config.data.holdout_start)
        train_panel = panel[panel.index < holdout_ts]
        result = build_feature_panel_v3(train_panel, v3_config, config_dir=v3_config_dir)
        assert isinstance(result, pd.DataFrame)

    def test_target_column_present(self, v3_config, v3_config_dir):
        from spy_v2.pipeline_v3 import build_feature_panel_v3

        panel = _make_v3_panel(n=400)
        holdout_ts = pd.Timestamp(v3_config.data.holdout_start)
        train_panel = panel[panel.index < holdout_ts]
        result = build_feature_panel_v3(train_panel, v3_config, config_dir=v3_config_dir)
        assert "target" in result.columns

    def test_no_uso_close_features(self, v3_config, v3_config_dir):
        from spy_v2.pipeline_v3 import build_feature_panel_v3

        panel = _make_v3_panel(n=400)
        holdout_ts = pd.Timestamp(v3_config.data.holdout_start)
        train_panel = panel[panel.index < holdout_ts]
        result = build_feature_panel_v3(train_panel, v3_config, config_dir=v3_config_dir)
        uso_cols = [c for c in result.columns if c.startswith("uso_")]
        assert uso_cols == [], f"V3 feature panel must not contain uso_ columns: {uso_cols}"

    def test_raises_on_v2_panel(self, v3_config, v3_config_dir):
        from spy_v2.pipeline_v3 import build_feature_panel_v3

        v2_panel = pd.DataFrame(
            {
                "spy_open": np.ones(300) * 100,
                "spy_close": np.ones(300) * 100,
                "spy_volume": np.ones(300) * 2e6,
                "vix_close": np.ones(300) * 15,
                "uso_close": np.ones(300) * 20,
                "move_close": np.ones(300) * 70,
                "tlt_close": np.ones(300) * 90,
            },
            index=pd.bdate_range("2003-01-02", periods=300),
        )
        with pytest.raises(ValueError, match="missing required columns"):
            build_feature_panel_v3(v2_panel, v3_config, config_dir=v3_config_dir)

    def test_holdout_rows_excluded(self, v3_config, v3_config_dir):
        from spy_v2.pipeline_v3 import build_feature_panel_v3

        panel = _make_v3_panel(n=400)
        result = build_feature_panel_v3(panel, v3_config, config_dir=v3_config_dir)
        holdout_ts = pd.Timestamp(v3_config.data.holdout_start)
        assert all(d < holdout_ts for d in result.index)
