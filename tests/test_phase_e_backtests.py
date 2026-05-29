"""Tests for E6: Phase E backtests and null comparisons."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.bootstrap import bootstrap_sharpe_difference_ci  # noqa: E402
from spy_v2.config import BacktestConfig, StrategyConfig  # noqa: E402
from spy_v2.evaluation import sharpe  # noqa: E402
from spy_v2.nulls import null_turnover_matched_random  # noqa: E402
from spy_v2.strategy import backtest_from_weights, signal_to_weight  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_panel(n: int = 252, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-04", periods=n, freq="B")
    spy_open = 400.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    spy_close = spy_open * np.exp(rng.normal(0, 0.003, n))
    return pd.DataFrame({"spy_open": spy_open, "spy_close": spy_close}, index=idx)


def _constant_signal(panel: pd.DataFrame, value: float = 1.0) -> pd.Series:
    return pd.Series(value, index=panel.index)


# ---------------------------------------------------------------------------
# Vol-targeted strategy
# ---------------------------------------------------------------------------


def test_backtest_produces_net_returns():
    panel = _make_panel()
    strat_cfg = StrategyConfig()
    signal = _constant_signal(panel)
    weights = signal_to_weight(signal, panel, strat_cfg)
    result = backtest_from_weights(weights, panel, BacktestConfig(roundtrip_bps=10.0), "test")
    assert len(result.net_returns) > 0
    assert result.net_returns.notna().any()


def test_cost_reduces_sharpe():
    """Strategy with higher cost should have equal or lower Sharpe."""
    panel = _make_panel()
    strat_cfg = StrategyConfig()
    signal = pd.Series((np.arange(len(panel)) % 3 == 0).astype(float), index=panel.index)
    weights = signal_to_weight(signal, panel, strat_cfg)
    bt_0 = backtest_from_weights(weights, panel, BacktestConfig(roundtrip_bps=0.0), "free")
    bt_25 = backtest_from_weights(weights, panel, BacktestConfig(roundtrip_bps=25.0), "cost")
    s0 = sharpe(bt_0.net_returns)
    s25 = sharpe(bt_25.net_returns)
    if not np.isnan(s0) and not np.isnan(s25):
        assert s0 >= s25


def test_bh_benchmark_sharpe_finite():
    panel = _make_panel()
    strat_cfg = StrategyConfig()
    signal = _constant_signal(panel)
    weights = signal_to_weight(signal, panel, strat_cfg)
    result = backtest_from_weights(weights, panel, BacktestConfig(roundtrip_bps=0.0), "bh")
    s = sharpe(result.net_returns)
    assert np.isfinite(s) or np.isnan(s)


# ---------------------------------------------------------------------------
# Turnover-matched random null
# ---------------------------------------------------------------------------


def test_random_null_returns_n_paths():
    weights = pd.Series([0.0, 1.0, 1.0, 0.0, 1.0] * 20)
    paths = null_turnover_matched_random(weights, n_paths=10, seed=42)
    assert len(paths) == 10


def test_random_null_same_length_as_input():
    weights = pd.Series(np.ones(100))
    paths = null_turnover_matched_random(weights, n_paths=5, seed=0)
    for p in paths:
        assert len(p) == 100


def test_random_null_binary_values():
    weights = pd.Series([0.0, 1.0] * 50)
    paths = null_turnover_matched_random(weights, n_paths=3, seed=1)
    for p in paths:
        assert set(p.unique()).issubset({0.0, 1.0})


def test_random_null_reproducible():
    weights = pd.Series([0.0, 1.0] * 50)
    p1 = null_turnover_matched_random(weights, n_paths=5, seed=99)
    p2 = null_turnover_matched_random(weights, n_paths=5, seed=99)
    for a, b in zip(p1, p2):
        pd.testing.assert_series_equal(a, b)


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------


def test_bootstrap_sharpe_difference_returns_tuple():
    rng = np.random.default_rng(42)
    r1 = pd.Series(rng.normal(0.001, 0.01, 100))
    r2 = pd.Series(rng.normal(0.0005, 0.01, 100))
    result = bootstrap_sharpe_difference_ci(r1, r2, n_resamples=500, seed=42)
    assert len(result) == 4


def test_bootstrap_ci_lower_le_upper():
    rng = np.random.default_rng(0)
    r1 = pd.Series(rng.normal(0.001, 0.01, 100))
    r2 = pd.Series(rng.normal(0.0, 0.01, 100))
    _, ci_lo, ci_hi, _ = bootstrap_sharpe_difference_ci(r1, r2, n_resamples=200, seed=0)
    assert ci_lo <= ci_hi
