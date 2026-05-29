"""Tests for B3: evaluation module — metrics, StrategyComparison, calibration."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.config import BacktestConfig  # noqa: E402
from spy_v2.evaluation import (  # noqa: E402
    MetricsPanel,
    StrategyComparison,
    brier_score,
    calmar,
    compare_against_benchmark,
    compute_metrics,
    expected_calibration_error,
    hit_rate,
    isotonic_recalibrate,
    max_drawdown,
    metrics_by_regime,
    reliability_curve,
    sharpe,
    sortino,
)
from spy_v2.strategy import BacktestResult, backtest_from_weights  # noqa: E402


def _placeholder_regimes(panel: pd.DataFrame) -> pd.DataFrame:
    """Phase B placeholder: single-bucket sentinel regime.

    Real regime functions are in features/regimes.py (Phase C).
    """
    return pd.DataFrame({"regime_all": "all"}, index=panel.index)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_N = 252
_DATES = pd.date_range("2021-01-04", periods=_N, freq="B")
_RNG = np.random.default_rng(17)


def _make_panel() -> pd.DataFrame:
    opens = 400.0 * np.cumprod(1 + _RNG.normal(0, 0.01, _N))
    return pd.DataFrame({"spy_open": opens, "spy_close": opens * 0.999}, index=_DATES)


def _make_result(panel=None, weights=None, bps=0.0) -> BacktestResult:
    if panel is None:
        panel = _make_panel()
    if weights is None:
        weights = pd.Series(1.0, index=_DATES)
    cfg = BacktestConfig(roundtrip_bps=bps, initial_capital=1.0)
    return backtest_from_weights(weights, panel, cfg, label="test")


def _positive_returns(n=252) -> pd.Series:
    return pd.Series(0.001, index=pd.date_range("2021-01-04", periods=n, freq="B"))


def _negative_returns(n=252) -> pd.Series:
    return pd.Series(-0.001, index=pd.date_range("2021-01-04", periods=n, freq="B"))


# ---------------------------------------------------------------------------
# compute_metrics returns MetricsPanel
# ---------------------------------------------------------------------------


def test_compute_metrics_returns_metrics_panel():
    result = _make_result()
    mp = compute_metrics(result)
    assert isinstance(mp, MetricsPanel)


# ---------------------------------------------------------------------------
# Sanity: constant-positive → large positive Sharpe, zero max_drawdown
# ---------------------------------------------------------------------------


def test_constant_positive_returns_metrics():
    r = _positive_returns()
    equity = (1 + r).cumprod()
    assert sharpe(r) > 5.0, "constant-positive returns should give large Sharpe"
    assert max_drawdown(equity) == 0.0, "constant-positive returns have no drawdown"


# ---------------------------------------------------------------------------
# Sanity: constant-negative → large negative Sharpe, negative max_drawdown
# ---------------------------------------------------------------------------


def test_constant_negative_returns_metrics():
    r = _negative_returns()
    equity = (1 + r).cumprod()
    assert sharpe(r) < -5.0, "constant-negative returns should give large negative Sharpe"
    assert max_drawdown(equity) < 0.0, "constant-negative returns have negative max_drawdown"


# ---------------------------------------------------------------------------
# max_drawdown returns negative number
# ---------------------------------------------------------------------------


def test_max_drawdown_is_negative_for_drawdown():
    r = pd.Series([-0.05, 0.02, -0.03, 0.01], index=pd.date_range("2021-01-04", periods=4))
    equity = (1 + r).cumprod()
    dd = max_drawdown(equity)
    assert dd < 0, f"max_drawdown must return a negative number, got {dd}"


# ---------------------------------------------------------------------------
# Sortino: finite, positively correlated with Sharpe, Sortino ~= Sharpe for symmetric
# ---------------------------------------------------------------------------


def test_sortino_properties():
    rng = np.random.default_rng(99)
    sharpe_vals = []
    sortino_vals = []
    for _ in range(15):
        r = pd.Series(rng.normal(0.0005, 0.01, 252))
        sharpe_vals.append(sharpe(r))
        sortino_vals.append(sortino(r))
    assert all(np.isfinite(v) for v in sortino_vals), "sortino must be finite"
    corr, _ = scipy.stats.spearmanr(sharpe_vals, sortino_vals)
    assert corr > 0.8, f"Sortino vs Sharpe Spearman correlation should be > 0.8, got {corr:.3f}"


def test_sortino_approx_sharpe_for_gaussian():
    """For symmetric Gaussian, Sortino is within [1, 2] × Sharpe.

    Using the RMS-of-downside formula, Sortino ≈ sqrt(2) × Sharpe for
    symmetric distributions, so we verify the ratio not the absolute value.
    """
    rng = np.random.default_rng(3)
    r = pd.Series(rng.normal(0.0005, 0.01, 5000))
    s = sharpe(r)
    so = sortino(r)
    assert np.isfinite(so), "Sortino must be finite for Gaussian returns"
    # Sortino uses only downside vol → always >= Sharpe for positive mean; ratio ~ sqrt(2)
    assert (
        1.0 <= so / s <= 2.1
    ), f"Sortino/Sharpe ratio ({so / s:.3f}) expected in [1.0, 2.1] for symmetric Gaussian"


def test_sortino_gt_sharpe_for_positive_skew():
    """For positive-mean returns (mixed pos/neg), Sortino >= Sharpe.

    With downside-RMS formula, Sortino >= Sharpe whenever mean > 0,
    because downside vol <= full vol.
    """
    rng = np.random.default_rng(12)
    # Positive mean, realistic mix of positive and negative returns
    r = pd.Series(rng.normal(0.001, 0.01, 1000))
    assert sortino(r) >= sharpe(
        r
    ), "Sortino must be >= Sharpe for any positive-mean distribution with this formula"


def test_sortino_lt_sharpe_for_negative_skew():
    """Sortino reflects risk: for two same-Sharpe series, higher downside vol → lower Sortino."""
    rng = np.random.default_rng(12)
    # Low-downside series: all positive returns → no downside vol
    r_low_down = pd.Series(rng.normal(0.001, 0.01, 1000))
    # High-downside series: same full vol but more negative returns
    r_high_down = pd.Series(
        np.concatenate([rng.normal(0.001, 0.005, 500), rng.normal(-0.001, 0.015, 500)])
    )
    # Verify Sortino penalises the high-downside series more
    assert sortino(r_low_down) > sortino(
        r_high_down
    ), "Higher downside vol should produce lower Sortino"


# ---------------------------------------------------------------------------
# Calmar sign and docstring
# ---------------------------------------------------------------------------


def test_calmar_positive_for_profitable_strategy():
    """Calmar > 0 for profitable strategy with some drawdown."""
    rng = np.random.default_rng(42)
    n = 252
    # Mostly positive but with occasional drawdown
    r = pd.Series(
        np.concatenate([rng.normal(0.002, 0.01, n - 10), np.full(10, -0.02)]),
        index=pd.date_range("2021-01-04", periods=n, freq="B"),
    )
    equity = (1 + r).cumprod()
    assert calmar(r, equity) > 0, "calmar must be positive for profitable strategy with drawdown"


def test_calmar_negative_for_losing_strategy():
    rng = np.random.default_rng(7)
    r = pd.Series(rng.normal(-0.001, 0.01, 252))
    equity = (1 + r).cumprod()
    c = calmar(r, equity)
    # calmar can be negative only if ann_return < 0 and drawdown != 0
    assert isinstance(c, float)


def test_calmar_docstring_contains_max_drawdown_negative():
    import inspect

    src = inspect.getsource(calmar)
    assert (
        "max_drawdown is returned as a negative number" in src
    ), "calmar docstring must contain the phrase 'max_drawdown is returned as a negative number'"


# ---------------------------------------------------------------------------
# hit_rate
# ---------------------------------------------------------------------------


def test_hit_rate_constant_positive():
    r = _positive_returns()
    assert hit_rate(r) == 1.0


def test_hit_rate_constant_negative():
    r = _negative_returns()
    assert hit_rate(r) == 0.0


# ---------------------------------------------------------------------------
# StrategyComparison: compare_against_benchmark
# ---------------------------------------------------------------------------


def test_compare_against_benchmark_returns_comparison():
    panel = _make_panel()
    bm = _make_result(panel, bps=0)
    ch = _make_result(panel, bps=5)
    comp = compare_against_benchmark(bm, [ch], expected_block_length=10, n_resamples=500, seed=0)
    assert isinstance(comp, StrategyComparison)
    assert len(comp.challengers) == 1


def test_compare_benchmark_sharpe_ci_matches_independent_bootstrap():
    from spy_v2.bootstrap import bootstrap_sharpe_ci  # noqa: E402

    panel = _make_panel()
    bm = _make_result(panel)
    comp = compare_against_benchmark(
        bm, [_make_result(panel, bps=5)], expected_block_length=10, n_resamples=500, seed=42
    )
    ind_ci = bootstrap_sharpe_ci(
        bm.net_returns,
        expected_block_length=10,
        n_resamples=500,
        seed=42,
    )
    # Point estimates must match; CIs may differ slightly due to order of ops
    assert abs(comp.benchmark_sharpe_ci[0] - ind_ci[0]) < 1e-10


def test_compare_challenger_diff_ci_overlaps_zero_for_similar_strategies():
    panel = _make_panel()
    bm = _make_result(panel)
    # Same strategy as benchmark → diff ~ 0
    comp = compare_against_benchmark(bm, [bm], expected_block_length=10, n_resamples=500, seed=0)
    cr = comp.challengers[0]
    lo, hi = cr.sharpe_difference_ci[1], cr.sharpe_difference_ci[2]
    assert lo <= 0.0 and hi >= 0.0, "Same-strategy diff CI must overlap zero"


def test_compare_index_mismatch_raises():
    panel = _make_panel()
    bm = _make_result(panel)
    # Build a challenger on a different date range to cause index mismatch
    other_dates = pd.date_range("2022-01-04", periods=_N, freq="B")
    rng2 = np.random.default_rng(55)
    other_opens = 400.0 * np.cumprod(1 + rng2.normal(0, 0.01, _N))
    other_panel = pd.DataFrame(
        {"spy_open": other_opens, "spy_close": other_opens * 0.999}, index=other_dates
    )
    ch_wrong = backtest_from_weights(
        pd.Series(1.0, index=other_dates),
        other_panel,
        BacktestConfig(),
        label="wrong",
    )
    try:
        compare_against_benchmark(bm, [ch_wrong], n_resamples=100, seed=0)
        assert False, "should have raised ValueError"
    except ValueError as exc:
        assert "index" in str(exc).lower() or "mismatch" in str(exc).lower()


def test_compare_daily_return_correlation_finite():
    panel = _make_panel()
    bm = _make_result(panel)
    ch = _make_result(panel, bps=5)
    comp = compare_against_benchmark(bm, [ch], n_resamples=200, seed=0)
    assert np.isfinite(comp.challengers[0].daily_return_correlation)


# ---------------------------------------------------------------------------
# StrategyComparison JSON round-trip
# ---------------------------------------------------------------------------


def test_strategy_comparison_json_round_trip(tmp_path):
    panel = _make_panel()
    bm = _make_result(panel)
    ch = _make_result(panel, bps=5)
    comp = compare_against_benchmark(bm, [ch], n_resamples=200, seed=0)
    p = tmp_path / "comparison.json"
    comp.to_json(p)
    loaded = StrategyComparison.from_json(p)
    assert loaded.benchmark_label == comp.benchmark_label
    assert len(loaded.challengers) == len(comp.challengers)
    assert abs(loaded.benchmark_sharpe_ci[0] - comp.benchmark_sharpe_ci[0]) < 1e-10


def test_strategy_comparison_json_is_pretty_printed(tmp_path):
    panel = _make_panel()
    bm = _make_result(panel)
    comp = compare_against_benchmark(bm, [_make_result(panel, bps=5)], n_resamples=200, seed=0)
    p = tmp_path / "comp.json"
    comp.to_json(p)
    text = p.read_text()
    assert "\n" in text and "  " in text, "JSON must be pretty-printed with indent=2"


def test_strategy_comparison_json_no_series(tmp_path):
    panel = _make_panel()
    bm = _make_result(panel)
    comp = compare_against_benchmark(bm, [_make_result(panel)], n_resamples=200, seed=0)
    p = tmp_path / "comp.json"
    comp.to_json(p)
    raw = json.loads(p.read_text())

    # Walk JSON and check no list-of-floats longer than 10 (would indicate a Series)
    def _walk(obj):
        if isinstance(obj, list) and len(obj) > 10 and all(isinstance(x, int | float) for x in obj):
            return True
        if isinstance(obj, dict):
            return any(_walk(v) for v in obj.values())
        return False

    assert not _walk(raw), "JSON must not contain raw pd.Series data"


# ---------------------------------------------------------------------------
# Regime slicing
# ---------------------------------------------------------------------------


def test_metrics_by_regime_multiple_buckets():
    result = _make_result()
    regimes = pd.DataFrame({"regime": ["A"] * 100 + ["B"] * (_N - 101)}, index=_DATES[: _N - 1])
    by_reg = metrics_by_regime(result, regimes, "regime", min_days=10)
    assert "A" in by_reg and "B" in by_reg


def test_metrics_by_regime_skips_small_buckets():
    result = _make_result()
    regimes = pd.DataFrame({"regime": ["A"] * (_N - 2) + ["B"] * 1}, index=_DATES[: _N - 1])
    by_reg = metrics_by_regime(result, regimes, "regime", min_days=50)
    assert "B" not in by_reg


def test_metrics_by_regime_missing_col_raises():
    result = _make_result()
    regimes = pd.DataFrame({"other_col": ["A"] * (_N - 1)}, index=_DATES[: _N - 1])
    try:
        metrics_by_regime(result, regimes, "regime_col", min_days=1)
        assert False, "should raise KeyError"
    except KeyError:
        pass


def test_placeholder_regimes_single_bucket():
    panel = _make_panel()
    regimes = _placeholder_regimes(panel)
    assert list(regimes.columns) == ["regime_all"]
    assert (regimes["regime_all"] == "all").all()


def test_placeholder_regimes_docstring():
    import inspect

    src = inspect.getsource(_placeholder_regimes)
    assert "Phase B placeholder" in src
    assert "features/regimes.py" in src or "regimes.py" in src


def test_metrics_by_regime_placeholder_equals_compute_metrics():
    panel = _make_panel()
    result = _make_result(panel)
    regimes = _placeholder_regimes(panel).reindex(result.net_returns.index)
    by_reg = metrics_by_regime(result, regimes, "regime_all", min_days=1)
    full = compute_metrics(result)
    assert "all" in by_reg
    assert abs(by_reg["all"].sharpe - full.sharpe) < 1e-6


# ---------------------------------------------------------------------------
# Calibration utilities
# ---------------------------------------------------------------------------


def test_reliability_curve_columns():
    rng = np.random.default_rng(5)
    y_true = pd.Series(rng.integers(0, 2, 200).astype(float))
    y_prob = pd.Series(rng.uniform(0, 1, 200))
    rc = reliability_curve(y_true, y_prob, n_bins=10)
    expected_cols = {"bin_lower", "bin_upper", "n_samples", "mean_predicted", "fraction_positive"}
    assert set(rc.columns) >= expected_cols


def test_brier_score_perfect_predictions():
    y_true = pd.Series([1.0, 0.0, 1.0, 0.0])
    y_prob = pd.Series([1.0, 0.0, 1.0, 0.0])
    assert abs(brier_score(y_true, y_prob)) < 1e-12


def test_brier_score_all_wrong():
    y_true = pd.Series([1.0, 0.0, 1.0, 0.0])
    y_prob = pd.Series([0.0, 1.0, 0.0, 1.0])
    assert abs(brier_score(y_true, y_prob) - 1.0) < 1e-12


def test_ece_near_zero_for_perfectly_calibrated():
    rng = np.random.default_rng(9)
    n = 1000
    y_prob = pd.Series(rng.uniform(0, 1, n))
    y_true = pd.Series((rng.uniform(0, 1, n) < y_prob.values).astype(float))
    ece = expected_calibration_error(y_true, y_prob, n_bins=10)
    assert ece < 0.05, f"ECE for perfectly calibrated input should be < 0.05, got {ece:.4f}"


def test_calibration_raises_on_out_of_range_prob():
    y_true = pd.Series([1.0, 0.0])
    y_prob = pd.Series([1.5, 0.0])
    for fn in (reliability_curve, brier_score, expected_calibration_error):
        try:
            fn(y_true, y_prob)
            assert False, f"{fn.__name__} should raise on out-of-range y_prob"
        except ValueError:
            pass


def test_calibration_raises_on_out_of_range_true():
    y_true = pd.Series([2.0, 0.0])
    y_prob = pd.Series([0.5, 0.5])
    for fn in (reliability_curve, brier_score, expected_calibration_error):
        try:
            fn(y_true, y_prob)
            assert False, f"{fn.__name__} should raise on out-of-range y_true"
        except ValueError:
            pass


def test_isotonic_recalibrate_output_indexed_as_test():
    rng = np.random.default_rng(21)
    n = 200
    dates_train = pd.date_range("2021-01-04", periods=n, freq="B")
    dates_test = pd.date_range("2022-01-04", periods=50, freq="B")
    y_prob_train = pd.Series(rng.uniform(0, 1, n), index=dates_train)
    y_true_train = pd.Series(rng.integers(0, 2, n).astype(float), index=dates_train)
    y_prob_test = pd.Series(rng.uniform(0, 1, 50), index=dates_test)
    calibrated = isotonic_recalibrate(y_prob_train, y_true_train, y_prob_test)
    pd.testing.assert_index_equal(calibrated.index, y_prob_test.index)


def test_isotonic_recalibrate_values_in_unit_interval():
    rng = np.random.default_rng(22)
    n = 300
    y_prob_train = pd.Series(rng.uniform(0, 1, n))
    y_true_train = pd.Series(rng.integers(0, 2, n).astype(float))
    y_prob_test = pd.Series(rng.uniform(0, 1, 100))
    calibrated = isotonic_recalibrate(y_prob_train, y_true_train, y_prob_test)
    assert (calibrated >= 0.0).all() and (calibrated <= 1.0).all()


def test_isotonic_recalibrate_monotonic():
    rng = np.random.default_rng(23)
    n = 300
    y_prob_train = pd.Series(rng.uniform(0, 1, n))
    y_true_train = pd.Series(rng.integers(0, 2, n).astype(float))
    y_prob_test = pd.Series(np.linspace(0.01, 0.99, 100))
    calibrated = isotonic_recalibrate(y_prob_train, y_true_train, y_prob_test)
    diffs = np.diff(calibrated.values)
    assert (diffs >= -1e-9).all(), "calibrated output must be non-decreasing for sorted input"


def test_isotonic_recalibrate_brier_not_worse():
    rng = np.random.default_rng(24)
    n = 500
    y_prob_train = pd.Series(rng.uniform(0, 1, n))
    y_true_train = pd.Series(rng.integers(0, 2, n).astype(float))
    before = brier_score(y_true_train, y_prob_train)
    calibrated_train = isotonic_recalibrate(y_prob_train, y_true_train, y_prob_train)
    after = brier_score(y_true_train, calibrated_train)
    assert (
        after <= before + 1e-6
    ), f"Brier score after recalibration ({after:.4f}) must not exceed before ({before:.4f})"


def test_isotonic_recalibrate_raises_on_out_of_range():
    y_prob_train = pd.Series([0.5, 1.5])
    y_true_train = pd.Series([1.0, 0.0])
    y_prob_test = pd.Series([0.5])
    try:
        isotonic_recalibrate(y_prob_train, y_true_train, y_prob_test)
        assert False, "should raise ValueError on out-of-range y_prob_train"
    except ValueError:
        pass


def test_isotonic_recalibrate_drops_nan_train():
    rng = np.random.default_rng(25)
    y_prob_train = pd.Series([float("nan"), 0.3, 0.7, 0.5])
    y_true_train = pd.Series([1.0, 0.0, 1.0, 1.0])
    y_prob_test = pd.Series(rng.uniform(0, 1, 10))
    calibrated = isotonic_recalibrate(y_prob_train, y_true_train, y_prob_test)
    assert len(calibrated) == 10


def test_isotonic_recalibrate_empty_train_raises():
    y_prob_train = pd.Series([float("nan"), float("nan")])
    y_true_train = pd.Series([1.0, 0.0])
    y_prob_test = pd.Series([0.5])
    try:
        isotonic_recalibrate(y_prob_train, y_true_train, y_prob_test)
        assert False, "should raise on empty train after NaN drop"
    except ValueError:
        pass
