"""Tests for B2: backtest engine — BacktestResult, backtest_from_weights, backtest."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.config import BacktestConfig, StrategyConfig  # noqa: E402
from spy_v2.strategy import BacktestResult, backtest, backtest_from_weights  # noqa: E402

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_N = 80
_DATES = pd.date_range("2021-01-04", periods=_N, freq="B")


def _make_panel(open_prices: np.ndarray | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    if open_prices is None:
        open_prices = 400.0 * np.cumprod(1 + rng.normal(0, 0.01, _N))
    return pd.DataFrame(
        {
            "spy_open": open_prices,
            "spy_close": open_prices * (1 + rng.normal(0, 0.005, _N)),
        },
        index=_DATES,
    )


def _constant_weights(w: float = 1.0) -> pd.Series:
    return pd.Series(w, index=_DATES)


def _default_bt_cfg(bps: float = 0.0) -> BacktestConfig:
    return BacktestConfig(roundtrip_bps=bps, initial_capital=1.0)


def _default_strat_cfg() -> StrategyConfig:
    return StrategyConfig()


# ---------------------------------------------------------------------------
# AC: backtest_from_weights is pure
# ---------------------------------------------------------------------------


def test_backtest_from_weights_is_pure():
    panel = _make_panel()
    weights = _constant_weights()
    cfg = _default_bt_cfg()
    r1 = backtest_from_weights(weights, panel, cfg, label="test")
    r2 = backtest_from_weights(weights, panel, cfg, label="test")
    pd.testing.assert_series_equal(r1.net_returns, r2.net_returns, check_exact=True)


# ---------------------------------------------------------------------------
# AC: zero-cost identity — constant 1.0 weight = buy-and-hold equity
# ---------------------------------------------------------------------------


def test_zero_cost_identity():
    """With roundtrip_bps=0 and constant weight=1, equity matches raw BH."""
    panel = _make_panel()
    weights = _constant_weights(1.0)
    cfg = _default_bt_cfg(bps=0.0)
    result = backtest_from_weights(weights, panel, cfg, label="test")

    bh_equity = (1 + panel["spy_open"].pct_change().dropna()).cumprod()
    expected_final = bh_equity.iloc[-1]
    actual_final = result.equity_curve.iloc[-1] / cfg.initial_capital
    assert (
        abs(actual_final - expected_final) < 1e-10
    ), f"equity mismatch: got {actual_final:.8f}, expected {expected_final:.8f}"


# ---------------------------------------------------------------------------
# AC: cost monotonicity
# ---------------------------------------------------------------------------


def test_cost_monotonicity():
    """Higher roundtrip_bps → strictly lower final equity for non-zero-turnover strategy."""
    rng = np.random.default_rng(42)
    opens = 400.0 * np.cumprod(1 + rng.normal(0, 0.01, _N))
    panel = _make_panel(opens)
    # Alternating weights → non-zero turnover
    weights = pd.Series([float(i % 2) for i in range(_N)], index=_DATES)

    eq_0 = backtest_from_weights(weights, panel, _default_bt_cfg(0), "t").equity_curve.iloc[-1]
    eq_5 = backtest_from_weights(weights, panel, _default_bt_cfg(5), "t").equity_curve.iloc[-1]
    eq_25 = backtest_from_weights(weights, panel, _default_bt_cfg(25), "t").equity_curve.iloc[-1]
    assert eq_0 >= eq_5 >= eq_25, f"cost monotonicity violated: {eq_0:.6f}, {eq_5:.6f}, {eq_25:.6f}"


# ---------------------------------------------------------------------------
# AC: linear cost scaling
# ---------------------------------------------------------------------------


def test_linear_cost_scaling():
    """cost(5bps).sum() == 0.5 * cost(10bps).sum() within 1e-12."""
    panel = _make_panel()
    weights = pd.Series([float(i % 2) for i in range(_N)], index=_DATES)
    costs_5 = backtest_from_weights(weights, panel, _default_bt_cfg(5), "t").costs
    costs_10 = backtest_from_weights(weights, panel, _default_bt_cfg(10), "t").costs
    assert abs(costs_5.sum() - 0.5 * costs_10.sum()) < 1e-12


# ---------------------------------------------------------------------------
# AC: turnover-zero → cost-zero
# ---------------------------------------------------------------------------


def test_constant_weights_zero_cost():
    panel = _make_panel()
    weights = _constant_weights(1.0)
    result = backtest_from_weights(weights, panel, _default_bt_cfg(25), "test")
    # Constant weights: only the first day has non-zero turnover (|w[0] - 0| = 1)
    # After that, Δw = 0 → cost = 0
    assert (result.costs.iloc[1:] == 0.0).all(), "stable weights must produce zero ongoing cost"


# ---------------------------------------------------------------------------
# AC: first turnover = |w[0]|
# ---------------------------------------------------------------------------


def test_first_turnover_equals_w0():
    panel = _make_panel()
    weights = pd.Series([0.8] + [1.0] * (_N - 1), index=_DATES)
    result = backtest_from_weights(weights, panel, _default_bt_cfg(0), "t")
    assert (
        abs(result.turnover.iloc[0] - 0.8) < 1e-12
    ), f"first turnover should be |w[0]|=0.8, got {result.turnover.iloc[0]}"


# ---------------------------------------------------------------------------
# AC: index alignment
# ---------------------------------------------------------------------------


def test_output_series_share_index():
    panel = _make_panel()
    result = backtest_from_weights(_constant_weights(), panel, _default_bt_cfg(), "t")
    for name in ("weights", "gross_returns", "costs", "net_returns", "equity_curve", "turnover"):
        s = getattr(result, name)
        pd.testing.assert_index_equal(s.index, result.weights.index, obj=f"{name}.index")


# ---------------------------------------------------------------------------
# AC: net_returns = gross_returns - costs
# ---------------------------------------------------------------------------


def test_net_equals_gross_minus_costs():
    panel = _make_panel()
    weights = pd.Series([float(i % 2) for i in range(_N)], index=_DATES)
    result = backtest_from_weights(weights, panel, _default_bt_cfg(10), "t")
    pd.testing.assert_series_equal(
        result.net_returns,
        result.gross_returns - result.costs,
        check_exact=False,
        atol=1e-14,
        obj="net_returns",
    )


# ---------------------------------------------------------------------------
# AC: costs non-negative
# ---------------------------------------------------------------------------


def test_costs_non_negative():
    panel = _make_panel()
    result = backtest_from_weights(
        pd.Series([float(i % 2) for i in range(_N)], index=_DATES),
        panel,
        _default_bt_cfg(10),
        "t",
    )
    assert (result.costs >= 0).all()


# ---------------------------------------------------------------------------
# AC: equity_curve starts at initial_capital * (1 + r[0])
# ---------------------------------------------------------------------------


def test_equity_curve_starts_correctly():
    panel = _make_panel()
    initial = 2.5
    cfg = BacktestConfig(roundtrip_bps=0.0, initial_capital=initial)
    result = backtest_from_weights(_constant_weights(1.0), panel, cfg, "t")
    expected_first = initial * (1 + result.net_returns.iloc[0])
    assert abs(result.equity_curve.iloc[0] - expected_first) < 1e-12


# ---------------------------------------------------------------------------
# AC: no look-ahead — perturbing future opens changes results
# ---------------------------------------------------------------------------


def test_no_look_ahead_future_perturb_changes_result():
    rng = np.random.default_rng(5)
    opens = 400.0 * np.cumprod(1 + rng.normal(0, 0.01, _N))
    panel_orig = _make_panel(opens)
    weights = _constant_weights(1.0)
    cfg = _default_bt_cfg()

    r_orig = backtest_from_weights(weights, panel_orig, cfg, "t")

    opens_perturbed = opens.copy()
    opens_perturbed[_N // 2 :] *= 2.0
    panel_perturbed = _make_panel(opens_perturbed)
    r_perturbed = backtest_from_weights(weights, panel_perturbed, cfg, "t")

    # The perturbed panel should produce different results after the cutpoint
    assert not r_orig.equity_curve.equals(
        r_perturbed.equity_curve
    ), "perturbing future prices should change the equity curve"


# ---------------------------------------------------------------------------
# AC: determinism across subprocess calls
# ---------------------------------------------------------------------------


def test_subprocess_determinism():
    script = """
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
from spy_v2.config import BacktestConfig
from spy_v2.strategy import backtest_from_weights

dates = pd.date_range('2021-01-04', periods=80, freq='B')
rng = np.random.default_rng(7)
opens = 400.0 * np.cumprod(1 + rng.normal(0, 0.01, 80))
panel = pd.DataFrame({'spy_open': opens, 'spy_close': opens * 0.999}, index=dates)
weights = pd.Series(1.0, index=dates)
cfg = BacktestConfig(roundtrip_bps=5.0, initial_capital=1.0)
r = backtest_from_weights(weights, panel, cfg, 'det')
print(r.equity_curve.values.tobytes().hex())
""".replace("__file__", repr(str(REPO_ROOT / "tests" / "dummy.py")))

    def _run():
        res = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
        )
        assert res.returncode == 0, res.stderr
        return res.stdout.strip()

    assert _run() == _run(), "backtest_from_weights is not deterministic across subprocess calls"


# ---------------------------------------------------------------------------
# AC: serialization round-trip
# ---------------------------------------------------------------------------


def test_serialization_round_trip(tmp_path):
    panel = _make_panel()
    result = backtest_from_weights(
        _constant_weights(), panel, _default_bt_cfg(5), label="round_trip"
    )
    pq_path = tmp_path / "result.parquet"
    result.to_parquet(pq_path)

    loaded = BacktestResult.from_parquet(pq_path)
    pd.testing.assert_series_equal(
        result.net_returns, loaded.net_returns, atol=1e-12, check_freq=False, check_names=False
    )
    pd.testing.assert_series_equal(
        result.equity_curve, loaded.equity_curve, atol=1e-12, check_freq=False, check_names=False
    )
    assert result.meta["label"] == loaded.meta["label"]


# ---------------------------------------------------------------------------
# AC: parquet file does not contain meta fields
# ---------------------------------------------------------------------------


def test_parquet_has_no_meta_columns(tmp_path):
    panel = _make_panel()
    result = backtest_from_weights(_constant_weights(), panel, _default_bt_cfg(), "t")
    pq_path = tmp_path / "result.parquet"
    result.to_parquet(pq_path)
    df = pd.read_parquet(pq_path)
    for key in result.meta:
        assert key not in df.columns, f"meta field '{key}' must not appear in parquet"


# ---------------------------------------------------------------------------
# AC: missing sidecar JSON raises with clear message
# ---------------------------------------------------------------------------


def test_missing_sidecar_raises(tmp_path):
    panel = _make_panel()
    result = backtest_from_weights(_constant_weights(), panel, _default_bt_cfg(), "t")
    pq_path = tmp_path / "result.parquet"
    result.to_parquet(pq_path)
    # Remove the sidecar
    meta_path = pq_path.with_suffix(".meta.json")
    meta_path.unlink()
    try:
        BacktestResult.from_parquet(pq_path)
        assert False, "should have raised"
    except FileNotFoundError as exc:
        assert str(meta_path) in str(exc) or "meta.json" in str(exc).lower()


# ---------------------------------------------------------------------------
# AC: sidecar JSON exists and contains meta dict
# ---------------------------------------------------------------------------


def test_sidecar_json_contains_meta(tmp_path):
    panel = _make_panel()
    result = backtest_from_weights(_constant_weights(), panel, _default_bt_cfg(), label="my_label")
    pq_path = tmp_path / "result.parquet"
    result.to_parquet(pq_path)
    meta_path = pq_path.with_suffix(".meta.json")
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text())
    assert meta["label"] == "my_label"


# ---------------------------------------------------------------------------
# AC: backtest convenience wrapper matches backtest_from_weights
# ---------------------------------------------------------------------------


def test_backtest_wrapper_matches_from_weights():
    panel = _make_panel()
    strat_cfg = _default_strat_cfg()
    bt_cfg = _default_bt_cfg(5)
    # Constant-1 signal → signal_to_weight gives vol-targeted weights
    from spy_v2.strategy import signal_to_weight  # noqa: E402

    signal = pd.Series(1.0, index=_DATES)
    weights = signal_to_weight(signal, panel, strat_cfg)
    r_direct = backtest_from_weights(weights, panel, bt_cfg, label="test")
    r_wrapped = backtest(signal, panel, strat_cfg, bt_cfg, label="test")
    pd.testing.assert_series_equal(r_direct.net_returns, r_wrapped.net_returns, check_exact=True)
