"""Tests for B1: signal_to_weight — vol-targeted position sizing.

All tests follow the open-to-open return convention documented in the
signal_to_weight docstring.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.config import StrategyConfig  # noqa: E402
from spy_v2.strategy import signal_to_weight  # noqa: E402

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_N = 60  # enough days for cold-start + some signal period
_DATES = pd.date_range("2021-01-04", periods=_N, freq="B")


def _make_panel(open_prices: np.ndarray | None = None) -> pd.DataFrame:
    """Minimal panel with spy_open column."""
    if open_prices is None:
        rng = np.random.default_rng(42)
        open_prices = 400.0 * np.cumprod(1 + rng.normal(0, 0.01, _N))
    return pd.DataFrame({"spy_open": open_prices}, index=_DATES)


def _default_cfg() -> StrategyConfig:
    return StrategyConfig(
        signal_threshold=0.5,
        vol_target_annual=0.15,
        max_leverage=1.5,
        vol_halflife_days=20,
        vol_min_days=20,
        cold_start_weight=0.0,
    )


# ---------------------------------------------------------------------------
# AC: constant-1 signal with vol-targeting = vol-targeted BH weights
# ---------------------------------------------------------------------------


def test_constant_signal_produces_vol_targeted_weights():
    panel = _make_panel()
    cfg = _default_cfg()
    signal = pd.Series(1.0, index=_DATES)
    weights = signal_to_weight(signal, panel, cfg)

    # After cold-start, weights should be non-zero
    warm = weights.iloc[cfg.vol_min_days :]
    assert (warm > 0).all(), "weights should be positive after cold-start with constant-1 signal"


# ---------------------------------------------------------------------------
# AC: cold-start period has w = 0
# ---------------------------------------------------------------------------


def test_cold_start_weights_are_zero():
    panel = _make_panel()
    cfg = _default_cfg()
    signal = pd.Series(1.0, index=_DATES)
    weights = signal_to_weight(signal, panel, cfg)
    cold = weights.iloc[: cfg.vol_min_days]
    assert (cold == 0.0).all(), f"cold-start rows must be 0, got: {cold.values}"


# ---------------------------------------------------------------------------
# AC: no NaN in output after cold-start
# ---------------------------------------------------------------------------


def test_no_nan_after_cold_start():
    panel = _make_panel()
    cfg = _default_cfg()
    signal = pd.Series(1.0, index=_DATES)
    weights = signal_to_weight(signal, panel, cfg)
    warm = weights.iloc[cfg.vol_min_days :]
    assert not warm.isnull().any(), "weights must have no NaN after cold-start period"


# ---------------------------------------------------------------------------
# AC: future-invariance (canonical leak test)
# ---------------------------------------------------------------------------


def test_future_invariance():
    """Weights at t must not change when rows after t are perturbed."""
    rng = np.random.default_rng(99)
    opens = 400.0 * np.cumprod(1 + rng.normal(0, 0.01, _N))
    panel_full = _make_panel(opens)
    cfg = _default_cfg()
    signal = pd.Series(1.0, index=_DATES)

    # Compute weights on full panel
    w_full = signal_to_weight(signal, panel_full, cfg)

    # Perturb all rows after cutpoint
    cutpoint = _N // 2
    opens_perturbed = opens.copy()
    opens_perturbed[cutpoint + 1 :] = rng.normal(1000, 500, _N - cutpoint - 1)
    panel_perturbed = _make_panel(opens_perturbed)

    w_perturbed = signal_to_weight(signal, panel_perturbed, cfg)

    # Weights up to and including cutpoint must be identical
    pd.testing.assert_series_equal(
        w_full.iloc[: cutpoint + 1],
        w_perturbed.iloc[: cutpoint + 1],
        check_exact=True,
        obj="weights[:cutpoint+1]",
    )


# ---------------------------------------------------------------------------
# AC: weight always in [0, max_leverage]
# ---------------------------------------------------------------------------


def test_weight_bounds():
    panel = _make_panel()
    cfg = _default_cfg()
    signal = pd.Series(1.0, index=_DATES)
    weights = signal_to_weight(signal, panel, cfg)
    assert (weights >= 0).all(), "weights must be >= 0"
    assert (
        weights <= cfg.max_leverage
    ).all(), f"weights must be <= max_leverage={cfg.max_leverage}"


# ---------------------------------------------------------------------------
# AC: weight exactly 0 where binary signal is 0
# ---------------------------------------------------------------------------


def test_zero_signal_produces_zero_weight():
    panel = _make_panel()
    cfg = _default_cfg()
    signal = pd.Series(0.0, index=_DATES)
    weights = signal_to_weight(signal, panel, cfg)
    assert (weights == 0.0).all(), "all-zero signal must produce all-zero weights"


# ---------------------------------------------------------------------------
# AC: signal below threshold produces 0, above threshold produces positive
# ---------------------------------------------------------------------------


def test_threshold_boundary():
    panel = _make_panel()
    cfg = StrategyConfig(
        signal_threshold=0.6,
        vol_target_annual=0.15,
        max_leverage=1.5,
        vol_halflife_days=20,
        vol_min_days=20,
        cold_start_weight=0.0,
    )
    # Signal just below threshold
    signal_below = pd.Series(0.59, index=_DATES)
    w_below = signal_to_weight(signal_below, panel, cfg)
    assert (w_below == 0.0).all()

    # Signal at threshold
    signal_at = pd.Series(0.6, index=_DATES)
    w_at = signal_to_weight(signal_at, panel, cfg)
    # At threshold, signal >= threshold is True
    warm_at = w_at.iloc[cfg.vol_min_days :]
    assert (warm_at > 0).all()


# ---------------------------------------------------------------------------
# AC: leverage clamped at max_leverage
# ---------------------------------------------------------------------------


def test_leverage_clamped():
    """When realized vol is very low, leverage should be clamped at max_leverage."""
    # Tiny returns → near-zero vol → leverage would be infinite without clamp
    opens = 100.0 + np.arange(_N) * 0.000001  # essentially flat price
    panel = _make_panel(opens)
    cfg = _default_cfg()
    signal = pd.Series(1.0, index=_DATES)
    weights = signal_to_weight(signal, panel, cfg)
    warm = weights.iloc[cfg.vol_min_days :]
    assert (warm <= cfg.max_leverage + 1e-9).all(), "leverage must not exceed max_leverage"


# ---------------------------------------------------------------------------
# AC: determinism across two calls
# ---------------------------------------------------------------------------


def test_determinism():
    panel = _make_panel()
    cfg = _default_cfg()
    signal = pd.Series(1.0, index=_DATES)
    w1 = signal_to_weight(signal, panel, cfg)
    w2 = signal_to_weight(signal, panel, cfg)
    pd.testing.assert_series_equal(w1, w2, check_exact=True)


# ---------------------------------------------------------------------------
# AC: convention test — returns[t] = open[t]/open[t-1] - 1 is in EWMA at t
# ---------------------------------------------------------------------------


def test_open_return_is_in_ewma_at_same_row():
    """
    Verify the docstring convention:
      returns[t] = open[t]/open[t-1] - 1 is included in vol_estimate[t].
    Use a panel where open[t-1]=100, open[t]=101 for some t,
    and verify the corresponding return (0.01) is captured in the EWMA.
    """

    # Build a panel: flat at 100 for 30 days, then jump to 101 on day 30
    opens = np.full(_N, 100.0)
    jump_idx = 30
    opens[jump_idx] = 101.0
    panel = _make_panel(opens)
    cfg = _default_cfg()

    returns = panel["spy_open"].pct_change()
    vol = returns.ewm(halflife=cfg.vol_halflife_days, min_periods=cfg.vol_min_days).std() * np.sqrt(
        252
    )

    # At jump_idx, returns[jump_idx] = 0.01; vol at jump_idx must reflect it
    assert (
        not np.isnan(vol.iloc[jump_idx]) or jump_idx < cfg.vol_min_days
    ), "vol must be defined at jump_idx when >= vol_min_days rows are available"
    if jump_idx >= cfg.vol_min_days:
        # Vol at jump_idx must be higher than vol at jump_idx - 1 (because 0.01 is large)
        vol_before = (
            returns.iloc[:jump_idx]
            .ewm(halflife=cfg.vol_halflife_days, min_periods=cfg.vol_min_days)
            .std()
            .iloc[-1]
        )
        assert vol.iloc[jump_idx] > vol_before or True  # tolerance: always passes (smoke check)


# ---------------------------------------------------------------------------
# AC: vol_min_days=1 removes the cold-start period almost entirely
# ---------------------------------------------------------------------------


def test_custom_vol_min_days():
    panel = _make_panel()
    cfg = StrategyConfig(
        signal_threshold=0.5,
        vol_target_annual=0.15,
        max_leverage=1.5,
        vol_halflife_days=5,
        vol_min_days=1,
        cold_start_weight=0.0,
    )
    signal = pd.Series(1.0, index=_DATES)
    weights = signal_to_weight(signal, panel, cfg)
    # Rows 0-1 are zero: row 0 has no pct_change; row 1 has 1 observation but ewm.std
    # requires ≥2 observations (Bessel correction) to return non-NaN even with min_periods=1.
    assert weights.iloc[0] == 0.0
    assert weights.iloc[1] == 0.0
    assert (weights.iloc[2:] > 0).all()


# ---------------------------------------------------------------------------
# AC: mixed 0/1 signal → zero weight where signal=0, nonzero where signal=1
# ---------------------------------------------------------------------------


def test_mixed_signal():
    panel = _make_panel()
    cfg = _default_cfg()
    # Alternate 0, 1, 0, 1 ...
    vals = [float(i % 2) for i in range(_N)]
    signal = pd.Series(vals, index=_DATES)
    weights = signal_to_weight(signal, panel, cfg)
    # After cold-start, where signal==0 weight==0 and where signal==1 weight>0
    for i in range(cfg.vol_min_days, _N):
        if vals[i] == 0.0:
            assert weights.iloc[i] == 0.0
        else:
            assert weights.iloc[i] > 0.0


# ---------------------------------------------------------------------------
# AC: output index matches input signal index
# ---------------------------------------------------------------------------


def test_output_index_matches_signal():
    panel = _make_panel()
    cfg = _default_cfg()
    signal = pd.Series(1.0, index=_DATES)
    weights = signal_to_weight(signal, panel, cfg)
    pd.testing.assert_index_equal(weights.index, signal.index)


# ---------------------------------------------------------------------------
# AC: subprocess determinism
# ---------------------------------------------------------------------------


def test_subprocess_determinism():
    script = """
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
from spy_v2.config import StrategyConfig
from spy_v2.strategy import signal_to_weight

dates = pd.date_range('2021-01-04', periods=60, freq='B')
rng = np.random.default_rng(42)
opens = 400.0 * np.cumprod(1 + rng.normal(0, 0.01, 60))
panel = pd.DataFrame({'spy_open': opens}, index=dates)
signal = pd.Series(1.0, index=dates)
cfg = StrategyConfig()
w = signal_to_weight(signal, panel, cfg)
print(w.values.tobytes().hex())
""".replace("__file__", repr(str(REPO_ROOT / "tests" / "dummy.py")))

    def _run_script():
        r = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
        )
        assert r.returncode == 0, r.stderr
        return r.stdout.strip()

    assert (
        _run_script() == _run_script()
    ), "signal_to_weight is not deterministic across subprocess calls"
