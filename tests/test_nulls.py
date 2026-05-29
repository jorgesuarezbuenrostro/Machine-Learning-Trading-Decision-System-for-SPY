"""Tests for B4: null model signal generators."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.config import StrategyConfig  # noqa: E402
from spy_v2.nulls import (  # noqa: E402
    null_buy_and_hold,
    null_persistence,
    null_turnover_matched_random,
    null_vol_targeted_buy_and_hold,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_N = 120
_DATES = pd.date_range("2021-01-04", periods=_N, freq="B")


def _make_panel(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    opens = 400.0 * np.cumprod(1 + rng.normal(0, 0.01, _N))
    closes = opens * (1 + rng.normal(0, 0.005, _N))
    return pd.DataFrame({"spy_open": opens, "spy_close": closes}, index=_DATES)


def _make_weights(seed: int = 42) -> pd.Series:
    """Alternating 0/1 weights — non-degenerate for transition-matrix tests."""
    rng = np.random.default_rng(seed)
    vals = rng.integers(0, 2, size=_N).astype(float)
    return pd.Series(vals, index=_DATES)


# ---------------------------------------------------------------------------
# AC: null_buy_and_hold returns all-1.0 series aligned to panel index
# ---------------------------------------------------------------------------


def test_null_buy_and_hold_all_ones():
    panel = _make_panel()
    sig = null_buy_and_hold(panel)
    assert (sig == 1.0).all(), "null_buy_and_hold must return all 1.0"


def test_null_buy_and_hold_index_matches_panel():
    panel = _make_panel()
    sig = null_buy_and_hold(panel)
    pd.testing.assert_index_equal(sig.index, panel.index)


# ---------------------------------------------------------------------------
# AC: null_vol_targeted_buy_and_hold returns all-1.0 aligned to panel index
# ---------------------------------------------------------------------------


def test_null_vol_targeted_bh_all_ones():
    panel = _make_panel()
    cfg = StrategyConfig()
    sig = null_vol_targeted_buy_and_hold(panel, cfg)
    assert (sig == 1.0).all(), "null_vol_targeted_buy_and_hold must return all 1.0"


def test_null_vol_targeted_bh_index_matches_panel():
    panel = _make_panel()
    cfg = StrategyConfig()
    sig = null_vol_targeted_buy_and_hold(panel, cfg)
    pd.testing.assert_index_equal(sig.index, panel.index)


# ---------------------------------------------------------------------------
# AC: null_persistence no NaN after warmup, binary output
# ---------------------------------------------------------------------------


def test_null_persistence_no_nan_after_warmup():
    panel = _make_panel()
    lookback = 5
    sig = null_persistence(panel, lookback_days=lookback)
    warmup = lookback + 1
    assert (
        sig.iloc[warmup:].notna().all()
    ), f"null_persistence must have no NaN after first {warmup} rows"


def test_null_persistence_binary_output():
    panel = _make_panel()
    sig = null_persistence(panel)
    valid = sig.dropna()
    assert set(valid.unique()).issubset({0.0, 1.0}), "null_persistence output values must be 0 or 1"


# ---------------------------------------------------------------------------
# AC: null_persistence future-invariance
# ---------------------------------------------------------------------------


def test_null_persistence_future_invariance():
    panel = _make_panel()
    t = _N // 2

    sig_full = null_persistence(panel)

    # Perturb panel at rows strictly after t
    panel_perturbed = panel.copy()
    panel_perturbed.iloc[t + 1 :] = panel_perturbed.iloc[t + 1 :] * 999.0
    sig_perturbed = null_persistence(panel_perturbed)

    pd.testing.assert_series_equal(
        sig_full.iloc[: t + 1],
        sig_perturbed.iloc[: t + 1],
        check_exact=True,
        obj="null_persistence future-invariance",
    )


# ---------------------------------------------------------------------------
# AC: null_turnover_matched_random returns n_paths series of correct length
# ---------------------------------------------------------------------------


def test_null_turnover_matched_random_returns_n_paths():
    weights = _make_weights()
    paths = null_turnover_matched_random(weights, n_paths=100, seed=0)
    assert len(paths) == 100, f"expected 100 paths, got {len(paths)}"
    for i, p in enumerate(paths):
        assert len(p) == len(weights), f"path {i} has length {len(p)}, expected {len(weights)}"


# ---------------------------------------------------------------------------
# AC: turnover-match property — within ±10% of empirical transition rate
# ---------------------------------------------------------------------------


def test_null_turnover_matched_random_turnover_match():
    weights = _make_weights()
    binary = (weights > 0.01).astype(float)
    transitions = (binary.diff().abs().iloc[1:] > 0).mean()

    paths = null_turnover_matched_random(weights, n_paths=200, seed=1)
    path_transitions = []
    for p in paths:
        b = (p > 0.01).astype(float)
        path_transitions.append((b.diff().abs().iloc[1:] > 0).mean())

    mean_path_transition = float(np.mean(path_transitions))
    tolerance = max(0.10 * float(transitions), 0.02)
    assert abs(mean_path_transition - float(transitions)) <= tolerance, (
        f"path transition rate {mean_path_transition:.4f} not within ±{tolerance:.4f} "
        f"of target {transitions:.4f}"
    )


# ---------------------------------------------------------------------------
# AC: seed determinism — same seed -> bit-identical path lists
# ---------------------------------------------------------------------------


def test_null_turnover_matched_random_seed_determinism():
    weights = _make_weights()
    paths_a = null_turnover_matched_random(weights, n_paths=50, seed=42)
    paths_b = null_turnover_matched_random(weights, n_paths=50, seed=42)
    for i, (a, b) in enumerate(zip(paths_a, paths_b)):
        pd.testing.assert_series_equal(a, b, check_exact=True, obj=f"path {i}")


# ---------------------------------------------------------------------------
# AC: no all-zero or all-one paths for non-degenerate input
# ---------------------------------------------------------------------------


def test_null_turnover_matched_random_no_degenerate_paths():
    weights = _make_weights(seed=42)
    paths = null_turnover_matched_random(weights, n_paths=100, seed=0)
    for i, p in enumerate(paths):
        assert not (p == 0.0).all(), f"path {i} is all-zero"
        assert not (p == 1.0).all(), f"path {i} is all-one"


# ---------------------------------------------------------------------------
# AC: docstring contains "Phase E consumes it"
# ---------------------------------------------------------------------------


def test_null_turnover_matched_random_docstring_phase_e():
    import inspect

    src = inspect.getdoc(null_turnover_matched_random) or ""
    assert (
        "Phase E consumes it" in src
    ), "null_turnover_matched_random docstring must contain 'Phase E consumes it'"
