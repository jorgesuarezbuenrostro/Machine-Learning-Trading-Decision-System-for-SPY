"""Tests for C4: macro features."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.features.macro import (  # noqa: E402
    move_dist_ma10,
    move_ret_1d,
    move_ret_5d,
    move_vol_10,
    move_z20,
    tlt_dist_ma10,
    tlt_ret_1d,
    tlt_ret_5d,
    tlt_vol_10,
    tlt_z20,
    uso_dist_ma10,
    uso_ret_1d,
    uso_ret_5d,
    uso_vol_10,
    uso_z20,
    vix_dist_ma10,
    vix_ret_1d,
    vix_ret_5d,
    vix_vol_10,
    vix_z20,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_ALL_MACRO_FUNCS = [
    vix_ret_1d,
    vix_ret_5d,
    vix_dist_ma10,
    vix_z20,
    vix_vol_10,
    uso_ret_1d,
    uso_ret_5d,
    uso_dist_ma10,
    uso_z20,
    uso_vol_10,
    move_ret_1d,
    move_ret_5d,
    move_dist_ma10,
    move_z20,
    move_vol_10,
    tlt_ret_1d,
    tlt_ret_5d,
    tlt_dist_ma10,
    tlt_z20,
    tlt_vol_10,
]


def _make_panel(n: int = 250, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-04", periods=n, freq="B")
    spy_close = 400.0 * np.cumprod(1 + rng.normal(0.0002, 0.01, n))
    vix_close = 15.0 * np.exp(rng.normal(0, 0.05, n))
    uso_close = 60.0 * np.cumprod(1 + rng.normal(0, 0.015, n))
    move_close = 80.0 * np.exp(rng.normal(0, 0.04, n))
    tlt_close = 140.0 * np.cumprod(1 + rng.normal(0, 0.008, n))
    return pd.DataFrame(
        {
            "spy_close": spy_close,
            "vix_close": vix_close,
            "uso_close": uso_close,
            "move_close": move_close,
            "tlt_close": tlt_close,
        },
        index=dates,
    )


def _constant_macro_panel(n: int = 100, value: float = 20.0) -> pd.DataFrame:
    dates = pd.date_range("2021-01-04", periods=n, freq="B")
    arr = np.full(n, value)
    return pd.DataFrame(
        {
            "spy_close": arr.copy(),
            "vix_close": arr.copy(),
            "uso_close": arr.copy(),
            "move_close": arr.copy(),
            "tlt_close": arr.copy(),
        },
        index=dates,
    )


# ---------------------------------------------------------------------------
# AC: output index matches panel
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fn", _ALL_MACRO_FUNCS, ids=lambda f: f.__name__)
def test_output_index_matches_panel(fn):
    panel = _make_panel()
    assert fn(panel).index.equals(panel.index)


# ---------------------------------------------------------------------------
# AC: purity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fn", _ALL_MACRO_FUNCS, ids=lambda f: f.__name__)
def test_purity(fn):
    panel = _make_panel(seed=1)
    pd.testing.assert_series_equal(fn(panel), fn(panel))


# ---------------------------------------------------------------------------
# AC: determinism — 5 random fixtures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fn", _ALL_MACRO_FUNCS, ids=lambda f: f.__name__)
def test_determinism_random_fixtures(fn):
    for seed in range(5):
        panel = _make_panel(seed=seed)
        pd.testing.assert_series_equal(fn(panel), fn(panel))


# ---------------------------------------------------------------------------
# AC: determinism — real fixture
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real_panel():
    path = REPO_ROOT / "tests" / "fixtures" / "real_panel_slice.parquet"
    if not path.exists():
        pytest.skip("real_panel_slice.parquet not found")
    return pd.read_parquet(path)


@pytest.mark.parametrize("fn", _ALL_MACRO_FUNCS, ids=lambda f: f.__name__)
def test_determinism_real_fixture(fn, real_panel):
    r1 = fn(real_panel)
    r2 = fn(real_panel)
    pd.testing.assert_series_equal(r1, r2)


# ---------------------------------------------------------------------------
# AC: future-invariance — 5 random fixtures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fn", _ALL_MACRO_FUNCS, ids=lambda f: f.__name__)
def test_future_invariance_random_fixtures(fn):
    for seed in range(5):
        panel = _make_panel(n=260, seed=seed)
        original = fn(panel)
        t = len(panel) // 2
        perturbed = panel.copy()
        perturbed.iloc[t + 1 :] = np.nan
        rebuilt = fn(perturbed)
        mask = original.iloc[: t + 1].notna() & rebuilt.iloc[: t + 1].notna()
        if mask.sum() == 0:
            continue
        np.testing.assert_allclose(
            original.iloc[: t + 1][mask].values.astype(float),
            rebuilt.iloc[: t + 1][mask].values.astype(float),
            err_msg=f"{fn.__name__}: future invariance failed seed={seed}",
        )


# ---------------------------------------------------------------------------
# AC: all registered in LagContract with min_lag=0
# ---------------------------------------------------------------------------


def test_all_macro_functions_registered():
    from spy_v2.integrity import get_registered_contracts

    contracts = get_registered_contracts()
    expected = [f.__name__ for f in _ALL_MACRO_FUNCS]
    for name in expected:
        assert name in contracts, f"'{name}' not in LagContract registry"
        assert contracts[name].min_lag == 0


# ---------------------------------------------------------------------------
# AC: z-score on constant series → 0.0 after window
# ---------------------------------------------------------------------------


def test_vix_z20_constant_series():
    panel = _constant_macro_panel(n=100, value=20.0)
    result = vix_z20(panel)
    # After window=20, std=0 → z-score should be 0.0 (not NaN)
    non_nan = result.dropna()
    assert len(non_nan) > 0
    np.testing.assert_allclose(non_nan.values, 0.0, atol=1e-10)


# ---------------------------------------------------------------------------
# AC: dist_ma10 on constant series → 0.0 after window
# ---------------------------------------------------------------------------


def test_vix_dist_ma10_constant_series():
    panel = _constant_macro_panel(n=100, value=20.0)
    result = vix_dist_ma10(panel)
    non_nan = result.dropna()
    assert len(non_nan) > 0
    np.testing.assert_allclose(non_nan.values, 0.0, atol=1e-10)


# ---------------------------------------------------------------------------
# AC: no negative shifts in macro.py
# ---------------------------------------------------------------------------


def test_no_negative_shifts():
    import re

    macro_file = REPO_ROOT / "src" / "spy_v2" / "features" / "macro.py"
    text = macro_file.read_text(encoding="utf-8")
    for i, line in enumerate(text.splitlines(), 1):
        assert not re.search(r"\.shift\(-", line), f"Negative shift at line {i}: {line.strip()}"
