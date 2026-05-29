"""Tests for C6: interaction features."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.features.interactions import (  # noqa: E402
    bollinger_x_move,
    ema9_ma20_x_vix,
    ma20_ma40_x_move,
    return5d_x_vix,
    volume_x_oil,
)
from spy_v2.features.macro import (  # noqa: E402
    move_ret_5d,
    move_z20,
    uso_ret_1d,
    vix_ret_1d,
    vix_z20,
)
from spy_v2.features.technical import (  # noqa: E402
    bollinger_width,
    ema9_ma20_gap,
    ma20_ma40_gap,
    return_5d,
    volume_ratio,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_ALL_INTERACTION_FUNCS = [
    ema9_ma20_x_vix,
    ma20_ma40_x_move,
    return5d_x_vix,
    bollinger_x_move,
    volume_x_oil,
]


def _make_panel(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-04", periods=n, freq="B")
    spy_close = 400.0 * np.cumprod(1 + rng.normal(0.0002, 0.01, n))
    spy_open = spy_close * rng.uniform(0.998, 1.002, n)
    spy_volume = rng.integers(50_000_000, 150_000_000, n).astype(float)
    spy_vol_ma20 = pd.Series(spy_volume).rolling(20, min_periods=20).mean().values
    vix_close = 15.0 * np.exp(rng.normal(0, 0.05, n))
    uso_close = 60.0 * np.cumprod(1 + rng.normal(0, 0.015, n))
    move_close = 80.0 * np.exp(rng.normal(0, 0.04, n))
    tlt_close = 140.0 * np.cumprod(1 + rng.normal(0.0001, 0.005, n))
    return pd.DataFrame(
        {
            "spy_close": spy_close,
            "spy_open": spy_open,
            "spy_volume": spy_volume,
            "spy_vol_ma20": spy_vol_ma20,
            "vix_close": vix_close,
            "uso_close": uso_close,
            "move_close": move_close,
            "tlt_close": tlt_close,
        },
        index=dates,
    )


# ---------------------------------------------------------------------------
# AC: all functions are pure (index matches, two calls equal)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fn", _ALL_INTERACTION_FUNCS, ids=lambda f: f.__name__)
def test_output_index_matches_panel(fn):
    panel = _make_panel()
    assert fn(panel).index.equals(panel.index)


@pytest.mark.parametrize("fn", _ALL_INTERACTION_FUNCS, ids=lambda f: f.__name__)
def test_purity(fn):
    panel = _make_panel(seed=1)
    pd.testing.assert_series_equal(fn(panel), fn(panel))


# ---------------------------------------------------------------------------
# AC: determinism — 5 random fixtures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fn", _ALL_INTERACTION_FUNCS, ids=lambda f: f.__name__)
def test_determinism_random_fixtures(fn):
    for seed in range(5):
        panel = _make_panel(seed=seed)
        pd.testing.assert_series_equal(fn(panel), fn(panel))


# ---------------------------------------------------------------------------
# AC: future-invariance — perturbing rows > t leaves output[:t+1] unchanged
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fn", _ALL_INTERACTION_FUNCS, ids=lambda f: f.__name__)
def test_future_invariance_random_fixtures(fn):
    for seed in range(5):
        panel = _make_panel(n=350, seed=seed)
        original = fn(panel)
        t = len(panel) // 2
        perturbed = panel.copy()
        perturbed.iloc[t + 1 :] = np.nan
        rebuilt = fn(perturbed)
        orig_slice = original.iloc[: t + 1]
        new_slice = rebuilt.iloc[: t + 1]
        mask = orig_slice.notna() & new_slice.notna()
        if mask.sum() == 0:
            continue
        np.testing.assert_allclose(
            orig_slice[mask].values.astype(float),
            new_slice[mask].values.astype(float),
            err_msg=f"{fn.__name__}: future invariance failed seed={seed}",
        )


# ---------------------------------------------------------------------------
# AC: real fixture determinism
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real_panel():
    path = REPO_ROOT / "tests" / "fixtures" / "real_panel_slice.parquet"
    if not path.exists():
        pytest.skip("real_panel_slice.parquet not found")
    return pd.read_parquet(path)


@pytest.mark.parametrize("fn", _ALL_INTERACTION_FUNCS, ids=lambda f: f.__name__)
def test_determinism_real_fixture(fn, real_panel):
    pd.testing.assert_series_equal(fn(real_panel), fn(real_panel))


# ---------------------------------------------------------------------------
# AC: component consistency — interactions equal component product exactly
# ---------------------------------------------------------------------------


def test_ema9_ma20_x_vix_component_consistency():
    panel = _make_panel(n=300, seed=42)
    expected = ema9_ma20_gap(panel) * vix_z20(panel)
    pd.testing.assert_series_equal(ema9_ma20_x_vix(panel), expected)


def test_ma20_ma40_x_move_component_consistency():
    panel = _make_panel(n=300, seed=42)
    expected = ma20_ma40_gap(panel) * move_z20(panel)
    pd.testing.assert_series_equal(ma20_ma40_x_move(panel), expected)


def test_return5d_x_vix_component_consistency():
    panel = _make_panel(n=300, seed=42)
    expected = return_5d(panel) * vix_ret_1d(panel)
    pd.testing.assert_series_equal(return5d_x_vix(panel), expected)


def test_bollinger_x_move_component_consistency():
    panel = _make_panel(n=300, seed=42)
    expected = bollinger_width(panel) * move_ret_5d(panel)
    pd.testing.assert_series_equal(bollinger_x_move(panel), expected)


def test_volume_x_oil_component_consistency():
    panel = _make_panel(n=300, seed=42)
    expected = volume_ratio(panel) * uso_ret_1d(panel)
    pd.testing.assert_series_equal(volume_x_oil(panel), expected)


# ---------------------------------------------------------------------------
# AC: all functions registered in LagContract
# ---------------------------------------------------------------------------


def test_interaction_functions_registered():
    from spy_v2.integrity import get_registered_contracts

    contracts = get_registered_contracts()
    for fn in _ALL_INTERACTION_FUNCS:
        assert fn.__name__ in contracts, f"'{fn.__name__}' not in LagContract registry"


# ---------------------------------------------------------------------------
# AC: no negative shifts in interactions.py
# ---------------------------------------------------------------------------


def test_no_negative_shifts():
    import re

    interactions_file = REPO_ROOT / "src" / "spy_v2" / "features" / "interactions.py"
    text = interactions_file.read_text(encoding="utf-8")
    for i, line in enumerate(text.splitlines(), 1):
        assert not re.search(r"\.shift\(-", line), f"Negative shift at line {i}: {line.strip()}"
