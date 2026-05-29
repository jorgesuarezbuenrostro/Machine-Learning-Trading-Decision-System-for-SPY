"""Tests for C5: regime features."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.features.regimes import (  # noqa: E402
    compute_regimes,
    crisis_regime,
    high_vix_flag,
    move_stress_flag,
    oil_spike_flag,
    risk_off_flag,
    spy_trend,
    vix_tercile,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_ALL_REGIME_FUNCS = [
    vix_tercile,
    high_vix_flag,
    oil_spike_flag,
    move_stress_flag,
    risk_off_flag,
    spy_trend,
]


def _make_panel(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-04", periods=n, freq="B")
    spy_close = 400.0 * np.cumprod(1 + rng.normal(0.0002, 0.01, n))
    vix_close = 15.0 * np.exp(rng.normal(0, 0.05, n))
    uso_close = 60.0 * np.cumprod(1 + rng.normal(0, 0.015, n))
    move_close = 80.0 * np.exp(rng.normal(0, 0.04, n))
    return pd.DataFrame(
        {
            "spy_close": spy_close,
            "vix_close": vix_close,
            "uso_close": uso_close,
            "move_close": move_close,
        },
        index=dates,
    )


# ---------------------------------------------------------------------------
# AC: all functions are pure (index matches, two calls equal)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fn", _ALL_REGIME_FUNCS, ids=lambda f: f.__name__)
def test_output_index_matches_panel(fn):
    panel = _make_panel()
    assert fn(panel).index.equals(panel.index)


@pytest.mark.parametrize("fn", _ALL_REGIME_FUNCS, ids=lambda f: f.__name__)
def test_purity(fn):
    panel = _make_panel(seed=1)
    pd.testing.assert_series_equal(fn(panel), fn(panel))


# ---------------------------------------------------------------------------
# AC: determinism — 5 random fixtures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fn", _ALL_REGIME_FUNCS, ids=lambda f: f.__name__)
def test_determinism_random_fixtures(fn):
    for seed in range(5):
        panel = _make_panel(seed=seed)
        pd.testing.assert_series_equal(fn(panel), fn(panel))


# ---------------------------------------------------------------------------
# AC: future-invariance — perturbing rows > t leaves output[:t+1] unchanged
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fn", _ALL_REGIME_FUNCS, ids=lambda f: f.__name__)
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
        # For string-valued series (vix_tercile, spy_trend)
        if orig_slice.dtype == object:
            common_mask = orig_slice.notna() & new_slice.notna()
            if common_mask.sum() == 0:
                continue
            assert (
                orig_slice[common_mask] == new_slice[common_mask]
            ).all(), f"{fn.__name__}: future invariance failed on seed={seed}"
        else:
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


@pytest.mark.parametrize("fn", _ALL_REGIME_FUNCS, ids=lambda f: f.__name__)
def test_determinism_real_fixture(fn, real_panel):
    pd.testing.assert_series_equal(fn(real_panel), fn(real_panel))


# ---------------------------------------------------------------------------
# AC: vix_tercile — expanding quantile test
# ---------------------------------------------------------------------------


def test_vix_tercile_expanding_quantiles():
    n = 200
    dates = pd.date_range("2021-01-04", periods=n, freq="B")
    vix_vals = np.linspace(10, 100, n)  # monotonically increasing
    panel = pd.DataFrame(
        {
            "spy_close": np.ones(n) * 400,
            "vix_close": vix_vals,
            "uso_close": np.ones(n) * 60,
            "move_close": np.ones(n) * 80,
        },
        index=dates,
    )
    result = vix_tercile(panel)
    # Values should be "low", "mid", or "high"; no nulls after cold start
    non_unknown = result[result != "unknown"]
    assert set(non_unknown.values).issubset({"low", "mid", "high"})
    # The first 60 rows should all be "unknown"
    assert (result.iloc[:60] == "unknown").all()


# ---------------------------------------------------------------------------
# AC: crisis_regime without seed — no error, all zeros until drawdown
# ---------------------------------------------------------------------------


def test_crisis_regime_no_seed():
    panel = _make_panel(n=300, seed=42)
    result = crisis_regime(panel, pre_window_peak=None)
    assert result.index.equals(panel.index)
    assert set(result.values).issubset({0, 1})


# ---------------------------------------------------------------------------
# AC: crisis_regime with seed — detects seeded drawdown
# ---------------------------------------------------------------------------


def test_crisis_regime_with_seed_detects_drawdown():
    n = 100
    rng = np.random.default_rng(99)
    dates = pd.date_range("2021-01-04", periods=n, freq="B")
    # Price starts at 70 (below seeded peak of 100 → immediate 30% drawdown)
    spy_close = 70.0 * np.cumprod(1 + rng.normal(0, 0.01, n))
    panel = pd.DataFrame(
        {
            "spy_close": spy_close,
            "vix_close": np.ones(n) * 15,
            "uso_close": np.ones(n) * 60,
            "move_close": np.ones(n) * 80,
        },
        index=dates,
    )
    result = crisis_regime(panel, pre_window_peak=100.0)
    # The first row should be in crisis (70 / 100 - 1 = -30% < -20%)
    assert result.iloc[0] == 1, "With seeded peak of 100 and price 70, should be in crisis"


# ---------------------------------------------------------------------------
# AC: crisis_regime purity with seed
# ---------------------------------------------------------------------------


def test_crisis_regime_purity_with_seed():
    panel = _make_panel(n=200, seed=5)
    r1 = crisis_regime(panel, pre_window_peak=400.0)
    r2 = crisis_regime(panel, pre_window_peak=400.0)
    pd.testing.assert_series_equal(r1, r2)


# ---------------------------------------------------------------------------
# AC: all regime functions registered in LagContract
# ---------------------------------------------------------------------------


def test_regime_functions_registered():
    from spy_v2.integrity import get_registered_contracts

    contracts = get_registered_contracts()
    expected = [f.__name__ for f in _ALL_REGIME_FUNCS] + ["crisis_regime"]
    for name in expected:
        assert name in contracts, f"'{name}' not in LagContract registry"


# ---------------------------------------------------------------------------
# AC: compute_regimes orchestrator
# ---------------------------------------------------------------------------


def test_compute_regimes_orchestrator():
    panel = _make_panel(n=300)
    regime_spec = {
        "vix_tercile": {"type": "vix_tercile"},
        "crisis": {"type": "crisis_regime", "kwargs": {"pre_window_peak": 309.198}},
    }
    result = compute_regimes(panel, regime_spec)
    assert isinstance(result, pd.DataFrame)
    assert "vix_tercile" in result.columns
    assert "crisis" in result.columns
    assert result.index.equals(panel.index)


# ---------------------------------------------------------------------------
# AC: config/regimes.yaml exists with populated values
# ---------------------------------------------------------------------------


def test_regimes_yaml_populated():
    yaml_path = REPO_ROOT / "config" / "regimes.yaml"
    assert yaml_path.exists(), "config/regimes.yaml must exist"
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    peak = data["crisis_regime"]["pre_window_peak_lookup"]
    assert peak["value"] is not None, "pre_window_peak_lookup.value must be populated"
    assert isinstance(peak["value"], int | float), "value must be numeric"
    assert peak["lookup_date"] is not None, "lookup_date must be populated"


# ---------------------------------------------------------------------------
# AC: no negative shifts in regimes.py
# ---------------------------------------------------------------------------


def test_no_negative_shifts():
    import re

    regime_file = REPO_ROOT / "src" / "spy_v2" / "features" / "regimes.py"
    text = regime_file.read_text(encoding="utf-8")
    for i, line in enumerate(text.splitlines(), 1):
        assert not re.search(r"\.shift\(-", line), f"Negative shift at line {i}: {line.strip()}"
