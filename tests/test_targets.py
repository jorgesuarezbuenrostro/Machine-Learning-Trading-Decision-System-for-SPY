"""Tests for C1: targets module (open-to-open binary forward-return label)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.targets import compute_target  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _panel(opens: list[float]) -> pd.DataFrame:
    """Minimal panel with spy_open column."""
    dates = pd.date_range("2021-01-04", periods=len(opens), freq="B")
    return pd.DataFrame({"spy_open": opens}, index=dates)


# ---------------------------------------------------------------------------
# AC: returns Series indexed identically to panel
# ---------------------------------------------------------------------------


def test_compute_target_index_matches():
    panel = _panel([100, 101, 103, 102, 104])
    result = compute_target(panel)
    assert result.index.equals(panel.index)


# ---------------------------------------------------------------------------
# AC: dtype is Int8 (nullable)
# ---------------------------------------------------------------------------


def test_compute_target_dtype_int8():
    panel = _panel([100, 101, 103, 102, 104])
    result = compute_target(panel)
    assert result.dtype == pd.Int8Dtype(), f"expected Int8, got {result.dtype}"


# ---------------------------------------------------------------------------
# AC: last two rows are NaN
# ---------------------------------------------------------------------------


def test_compute_target_last_two_rows_nan():
    panel = _panel([100, 101, 103, 102, 104])
    result = compute_target(panel)
    assert pd.isna(result.iloc[-1]), "last row must be NaN"
    assert pd.isna(result.iloc[-2]), "second-to-last row must be NaN"


# ---------------------------------------------------------------------------
# AC: all non-NaN values in {0, 1}
# ---------------------------------------------------------------------------


def test_compute_target_values_binary():
    rng = np.random.default_rng(0)
    opens = 400.0 * np.cumprod(1 + rng.normal(0, 0.01, 100))
    panel = pd.DataFrame(
        {"spy_open": opens}, index=pd.date_range("2021-01-04", periods=100, freq="B")
    )
    result = compute_target(panel)
    non_nan = result.dropna()
    assert set(non_nan.values.astype(int)).issubset({0, 1})


# ---------------------------------------------------------------------------
# AC: Convention test — worked example from spec
# ---------------------------------------------------------------------------


def test_compute_target_convention_worked_example():
    # spy_open = [100, 101, 103, 102, 104]
    # target[0]: open[2]/open[1] - 1 = 103/101 - 1 > 0 → 1
    # target[1]: open[3]/open[2] - 1 = 102/103 - 1 < 0 → 0
    # target[2]: open[4]/open[3] - 1 = 104/102 - 1 > 0 → 1
    # target[3], target[4]: NaN
    panel = _panel([100, 101, 103, 102, 104])
    result = compute_target(panel)
    assert result.iloc[0] == 1, f"target[0] should be 1, got {result.iloc[0]}"
    assert result.iloc[1] == 0, f"target[1] should be 0, got {result.iloc[1]}"
    assert result.iloc[2] == 1, f"target[2] should be 1, got {result.iloc[2]}"
    assert pd.isna(result.iloc[3])
    assert pd.isna(result.iloc[4])


# ---------------------------------------------------------------------------
# AC: Strict inequality — zero return labeled SELL (0)
# ---------------------------------------------------------------------------


def test_compute_target_strict_inequality_zero_return():
    # spy_open = [100, 100, 100]
    # target[0]: open[2]/open[1] - 1 = 0 → 0 (strict inequality)
    panel = _panel([100, 100, 100])
    result = compute_target(panel)
    assert result.iloc[0] == 0, f"zero return must be labeled SELL (0), got {result.iloc[0]}"


# ---------------------------------------------------------------------------
# AC: Purity — two calls return equal Series
# ---------------------------------------------------------------------------


def test_compute_target_purity():
    rng = np.random.default_rng(42)
    opens = 400.0 * np.cumprod(1 + rng.normal(0, 0.01, 50))
    panel = pd.DataFrame(
        {"spy_open": opens}, index=pd.date_range("2021-01-04", periods=50, freq="B")
    )
    r1 = compute_target(panel)
    r2 = compute_target(panel)
    pd.testing.assert_series_equal(r1, r2)


# ---------------------------------------------------------------------------
# AC: Module docstring contains locked text
# ---------------------------------------------------------------------------


def test_compute_target_module_docstring():
    import spy_v2.targets as mod

    assert mod.__doc__ is not None, "module must have a docstring"
    assert "Target convention (locked per C-D3)" in mod.__doc__


# ---------------------------------------------------------------------------
# AC: No shift(-) outside targets.py
# ---------------------------------------------------------------------------


def test_no_negative_shift_outside_targets(tmp_path):
    """grep src/spy_v2/ for shift(- and confirm only targets.py matches."""
    import re

    src_dir = REPO_ROOT / "src" / "spy_v2"
    violations = []
    for py_file in sorted(src_dir.rglob("*.py")):
        if py_file.name == "targets.py":
            continue
        text = py_file.read_text(encoding="utf-8")
        for i, line in enumerate(text.splitlines(), 1):
            if re.search(r"\.shift\(-", line):
                violations.append(f"{py_file.relative_to(REPO_ROOT)}:{i}: {line.strip()}")
    assert violations == [], "shift(- found outside targets.py:\n" + "\n".join(violations)


# ---------------------------------------------------------------------------
# AC: Sufficient non-NaN rows
# ---------------------------------------------------------------------------


def test_compute_target_non_nan_count():
    """For an N-row panel, exactly N-2 rows must be non-NaN."""
    n = 20
    rng = np.random.default_rng(7)
    opens = 400.0 * np.cumprod(1 + rng.normal(0, 0.01, n))
    panel = pd.DataFrame(
        {"spy_open": opens}, index=pd.date_range("2021-01-04", periods=n, freq="B")
    )
    result = compute_target(panel)
    n_non_nan = result.notna().sum()
    assert n_non_nan == n - 2, f"expected {n - 2} non-NaN rows, got {n_non_nan}"
