"""B5: stationary block bootstrap (Politis-Romano 1994).

Used by evaluation.compare_against_benchmark for Sharpe CIs and
Sharpe-difference CIs.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def stationary_block_resample(
    series: pd.Series,
    expected_block_length: int,
    n_resamples: int,
    seed: int = 0,
) -> np.ndarray:
    """Politis-Romano stationary block bootstrap.

    Block lengths are drawn from Geometric(p=1/expected_block_length).
    Starting positions are uniform with wraparound.

    Parameters
    ----------
    series:
        1-D time series.
    expected_block_length:
        Expected block length (mean of geometric distribution).
    n_resamples:
        Number of bootstrap resamples.
    seed:
        NumPy random seed.

    Returns
    -------
    np.ndarray
        Shape ``(n_resamples, len(series))``.  Values are indices into ``series``.
    """
    rng = np.random.default_rng(seed)
    n = len(series)
    p = 1.0 / expected_block_length

    indices = np.empty((n_resamples, n), dtype=np.int64)
    for i in range(n_resamples):
        idx = []
        pos = int(rng.integers(0, n))
        while len(idx) < n:
            block_len = int(rng.geometric(p))
            for j in range(block_len):
                idx.append((pos + j) % n)
        indices[i] = idx[:n]

    values = series.values
    return values[indices]


def bootstrap_sharpe_ci(
    returns: pd.Series,
    alpha: float = 0.05,
    expected_block_length: int = 10,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Bootstrap 95% percentile CI for Sharpe ratio.

    Returns
    -------
    tuple[float, float, float]
        (point_estimate, ci_lower, ci_upper)
    """

    r = returns.dropna()
    point = _sharpe_from_array(r.values)

    resampled = stationary_block_resample(r, expected_block_length, n_resamples, seed)
    boot_sharpes = np.array([_sharpe_from_array(resampled[i]) for i in range(n_resamples)])
    lo = float(np.percentile(boot_sharpes, 100 * alpha / 2))
    hi = float(np.percentile(boot_sharpes, 100 * (1 - alpha / 2)))
    return (float(point), lo, hi)


def bootstrap_sharpe_difference_ci(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    alpha: float = 0.05,
    expected_block_length: int = 10,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> tuple[float, float, float, float]:
    """Bootstrap CI for Sharpe difference (strategy - benchmark).

    Uses jointly resampled blocks to preserve contemporaneous correlation.

    Returns
    -------
    tuple[float, float, float, float]
        (point_diff, ci_lower, ci_upper, two_sided_p_value)
    """
    combined = pd.concat([strategy_returns, benchmark_returns], axis=1).dropna()
    s_vals = combined.iloc[:, 0].values
    b_vals = combined.iloc[:, 1].values
    n = len(s_vals)
    p = 1.0 / expected_block_length
    rng = np.random.default_rng(seed)

    # Build shared index matrix
    indices = np.empty((n_resamples, n), dtype=np.int64)
    for i in range(n_resamples):
        idx: list[int] = []
        pos = int(rng.integers(0, n))
        while len(idx) < n:
            block_len = int(rng.geometric(p))
            for j in range(block_len):
                idx.append((pos + j) % n)
        indices[i] = idx[:n]

    boot_diffs = np.empty(n_resamples)
    for i in range(n_resamples):
        boot_diffs[i] = _sharpe_from_array(s_vals[indices[i]]) - _sharpe_from_array(b_vals[indices[i]])

    point_diff = _sharpe_from_array(s_vals) - _sharpe_from_array(b_vals)
    valid = boot_diffs[~np.isnan(boot_diffs)]
    if len(valid) < 100:
        return (float(point_diff), float("nan"), float("nan"), float("nan"))
    lo = float(np.percentile(valid, 100 * alpha / 2))
    hi = float(np.percentile(valid, 100 * (1 - alpha / 2)))
    p_val = float(2 * min((valid <= 0).mean(), (valid >= 0).mean()))
    return (float(point_diff), lo, hi, p_val)


def _sharpe_from_array(arr: np.ndarray) -> float:
    """Annualized Sharpe from a numpy array of daily returns."""
    _TRADING_DAYS = 252
    if len(arr) < 2:
        return float("nan")
    mean = arr.mean()
    std = arr.std(ddof=1)
    if std == 0.0:
        # All-zero returns (strategy out of market): Sharpe = 0
        return 0.0 if mean == 0.0 else float("nan")
    return float(mean / std * math.sqrt(_TRADING_DAYS))
