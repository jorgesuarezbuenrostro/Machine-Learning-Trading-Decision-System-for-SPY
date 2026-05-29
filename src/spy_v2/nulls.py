"""B4: null model signal generators.

Three operational nulls for Phase B demo report, plus the turnover-matched
random null capability (built and unit-tested here; Phase E consumes it
against the ML model).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from spy_v2.config import StrategyConfig


def null_buy_and_hold(panel: pd.DataFrame) -> pd.Series:
    """Unleveraged buy-and-hold: constant signal of 1.0.

    Passed through ``backtest_from_weights`` directly (no vol targeting),
    so weight = 1.0 every day.
    """
    return pd.Series(1.0, index=panel.index)


def null_vol_targeted_buy_and_hold(
    panel: pd.DataFrame,
    strat_cfg: StrategyConfig,
) -> pd.Series:
    """Vol-targeted buy-and-hold: constant signal of 1.0.

    Passed through ``signal_to_weight`` so vol targeting is applied; this
    is the Phase B headline benchmark.
    """
    return pd.Series(1.0, index=panel.index)


def null_persistence(
    panel: pd.DataFrame,
    *,
    lookback_days: int = 5,
) -> pd.Series:
    """Momentum / persistence null: buy if trailing return is positive.

    ``signal_t = 1`` if ``spy_close.pct_change(lookback_days).shift(1) > 0``
    else ``0``.  The ``.shift(1)`` ensures the lookback window ends at
    yesterday's close, making the signal leak-safe.

    First ``lookback_days + 1`` rows are NaN (warmup).
    """
    trailing = panel["spy_close"].pct_change(lookback_days).shift(1)
    return (trailing > 0).astype(float).where(trailing.notna(), other=float("nan"))


def null_turnover_matched_random(
    weights_to_match: pd.Series,
    n_paths: int = 1000,
    seed: int = 0,
) -> list[pd.Series]:
    """Simulate binary signal paths that match the empirical transition rate.

    Binarizes ``weights_to_match`` (threshold > 0.01) and computes the
    empirical 2×2 transition matrix.  Then simulates ``n_paths`` Markov
    chains of the same length, each starting from a state drawn from the
    stationary marginal.

    Uses ``np.random.default_rng(seed + path_index)`` for each path so
    results are reproducible per (seed, n_paths, weights_to_match) triple.

    Phase E consumes it to evaluate the ML strategy's Sharpe percentile
    within the random-path Sharpe distribution.

    Parameters
    ----------
    weights_to_match:
        Weights series whose transition dynamics are to be matched.
    n_paths:
        Number of simulated paths to generate.
    seed:
        Base random seed; path ``i`` uses ``seed + i``.

    Returns
    -------
    list[pd.Series]
        ``n_paths`` binary (0/1 float) series, each of ``len(weights_to_match)``,
        indexed identically to ``weights_to_match``.
    """
    n = len(weights_to_match)
    binary = (weights_to_match > 0.01).astype(float).values

    # Empirical 2×2 transition matrix: counts[from_state, to_state]
    counts = np.zeros((2, 2), dtype=float)
    for t in range(n - 1):
        s0 = int(binary[t])
        s1 = int(binary[t + 1])
        counts[s0, s1] += 1.0

    # Row-normalize to get transition probabilities; handle zero rows
    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums == 0, 1.0, row_sums)
    trans = counts / row_sums  # shape (2, 2), trans[s, :] sums to 1

    # Marginal distribution for initial state
    n1 = float(binary.sum())
    marginal = np.array([1.0 - n1 / n, n1 / n])
    marginal = np.clip(marginal, 0.0, 1.0)
    marginal /= marginal.sum()

    paths = []
    for i in range(n_paths):
        rng = np.random.default_rng(seed + i)
        path = np.empty(n, dtype=np.float64)
        path[0] = float(rng.choice([0, 1], p=marginal))
        for t in range(1, n):
            s = int(path[t - 1])
            path[t] = float(rng.choice([0, 1], p=trans[s]))
        paths.append(pd.Series(path, index=weights_to_match.index))

    return paths
