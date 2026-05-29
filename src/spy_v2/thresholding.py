"""E4: Threshold selection with cost-aware inner-CV objective.

The tuning objective is:
    maximize mean inner-CV net Sharpe(strategy) - Sharpe(vol-BH) at threshold_tuning_cost_bps

Tie-breaking order (from CLAUDE.md):
    1. lower max drawdown
    2. lower turnover
    3. lower hyperparameter_complexity_score
    4. alphabetical model_id
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_TRADING_DAYS = 252
_DEFAULT_THRESHOLD_GRID = [0.50, 0.525, 0.55, 0.575, 0.60]
_DEFAULT_EPSILON = 0.02


@dataclass
class ThresholdScore:
    """Score for a single (threshold, hyperparams, model_id) combination."""

    threshold: float
    mean_sharpe_delta: float
    mean_max_drawdown: float
    mean_turnover: float
    complexity_score: int
    model_id: str
    params: dict = field(default_factory=dict)


def _compute_strategy_returns(
    probabilities: np.ndarray,
    threshold: float,
    spy_returns: pd.Series,
    vol_target: float = 0.15,
    max_leverage: float = 1.5,
    vol_halflife: int = 20,
    vol_min_days: int = 20,
    cost_bps: float = 10.0,
) -> pd.Series:
    """Compute vol-targeted strategy net returns given predicted probabilities.

    Parameters
    ----------
    probabilities : (n,) array of P(up) predictions
    threshold : classification threshold
    spy_returns : daily open-to-open returns for this period
    cost_bps : one-way transaction cost (applied on weight change)
    """
    signal = (probabilities >= threshold).astype(float)
    signal_series = pd.Series(signal, index=spy_returns.index)

    # EWMA realized vol
    ewm_std = spy_returns.ewm(halflife=vol_halflife, min_periods=vol_min_days).std()
    realized_vol = ewm_std * np.sqrt(_TRADING_DAYS)
    realized_vol = realized_vol.replace(0, np.nan)

    # Vol-targeted weight
    weight = signal_series * np.minimum(vol_target / realized_vol, max_leverage)
    weight = weight.fillna(0.0)

    # Cost: |Δw| * cost_bps/2 / 10000  (round-trip = 2 × one-way)
    delta_w = weight.diff().abs().fillna(weight.abs())
    cost_series = delta_w * (cost_bps / 2) / 10_000

    # Net daily returns
    net_returns = weight * spy_returns - cost_series
    return net_returns


def _compute_bh_returns(
    spy_returns: pd.Series,
    vol_target: float = 0.15,
    max_leverage: float = 1.5,
    vol_halflife: int = 20,
    vol_min_days: int = 20,
) -> pd.Series:
    """Buy-and-hold vol-targeted returns (no cost — persistent position)."""
    signal = pd.Series(1.0, index=spy_returns.index)
    ewm_std = spy_returns.ewm(halflife=vol_halflife, min_periods=vol_min_days).std()
    realized_vol = ewm_std * np.sqrt(_TRADING_DAYS)
    realized_vol = realized_vol.replace(0, np.nan)
    weight = signal * np.minimum(vol_target / realized_vol, max_leverage)
    weight = weight.fillna(0.0)
    return weight * spy_returns


def sharpe_from_returns(returns: pd.Series) -> float:
    """Annualized Sharpe (RF=0)."""
    if len(returns) < 2:
        return float("nan")
    vol = float(returns.std() * np.sqrt(_TRADING_DAYS))
    if vol == 0 or np.isnan(vol):
        return float("nan")
    mean_ret = float(returns.mean() * _TRADING_DAYS)
    return mean_ret / vol


def max_drawdown_from_returns(returns: pd.Series) -> float:
    """Maximum drawdown (positive number = deeper drawdown)."""
    cum = (1 + returns).cumprod()
    rolling_max = cum.cummax()
    dd = (cum - rolling_max) / rolling_max
    return float(-dd.min()) if len(dd) > 0 else 0.0


def turnover_from_weights(weights: pd.Series) -> float:
    """Mean absolute daily weight change."""
    return float(weights.diff().abs().mean())


def score_threshold(
    probabilities: np.ndarray,
    threshold: float,
    spy_returns: pd.Series,
    complexity_score: int,
    model_id: str,
    params: dict,
    cost_bps: float = 10.0,
    vol_target: float = 0.15,
    max_leverage: float = 1.5,
) -> ThresholdScore:
    """Compute a ThresholdScore for one (probabilities, threshold, period) triple."""
    strat_ret = _compute_strategy_returns(
        probabilities=probabilities,
        threshold=threshold,
        spy_returns=spy_returns,
        vol_target=vol_target,
        max_leverage=max_leverage,
        cost_bps=cost_bps,
    )
    bh_ret = _compute_bh_returns(
        spy_returns=spy_returns,
        vol_target=vol_target,
        max_leverage=max_leverage,
    )
    sharpe_delta = sharpe_from_returns(strat_ret) - sharpe_from_returns(bh_ret)
    signal = (probabilities >= threshold).astype(float)
    ewm_std = spy_returns.ewm(halflife=20, min_periods=20).std()
    realized_vol = (ewm_std * np.sqrt(_TRADING_DAYS)).replace(0, np.nan)
    weight = pd.Series(signal, index=spy_returns.index) * np.minimum(vol_target / realized_vol, max_leverage)
    weight = weight.fillna(0.0)
    mdd = max_drawdown_from_returns(strat_ret)
    to = turnover_from_weights(weight)
    return ThresholdScore(
        threshold=threshold,
        mean_sharpe_delta=float(sharpe_delta) if not np.isnan(sharpe_delta) else -999.0,
        mean_max_drawdown=mdd,
        mean_turnover=to,
        complexity_score=complexity_score,
        model_id=model_id,
        params=dict(params),
    )


def select_best(
    scores: list[ThresholdScore],
    epsilon: float = _DEFAULT_EPSILON,
) -> ThresholdScore:
    """Select the best score applying tie-breaker rules.

    Primary: highest mean_sharpe_delta
    Tie band: abs(delta - best_delta) <= epsilon
    Tie-breakers (in order):
        1. lower mean_max_drawdown
        2. lower mean_turnover
        3. lower complexity_score
        4. alphabetical model_id
    """
    if not scores:
        raise ValueError("scores list is empty")

    best_delta = max(s.mean_sharpe_delta for s in scores)
    candidates = [s for s in scores if abs(s.mean_sharpe_delta - best_delta) <= epsilon]

    # Apply tie-breakers
    def sort_key(s: ThresholdScore) -> tuple:
        return (s.mean_max_drawdown, s.mean_turnover, s.complexity_score, s.model_id)

    candidates.sort(key=sort_key)
    return candidates[0]
