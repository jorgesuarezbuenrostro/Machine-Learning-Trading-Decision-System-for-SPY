"""Tests for E4: inner-CV tuning (thresholding + experiments)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.experiments import TuneResult, tune_model_on_outer_fold  # noqa: E402
from spy_v2.thresholding import (  # noqa: E402
    ThresholdScore,
    select_best,
    sharpe_from_returns,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_spy_returns(n: int = 60, seed: int = 42) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-04", periods=n, freq="B")
    return pd.Series(rng.normal(0.0005, 0.01, n), index=idx, name="spy_return")


def _make_proba(n: int = 60, signal: float = 0.6, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    proba = np.clip(rng.normal(signal, 0.1, n), 0.01, 0.99)
    return proba


def _make_train_data(n: int = 200, seed: int = 0) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-04", periods=n, freq="B")
    X = pd.DataFrame({"a": rng.standard_normal(n), "b": rng.standard_normal(n)}, index=idx)
    y = pd.Series(rng.integers(0, 2, n), index=idx)
    prices = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n))), index=idx, name="spy_open")
    return X, y, prices


# ---------------------------------------------------------------------------
# sharpe_from_returns
# ---------------------------------------------------------------------------


def test_sharpe_positive_for_positive_returns():
    returns = pd.Series([0.001] * 100)
    assert sharpe_from_returns(returns) > 0


def test_sharpe_nan_for_empty():
    assert np.isnan(sharpe_from_returns(pd.Series([], dtype=float)))


def test_sharpe_nan_for_zero_vol():
    returns = pd.Series([0.0] * 50)
    assert np.isnan(sharpe_from_returns(returns))


# ---------------------------------------------------------------------------
# ThresholdScore and select_best
# ---------------------------------------------------------------------------


def test_select_best_picks_highest_sharpe_delta():
    scores = [
        ThresholdScore(
            0.50,
            mean_sharpe_delta=0.1,
            mean_max_drawdown=0.05,
            mean_turnover=0.1,
            complexity_score=10,
            model_id="lr",
        ),
        ThresholdScore(
            0.55,
            mean_sharpe_delta=0.5,
            mean_max_drawdown=0.10,
            mean_turnover=0.2,
            complexity_score=10,
            model_id="lr",
        ),
        ThresholdScore(
            0.60,
            mean_sharpe_delta=0.2,
            mean_max_drawdown=0.08,
            mean_turnover=0.15,
            complexity_score=10,
            model_id="lr",
        ),
    ]
    best = select_best(scores, epsilon=0.02)
    assert best.threshold == 0.55


def test_select_best_tiebreak_by_drawdown():
    scores = [
        ThresholdScore(
            0.50,
            mean_sharpe_delta=0.5,
            mean_max_drawdown=0.20,
            mean_turnover=0.1,
            complexity_score=10,
            model_id="lr",
        ),
        ThresholdScore(
            0.55,
            mean_sharpe_delta=0.5,
            mean_max_drawdown=0.10,
            mean_turnover=0.1,
            complexity_score=10,
            model_id="lr",
        ),
    ]
    best = select_best(scores, epsilon=0.05)
    assert best.threshold == 0.55  # lower drawdown wins tie


def test_select_best_tiebreak_by_complexity():
    scores = [
        ThresholdScore(
            0.50,
            mean_sharpe_delta=0.5,
            mean_max_drawdown=0.10,
            mean_turnover=0.1,
            complexity_score=20,
            model_id="lr",
        ),
        ThresholdScore(
            0.55,
            mean_sharpe_delta=0.5,
            mean_max_drawdown=0.10,
            mean_turnover=0.1,
            complexity_score=10,
            model_id="lr",
        ),
    ]
    best = select_best(scores, epsilon=0.05)
    assert best.threshold == 0.55  # lower complexity wins tie


def test_select_best_raises_empty():
    with pytest.raises(ValueError):
        select_best([], epsilon=0.02)


# ---------------------------------------------------------------------------
# tune_model_on_outer_fold
# ---------------------------------------------------------------------------


def test_tune_returns_tune_result():
    X, y, prices = _make_train_data(300)
    result = tune_model_on_outer_fold(
        model_type="logistic_regression",
        X_outer_train=X,
        y_outer_train=y,
        spy_prices_outer_train=prices,
        inner_cv_folds=3,
        threshold_grid=[0.50, 0.55],
        epsilon=0.02,
        cost_bps=10.0,
        outer_fold_id=0,
    )
    assert isinstance(result, TuneResult)


def test_tune_threshold_in_grid():
    X, y, prices = _make_train_data(300)
    grid = [0.50, 0.55, 0.60]
    result = tune_model_on_outer_fold(
        model_type="logistic_regression",
        X_outer_train=X,
        y_outer_train=y,
        spy_prices_outer_train=prices,
        inner_cv_folds=3,
        threshold_grid=grid,
        outer_fold_id=0,
    )
    assert result.best_threshold in grid


def test_tune_best_params_keys_match_grid():
    X, y, prices = _make_train_data(300)
    result = tune_model_on_outer_fold(
        model_type="random_forest",
        X_outer_train=X,
        y_outer_train=y,
        spy_prices_outer_train=prices,
        inner_cv_folds=2,
        threshold_grid=[0.50],
        outer_fold_id=0,
    )
    expected_keys = {"n_estimators", "max_depth", "min_samples_leaf"}
    assert set(result.best_params.keys()) == expected_keys
