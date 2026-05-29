"""E4: Inner-CV hyperparameter and threshold tuning.

For each outer fold, tunes hyperparameters and threshold jointly via inner CV.
The objective is the mean inner-CV net Sharpe difference vs vol-targeted BH at 10 bps.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from spy_v2.cv import make_inner_folds
from spy_v2.models import (
    build_model,
    enumerate_lgb_grid,
    enumerate_lr_grid,
    enumerate_rf_grid,
)
from spy_v2.preprocessing import FoldPreprocessor
from spy_v2.thresholding import ThresholdScore, score_threshold, select_best

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

_DEFAULT_THRESHOLD_GRID = [0.50, 0.525, 0.55, 0.575, 0.60]
_DEFAULT_INNER_FOLDS = 5
_DEFAULT_EPSILON = 0.02
_DEFAULT_COST_BPS = 10.0


@dataclass
class TuneResult:
    """Result of inner-CV hyperparameter + threshold tuning for one outer fold."""

    outer_fold_id: int
    model_type: str
    best_params: dict
    best_threshold: float
    best_mean_sharpe_delta: float
    best_complexity_score: int
    n_inner_folds: int
    n_candidates: int


def _grid_for_model(model_type: str, cfg: dict | None = None) -> list[dict]:
    if model_type == "logistic_regression":
        return enumerate_lr_grid(cfg)
    elif model_type == "random_forest":
        return enumerate_rf_grid(cfg)
    elif model_type == "lightgbm":
        return enumerate_lgb_grid(cfg)
    else:
        raise ValueError(f"Unknown model_type: {model_type!r}")


def tune_model_on_outer_fold(
    model_type: str,
    X_outer_train: pd.DataFrame,
    y_outer_train: pd.Series,
    spy_prices_outer_train: pd.Series,
    inner_cv_folds: int = _DEFAULT_INNER_FOLDS,
    threshold_grid: list[float] = _DEFAULT_THRESHOLD_GRID,
    epsilon: float = _DEFAULT_EPSILON,
    cost_bps: float = _DEFAULT_COST_BPS,
    outer_fold_id: int = 0,
    models_cfg: dict | None = None,
) -> TuneResult:
    """Tune (hyperparams, threshold) for model_type on one outer training fold.

    Parameters
    ----------
    model_type : str
        One of 'logistic_regression', 'random_forest', 'lightgbm'.
    X_outer_train : pd.DataFrame
        Preprocessed features for the outer training fold.
    y_outer_train : pd.Series
        Target labels for the outer training fold.
    spy_prices_outer_train : pd.Series
        SPY open prices for the outer training fold (used for vol-targeting in backtest).
    inner_cv_folds : int
        Number of inner CV folds (default 5).
    threshold_grid : list[float]
        Threshold values to try.
    epsilon : float
        Sharpe tie band for tie-breaking.
    cost_bps : float
        Transaction cost bps used in tuning objective (default 10).
    outer_fold_id : int
        Identifier for logging.
    models_cfg : dict | None
        Loaded models.yaml config (loaded from disk if None).

    Returns
    -------
    TuneResult
    """
    grid = _grid_for_model(model_type, models_cfg)
    inner_folds = make_inner_folds(X_outer_train, y_outer_train, n_folds=inner_cv_folds, outer_fold_id=outer_fold_id)

    # Only use inner folds that have enough training data
    usable_folds = [f for f in inner_folds if len(f.X_train) >= 20]

    if not usable_folds:
        logger.warning(
            "Outer fold %d: no usable inner folds (all have < 20 train rows). "
            "Using default params and threshold 0.5.",
            outer_fold_id,
        )
        best_params = grid[0]
        model = build_model(model_type, best_params)
        return TuneResult(
            outer_fold_id=outer_fold_id,
            model_type=model_type,
            best_params=best_params,
            best_threshold=0.5,
            best_mean_sharpe_delta=float("nan"),
            best_complexity_score=model.complexity_score() if hasattr(model, "complexity_score") else 0,
            n_inner_folds=0,
            n_candidates=len(grid) * len(threshold_grid),
        )

    all_scores: list[ThresholdScore] = []

    for params in grid:
        model = build_model(model_type, params)
        complexity = model.complexity_score() if hasattr(model, "complexity_score") else 0

        for thr in threshold_grid:
            fold_deltas: list[float] = []
            fold_ddns: list[float] = []
            fold_tos: list[float] = []

            for inner_fold in usable_folds:
                try:
                    # Preprocess within inner fold (fit on inner train only)
                    pp = FoldPreprocessor()
                    X_tr = pp.fit_transform(inner_fold.X_train)
                    X_val = pp.transform(inner_fold.X_val)

                    # Fit and predict
                    model_copy = build_model(model_type, params)
                    model_copy.fit(X_tr, inner_fold.y_train)
                    proba = model_copy.predict_proba(X_val)[:, 1]

                    # Align spy prices to inner validation dates
                    spy_ret = spy_prices_outer_train.pct_change()
                    val_idx = inner_fold.X_val.index
                    spy_ret_val = spy_ret.reindex(val_idx).fillna(0.0)

                    if len(spy_ret_val) < 5:
                        continue

                    score = score_threshold(
                        probabilities=proba,
                        threshold=thr,
                        spy_returns=spy_ret_val,
                        complexity_score=complexity,
                        model_id=model.model_id,
                        params=params,
                        cost_bps=cost_bps,
                    )
                    fold_deltas.append(score.mean_sharpe_delta)
                    fold_ddns.append(score.mean_max_drawdown)
                    fold_tos.append(score.mean_turnover)

                except Exception as exc:
                    logger.debug(
                        "Inner fold %d skipped for model %s thr=%.3f: %s",
                        inner_fold.inner_fold_id,
                        model.model_id,
                        thr,
                        exc,
                    )
                    continue

            if not fold_deltas:
                continue

            all_scores.append(
                ThresholdScore(
                    threshold=thr,
                    mean_sharpe_delta=float(np.mean(fold_deltas)),
                    mean_max_drawdown=float(np.mean(fold_ddns)),
                    mean_turnover=float(np.mean(fold_tos)),
                    complexity_score=complexity,
                    model_id=model.model_id,
                    params=params,
                )
            )

    if not all_scores:
        logger.warning("No valid scores computed for outer fold %d. Using defaults.", outer_fold_id)
        best_params = grid[0]
        return TuneResult(
            outer_fold_id=outer_fold_id,
            model_type=model_type,
            best_params=best_params,
            best_threshold=0.5,
            best_mean_sharpe_delta=float("nan"),
            best_complexity_score=0,
            n_inner_folds=len(usable_folds),
            n_candidates=0,
        )

    best = select_best(all_scores, epsilon=epsilon)

    logger.info(
        "Outer fold %d | %s: best_thr=%.3f Δsharpe=%.4f model_id=%s",
        outer_fold_id,
        model_type,
        best.threshold,
        best.mean_sharpe_delta,
        best.model_id,
    )

    return TuneResult(
        outer_fold_id=outer_fold_id,
        model_type=model_type,
        best_params=best.params,
        best_threshold=best.threshold,
        best_mean_sharpe_delta=best.mean_sharpe_delta,
        best_complexity_score=best.complexity_score,
        n_inner_folds=len(usable_folds),
        n_candidates=len(all_scores),
    )
