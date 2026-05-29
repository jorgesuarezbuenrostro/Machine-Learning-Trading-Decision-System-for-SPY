"""E9: Feature retention and importance analysis.

Logistic Regression: elastic-net coefficient magnitudes (non-zero only).
Random Forest / LightGBM: single-column permutation importance.

Sign convention (from config/interpretation.yaml):
    delta_metric = baseline_fold_metric - permuted_fold_metric
    positive delta_metric = feature contributes positively to Sharpe
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from spy_v2.thresholding import sharpe_from_returns

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_INTERP_CFG = _REPO_ROOT / "config" / "interpretation.yaml"
_INTERP_HASH = _REPO_ROOT / "config" / "interpretation.yaml.sha256"

_TRADING_DAYS = 252


# ---------------------------------------------------------------------------
# Config lock verification
# ---------------------------------------------------------------------------


def verify_interpretation_config_locked() -> bool:
    """Return True if interpretation.yaml hash matches the locked hash file."""
    if not _INTERP_CFG.exists() or not _INTERP_HASH.exists():
        return False
    actual = hashlib.sha256(_INTERP_CFG.read_bytes()).hexdigest()
    expected = _INTERP_HASH.read_text(encoding="utf-8").strip()
    return actual == expected


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass
class FeatureImportanceRow:
    """Importance for one feature in one fold."""

    fold_id: int
    feature_name: str
    importance: float
    feature_group: str = "unknown"
    model_type: str = "unknown"
    method: str = "unknown"


# ---------------------------------------------------------------------------
# LR coefficient importance
# ---------------------------------------------------------------------------


def lr_coefficient_importance(
    model,
    feature_names: list[str],
    fold_id: int,
) -> list[FeatureImportanceRow]:
    """Extract non-zero elastic-net coefficient magnitudes from a fitted LR model."""
    clf = getattr(model, "_clf", None)
    if clf is None or not hasattr(clf, "coef_"):
        return []

    coef = clf.coef_
    if coef.ndim > 1:
        coef = coef[0]

    rows = []
    for name, c in zip(feature_names, coef):
        if c != 0.0:
            rows.append(
                FeatureImportanceRow(
                    fold_id=fold_id,
                    feature_name=name,
                    importance=float(abs(c)),
                    model_type="logistic_regression",
                    method="elastic_net_coefficient",
                )
            )
    return rows


# ---------------------------------------------------------------------------
# Permutation importance
# ---------------------------------------------------------------------------


def _eval_strategy_sharpe(
    model,
    X: pd.DataFrame,
    spy_returns: pd.Series,
    threshold: float = 0.5,
    vol_target: float = 0.15,
    max_leverage: float = 1.5,
) -> float:
    """Compute vol-targeted strategy Sharpe for a given model and feature matrix."""
    proba = model.predict_proba(X)[:, 1]
    signal = (proba >= threshold).astype(float)
    signal_s = pd.Series(signal, index=spy_returns.index)

    ewm_vol = spy_returns.ewm(halflife=20, min_periods=20).std() * np.sqrt(_TRADING_DAYS)
    ewm_vol = ewm_vol.replace(0, np.nan)
    weight = signal_s * np.minimum(vol_target / ewm_vol, max_leverage)
    weight = weight.fillna(0.0)
    returns = weight * spy_returns
    return sharpe_from_returns(returns)


def permutation_importance(
    model,
    X: pd.DataFrame,
    spy_returns: pd.Series,
    threshold: float = 0.5,
    n_repeats: int = 10,
    random_state: int = 2026,
    fold_id: int = 0,
) -> list[FeatureImportanceRow]:
    """Single-column permutation importance.

    For each feature:
        1. Compute baseline Sharpe.
        2. n_repeats times: shuffle the feature column → compute permuted Sharpe.
        3. delta_metric = baseline - mean(permuted).
        4. Positive delta = feature helps strategy.

    Parameters
    ----------
    model : fitted BaseModel with predict_proba()
    X : pd.DataFrame of test features
    spy_returns : SPY open-to-open returns aligned to X.index
    threshold : signal threshold
    n_repeats : number of permutations per feature
    random_state : seed for reproducibility
    fold_id : outer fold identifier

    Returns
    -------
    list[FeatureImportanceRow]
    """
    rng = np.random.default_rng(random_state)
    baseline = _eval_strategy_sharpe(model, X, spy_returns, threshold)

    if np.isnan(baseline):
        logger.warning("Fold %d: baseline Sharpe is NaN — permutation importance not computed", fold_id)
        return []

    rows = []
    model_type = getattr(model, "model_id", "unknown").split("_")[0]

    for col in X.columns:
        permuted_sharpes = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            X_perm[col] = rng.permutation(X_perm[col].values)
            s = _eval_strategy_sharpe(model, X_perm, spy_returns, threshold)
            permuted_sharpes.append(s)

        valid = [s for s in permuted_sharpes if not np.isnan(s)]
        if not valid:
            delta = float("nan")
        else:
            delta = baseline - float(np.mean(valid))

        rows.append(
            FeatureImportanceRow(
                fold_id=fold_id,
                feature_name=col,
                importance=delta,
                model_type=model_type,
                method="permutation",
            )
        )

    return rows


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def aggregate_importance(rows: list[FeatureImportanceRow]) -> pd.DataFrame:
    """Aggregate importance rows across folds.

    Returns a DataFrame with columns:
        feature_name, mean_importance, std_importance, fold_stability_count,
        feature_group, model_type, method
    """
    if not rows:
        return pd.DataFrame(
            columns=[
                "feature_name",
                "mean_importance",
                "std_importance",
                "fold_stability_count",
                "feature_group",
                "model_type",
                "method",
            ]
        )

    df = pd.DataFrame(
        {
            "fold_id": [r.fold_id for r in rows],
            "feature_name": [r.feature_name for r in rows],
            "importance": [r.importance for r in rows],
            "feature_group": [r.feature_group for r in rows],
            "model_type": [r.model_type for r in rows],
            "method": [r.method for r in rows],
        }
    )

    agg = (
        df.groupby(["feature_name", "feature_group", "model_type", "method"])["importance"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(
            columns={
                "mean": "mean_importance",
                "std": "std_importance",
                "count": "fold_stability_count",
            }
        )
        .sort_values("mean_importance", ascending=False)
    )

    return agg.reset_index(drop=True)
