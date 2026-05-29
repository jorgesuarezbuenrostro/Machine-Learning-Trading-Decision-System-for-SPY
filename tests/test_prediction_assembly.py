"""Tests for E5: OOS prediction assembly."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.cv import get_fold_data  # noqa: E402
from spy_v2.experiments import tune_model_on_outer_fold  # noqa: E402
from spy_v2.models import build_model  # noqa: E402
from spy_v2.preprocessing import FoldPreprocessor  # noqa: E402
from spy_v2.splits import Fold  # noqa: E402

# ---------------------------------------------------------------------------
# Helper: minimal panel + fold
# ---------------------------------------------------------------------------


def _make_panel(n: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-04", periods=n, freq="B")
    base = 400.0
    spy_open = base * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    df = pd.DataFrame(
        {
            "feat_a": rng.standard_normal(n),
            "feat_b": rng.standard_normal(n),
            "spy_open": spy_open,
            "target": rng.integers(0, 2, n),
        },
        index=idx,
    )
    return df


def _make_fold(n_train: int = 200, n_test: int = 60, panel: pd.DataFrame | None = None) -> Fold:
    if panel is None:
        panel = _make_panel()
    dates = panel.index
    train_end_idx = n_train - 1
    embargo_end_idx = train_end_idx + 5
    test_start_idx = embargo_end_idx + 1
    test_end_idx = test_start_idx + n_test - 1
    return Fold(
        fold_id=0,
        train_start=dates[0].date(),
        train_end=dates[train_end_idx].date(),
        embargo_end=dates[embargo_end_idx].date(),
        test_start=dates[test_start_idx].date(),
        test_end=dates[min(test_end_idx, len(dates) - 1)].date(),
    )


# ---------------------------------------------------------------------------
# Core prediction assembly logic
# ---------------------------------------------------------------------------


def _run_one_fold_prediction(panel, fold, model_type="logistic_regression") -> pd.DataFrame:
    """Run the prediction assembly for one fold (mirrors run_walk_forward_predictions logic)."""
    feature_cols = ["feat_a", "feat_b"]
    fold_panel = panel[feature_cols + ["target"]].copy()
    fold_data = get_fold_data(fold, fold_panel, target_col="target")

    spy_prices_train = panel["spy_open"].reindex(fold_data.X_train.index)

    tune_result = tune_model_on_outer_fold(
        model_type=model_type,
        X_outer_train=fold_data.X_train,
        y_outer_train=fold_data.y_train,
        spy_prices_outer_train=spy_prices_train,
        inner_cv_folds=2,
        threshold_grid=[0.50, 0.55],
        outer_fold_id=0,
    )

    pp = FoldPreprocessor()
    X_train_pp = pp.fit_transform(fold_data.X_train)
    X_test_pp = pp.transform(fold_data.X_test)

    model = build_model(model_type, tune_result.best_params)
    model.fit(X_train_pp, fold_data.y_train)
    proba = model.predict_proba(X_test_pp)[:, 1]

    rows = []
    for i, (idx, p_up) in enumerate(zip(fold_data.X_test.index, proba)):
        rows.append(
            {
                "date": idx,
                "y_true": int(fold_data.y_test.iloc[i]),
                "p_up": float(p_up),
                "model": model_type,
                "feature_set": "technical",
                "fold_id": fold.fold_id,
                "threshold": tune_result.best_threshold,
                "hyperparameter_hash": "test_hash",
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_predictions_not_from_training_data():
    """Every prediction date must fall after fold.train_end (no train-set predictions)."""
    panel = _make_panel()
    fold = _make_fold(panel=panel)
    df = _run_one_fold_prediction(panel, fold)

    train_end = fold.train_end
    pred_dates = pd.to_datetime(df["date"]).dt.date
    assert all(d > train_end for d in pred_dates), "Prediction dates overlap with training period"


def test_predictions_required_columns():
    panel = _make_panel()
    fold = _make_fold(panel=panel)
    df = _run_one_fold_prediction(panel, fold)

    required = {
        "date",
        "y_true",
        "p_up",
        "model",
        "feature_set",
        "fold_id",
        "threshold",
        "hyperparameter_hash",
    }
    assert required.issubset(set(df.columns)), f"Missing: {required - set(df.columns)}"


def test_p_up_in_unit_interval():
    panel = _make_panel()
    fold = _make_fold(panel=panel)
    df = _run_one_fold_prediction(panel, fold)
    assert (df["p_up"] >= 0).all()
    assert (df["p_up"] <= 1).all()


def test_no_duplicate_dates():
    panel = _make_panel()
    fold = _make_fold(panel=panel)
    df = _run_one_fold_prediction(panel, fold)
    assert not df["date"].duplicated().any(), "Duplicate prediction dates"


def test_holdout_dates_excluded():
    """Test that a holdout_start cutoff is respected by get_fold_data."""
    panel = _make_panel(500)
    fold = _make_fold(panel=panel, n_train=200, n_test=200)
    holdout_date = panel.index[250].date()

    feature_cols = ["feat_a", "feat_b"]
    fold_panel = panel[feature_cols + ["target"]].copy()
    fold_data = get_fold_data(fold, fold_panel, target_col="target", holdout_start=holdout_date)

    test_dates = fold_data.X_test.index.date
    assert all(d < holdout_date for d in test_dates)
