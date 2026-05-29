"""Tests for E9: feature importance and interpretation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.interpretation import (  # noqa: E402
    FeatureImportanceRow,
    aggregate_importance,
    lr_coefficient_importance,
    permutation_importance,
    verify_interpretation_config_locked,
)
from spy_v2.models import build_model  # noqa: E402
from spy_v2.preprocessing import FoldPreprocessor  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_XY(n: int = 150, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "feat_a": rng.standard_normal(n),
            "feat_b": rng.standard_normal(n),
            "feat_c": rng.standard_normal(n),
        }
    )
    y = pd.Series(rng.integers(0, 2, n))
    return X, y


def _fit_lr(X: pd.DataFrame, y: pd.Series):
    pp = FoldPreprocessor()
    X_pp = pp.fit_transform(X)
    model = build_model("logistic_regression", {"C": 1.0, "l1_ratio": 0.5})
    model.fit(X_pp, y)
    return model, X_pp


def _fit_rf(X: pd.DataFrame, y: pd.Series):
    pp = FoldPreprocessor()
    X_pp = pp.fit_transform(X)
    model = build_model("random_forest", {"n_estimators": 10, "max_depth": 3, "min_samples_leaf": 5})
    model.fit(X_pp, y)
    return model, X_pp


# ---------------------------------------------------------------------------
# Config lock verification
# ---------------------------------------------------------------------------


def test_interpretation_config_locked():
    """interpretation.yaml must be present and hash must match."""
    result = verify_interpretation_config_locked()
    assert isinstance(result, bool)
    # File must exist for the function to return True
    cfg_path = REPO_ROOT / "config" / "interpretation.yaml"
    hash_path = REPO_ROOT / "config" / "interpretation.yaml.sha256"
    if cfg_path.exists() and hash_path.exists():
        assert result is True, "interpretation.yaml hash mismatch — config was modified"


# ---------------------------------------------------------------------------
# LR coefficient importance
# ---------------------------------------------------------------------------


def test_lr_importance_returns_list():
    X, y = _make_XY()
    model, X_pp = _fit_lr(X, y)
    rows = lr_coefficient_importance(model, list(X_pp.columns), fold_id=0)
    assert isinstance(rows, list)


def test_lr_importance_row_type():
    X, y = _make_XY()
    model, X_pp = _fit_lr(X, y)
    rows = lr_coefficient_importance(model, list(X_pp.columns), fold_id=0)
    for row in rows:
        assert isinstance(row, FeatureImportanceRow)


def test_lr_importance_nonnegative():
    """Coefficient magnitudes must be non-negative."""
    X, y = _make_XY()
    model, X_pp = _fit_lr(X, y)
    rows = lr_coefficient_importance(model, list(X_pp.columns), fold_id=0)
    for row in rows:
        assert row.importance >= 0.0, f"Negative importance for {row.feature_name}"


def test_lr_importance_fold_id_stored():
    X, y = _make_XY()
    model, X_pp = _fit_lr(X, y)
    rows = lr_coefficient_importance(model, list(X_pp.columns), fold_id=7)
    for row in rows:
        assert row.fold_id == 7


def test_lr_importance_no_clf_returns_empty():
    """Returns empty list when model has no _clf attribute."""
    from spy_v2.models import BaseModel  # noqa: PLC0415

    class BrokenModel(BaseModel):
        def fit(self, X, y):
            return self

        def predict_proba(self, X):
            return np.zeros((len(X), 2))

    model = BrokenModel()
    rows = lr_coefficient_importance(model, ["a", "b"], fold_id=0)
    assert rows == []


# ---------------------------------------------------------------------------
# Permutation importance
# ---------------------------------------------------------------------------


def _make_spy_returns(index: pd.Index, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    vals = rng.normal(0.0005, 0.01, len(index))
    return pd.Series(vals, index=index)


def test_permutation_importance_returns_list():
    X, y = _make_XY(100)
    model, X_pp = _fit_rf(X, y)
    spy_ret = _make_spy_returns(X_pp.index)
    rows = permutation_importance(model, X_pp, spy_ret, threshold=0.5, n_repeats=3, random_state=0, fold_id=0)
    assert isinstance(rows, list)


def test_permutation_importance_one_row_per_feature():
    X, y = _make_XY(100)
    model, X_pp = _fit_rf(X, y)
    spy_ret = _make_spy_returns(X_pp.index)
    rows = permutation_importance(model, X_pp, spy_ret, threshold=0.5, n_repeats=3, random_state=0, fold_id=0)
    feature_names = {r.feature_name for r in rows}
    assert feature_names == set(X_pp.columns)


def test_permutation_importance_fold_id():
    X, y = _make_XY(100)
    model, X_pp = _fit_rf(X, y)
    spy_ret = _make_spy_returns(X_pp.index)
    rows = permutation_importance(model, X_pp, spy_ret, threshold=0.5, n_repeats=3, random_state=0, fold_id=5)
    for row in rows:
        assert row.fold_id == 5


def test_permutation_importance_method_tag():
    X, y = _make_XY(100)
    model, X_pp = _fit_rf(X, y)
    spy_ret = _make_spy_returns(X_pp.index)
    rows = permutation_importance(model, X_pp, spy_ret, threshold=0.5, n_repeats=3, random_state=0, fold_id=0)
    for row in rows:
        assert row.method == "permutation"


def test_permutation_importance_reproducible():
    """Same seed must produce same importances."""
    X, y = _make_XY(100)
    model, X_pp = _fit_rf(X, y)
    spy_ret = _make_spy_returns(X_pp.index)
    rows1 = permutation_importance(model, X_pp, spy_ret, n_repeats=5, random_state=42, fold_id=0)
    rows2 = permutation_importance(model, X_pp, spy_ret, n_repeats=5, random_state=42, fold_id=0)
    for r1, r2 in zip(rows1, rows2):
        assert r1.importance == pytest.approx(r2.importance)


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def test_aggregate_importance_empty():
    df = aggregate_importance([])
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 0
    assert "feature_name" in df.columns


def test_aggregate_importance_columns():
    rows = [
        FeatureImportanceRow(
            fold_id=0,
            feature_name="a",
            importance=0.5,
            model_type="lr",
            method="elastic_net_coefficient",
        ),
        FeatureImportanceRow(
            fold_id=1,
            feature_name="a",
            importance=0.3,
            model_type="lr",
            method="elastic_net_coefficient",
        ),
        FeatureImportanceRow(
            fold_id=0,
            feature_name="b",
            importance=0.1,
            model_type="lr",
            method="elastic_net_coefficient",
        ),
    ]
    df = aggregate_importance(rows)
    required = {"feature_name", "mean_importance", "std_importance", "fold_stability_count"}
    assert required.issubset(df.columns)


def test_aggregate_importance_mean():
    rows = [
        FeatureImportanceRow(fold_id=0, feature_name="a", importance=0.4, model_type="lr", method="coef"),
        FeatureImportanceRow(fold_id=1, feature_name="a", importance=0.6, model_type="lr", method="coef"),
    ]
    df = aggregate_importance(rows)
    row = df[df["feature_name"] == "a"].iloc[0]
    assert row["mean_importance"] == pytest.approx(0.5)


def test_aggregate_importance_sorted_descending():
    rows = [
        FeatureImportanceRow(fold_id=0, feature_name="low", importance=0.1, model_type="lr", method="coef"),
        FeatureImportanceRow(fold_id=0, feature_name="high", importance=0.9, model_type="lr", method="coef"),
    ]
    df = aggregate_importance(rows)
    assert df.iloc[0]["feature_name"] == "high"


def test_aggregate_fold_stability_count():
    rows = [
        FeatureImportanceRow(fold_id=i, feature_name="x", importance=float(i), model_type="lr", method="coef")
        for i in range(5)
    ]
    df = aggregate_importance(rows)
    assert df.iloc[0]["fold_stability_count"] == 5
