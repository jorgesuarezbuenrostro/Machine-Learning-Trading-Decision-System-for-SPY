"""Tests for E3: model wrappers and grid counts."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.models import (  # noqa: E402
    LightGBMModel,
    LogisticRegressionModel,
    RandomForestModel,
    build_model,
    enumerate_lgb_grid,
    enumerate_lr_grid,
    enumerate_rf_grid,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_XY(n: int = 100, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "a": rng.standard_normal(n),
            "b": rng.standard_normal(n),
        }
    )
    y = pd.Series(rng.integers(0, 2, n))
    return X, y


# ---------------------------------------------------------------------------
# Grid counts (exact)
# ---------------------------------------------------------------------------


def test_lr_grid_exactly_15():
    assert len(enumerate_lr_grid()) == 15


def test_rf_grid_exactly_18():
    assert len(enumerate_rf_grid()) == 18


def test_lgb_grid_exactly_24():
    assert len(enumerate_lgb_grid()) == 24


def test_lr_grid_no_duplicates():
    combos = enumerate_lr_grid()
    unique = {tuple(sorted(c.items())) for c in combos}
    assert len(unique) == len(combos)


def test_rf_grid_no_duplicates():
    combos = enumerate_rf_grid()
    unique = {tuple(sorted((k, v) for k, v in c.items() if v is not None)) for c in combos}
    assert len(unique) == len(combos)


# ---------------------------------------------------------------------------
# Logistic Regression
# ---------------------------------------------------------------------------


def test_lr_fit_predict_proba_shape():
    X, y = _make_XY()
    m = LogisticRegressionModel(C=1.0, l1_ratio=0.5)
    m.fit(X, y)
    proba = m.predict_proba(X)
    assert proba.shape == (len(X), 2)


def test_lr_proba_in_unit_interval():
    X, y = _make_XY()
    m = LogisticRegressionModel()
    m.fit(X, y)
    proba = m.predict_proba(X)
    assert (proba >= 0).all()
    assert (proba <= 1).all()


def test_lr_proba_rows_sum_to_one():
    X, y = _make_XY()
    m = LogisticRegressionModel()
    m.fit(X, y)
    proba = m.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_lr_complexity_score_nonneg():
    X, y = _make_XY()
    m = LogisticRegressionModel(C=0.1, l1_ratio=1.0)
    m.fit(X, y)
    assert m.complexity_score() >= 0


def test_lr_not_fitted_raises():
    m = LogisticRegressionModel()
    X, _ = _make_XY(5)
    with pytest.raises(RuntimeError):
        m.predict_proba(X)


# ---------------------------------------------------------------------------
# Random Forest
# ---------------------------------------------------------------------------


def test_rf_fit_predict_proba_shape():
    X, y = _make_XY()
    m = RandomForestModel(n_estimators=10, max_depth=3)
    m.fit(X, y)
    proba = m.predict_proba(X)
    assert proba.shape == (len(X), 2)


def test_rf_proba_in_unit_interval():
    X, y = _make_XY()
    m = RandomForestModel(n_estimators=10)
    m.fit(X, y)
    proba = m.predict_proba(X)
    assert (proba >= 0).all()
    assert (proba <= 1).all()


def test_rf_complexity_score_none_depth():
    m = RandomForestModel(n_estimators=100, max_depth=None)
    assert m.complexity_score() == 100 * 30


def test_rf_complexity_score_fixed_depth():
    m = RandomForestModel(n_estimators=100, max_depth=5)
    assert m.complexity_score() == 100 * 5


# ---------------------------------------------------------------------------
# LightGBM
# ---------------------------------------------------------------------------


def test_lgb_fit_predict_proba_shape():
    X, y = _make_XY()
    m = LightGBMModel(n_estimators=10, num_leaves=4)
    m.fit(X, y)
    proba = m.predict_proba(X)
    assert proba.shape == (len(X), 2)


def test_lgb_proba_in_unit_interval():
    X, y = _make_XY()
    m = LightGBMModel(n_estimators=10, num_leaves=4)
    m.fit(X, y)
    proba = m.predict_proba(X)
    assert (proba >= 0).all()
    assert (proba <= 1).all()


def test_lgb_complexity_score():
    m = LightGBMModel(n_estimators=100, num_leaves=31)
    assert m.complexity_score() == 100 * 31


# ---------------------------------------------------------------------------
# build_model factory
# ---------------------------------------------------------------------------


def test_build_model_lr():
    m = build_model("logistic_regression", {"C": 0.1, "l1_ratio": 0.5})
    assert isinstance(m, LogisticRegressionModel)


def test_build_model_rf():
    m = build_model("random_forest", {"n_estimators": 50, "max_depth": 5, "min_samples_leaf": 1})
    assert isinstance(m, RandomForestModel)


def test_build_model_lgb():
    m = build_model("lightgbm", {"n_estimators": 50, "num_leaves": 15, "learning_rate": 0.05})
    assert isinstance(m, LightGBMModel)


def test_build_model_unknown_raises():
    with pytest.raises(ValueError):
        build_model("neural_network", {})
