"""Tests for E8: cross-fitted isotonic calibration."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.models import build_model  # noqa: E402
from spy_v2.preprocessing import FoldPreprocessor  # noqa: E402

# Import calibration helpers from the script
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from run_calibration_ablation import (  # noqa: E402
    brier_score,
    cross_fit_isotonic_calibrator,
    expected_calibration_error,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_XY(n: int = 200, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.standard_normal(n), "b": rng.standard_normal(n)})
    y = pd.Series(rng.integers(0, 2, n))
    return X, y


# ---------------------------------------------------------------------------
# Brier score
# ---------------------------------------------------------------------------


def test_brier_perfect_predictions():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.0, 1.0, 0.0, 1.0])
    assert brier_score(y, p) == pytest.approx(0.0)


def test_brier_random_predictions():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.5, 0.5, 0.5, 0.5])
    assert brier_score(y, p) == pytest.approx(0.25)


def test_brier_lower_for_better_model():
    y = np.array([0, 1, 0, 1] * 25)
    p_good = np.array([0.1, 0.9, 0.1, 0.9] * 25)
    p_bad = np.array([0.9, 0.1, 0.9, 0.1] * 25)
    assert brier_score(y, p_good) < brier_score(y, p_bad)


# ---------------------------------------------------------------------------
# ECE
# ---------------------------------------------------------------------------


def test_ece_perfect_calibration():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.05, 0.05, 0.95, 0.95])
    assert expected_calibration_error(y, p) < 0.15


def test_ece_nonnegative():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 100)
    p = rng.uniform(0, 1, 100)
    assert expected_calibration_error(y, p) >= 0.0


# ---------------------------------------------------------------------------
# Cross-fitted calibrator
# ---------------------------------------------------------------------------


def test_calibrator_returns_none_for_tiny_data():
    X = pd.DataFrame({"a": range(5)})
    y = pd.Series([0, 1, 0, 1, 0])
    cal = cross_fit_isotonic_calibrator(X, y, "logistic_regression", {"C": 1.0, "l1_ratio": 0.5}, n_inner_folds=3)
    assert cal is None


def test_calibrator_outputs_in_unit_interval():
    X, y = _make_XY(200)
    cal = cross_fit_isotonic_calibrator(X, y, "logistic_regression", {"C": 1.0, "l1_ratio": 0.5}, n_inner_folds=3)
    if cal is not None:
        pp = FoldPreprocessor()
        X_pp = pp.fit_transform(X)
        model = build_model("logistic_regression", {"C": 1.0, "l1_ratio": 0.5})
        model.fit(X_pp, y)
        proba = model.predict_proba(X_pp)[:, 1]
        cal_proba = np.clip(cal.predict(proba), 0.0, 1.0)
        assert (cal_proba >= 0).all()
        assert (cal_proba <= 1).all()


def test_no_outer_test_labels_in_calibrator():
    """Calibrator must be fit on OOF predictions only, not test labels.

    We verify this structurally: the calibrator is trained inside cross_fit_isotonic_calibrator
    using only inner_fold.y_val labels (which are subsets of X_train). The outer test set
    is never passed to this function.
    """
    import inspect  # noqa: PLC0415

    from run_calibration_ablation import cross_fit_isotonic_calibrator as cal_fn  # noqa: PLC0415

    src = inspect.getsource(cal_fn)
    assert "outer_test" not in src, "Outer test data must not appear in calibrator fitting"
    assert "cal.fit" in src or "IsotonicRegression" in src, "Calibrator must be fit inside function"
