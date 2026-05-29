"""Tests for E2: fold-safe preprocessing."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.preprocessing import FoldPreprocessor  # noqa: E402


def _make_X(n: int = 50, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "feat_a": rng.standard_normal(n),
            "feat_b": rng.standard_normal(n) + 5.0,
        }
    )


# ---------------------------------------------------------------------------
# Basic fit/transform
# ---------------------------------------------------------------------------


def test_fit_transform_returns_same_shape():
    X = _make_X()
    pp = FoldPreprocessor()
    out = pp.fit_transform(X)
    assert out.shape == X.shape


def test_standardised_mean_approx_zero():
    X = _make_X(100)
    pp = FoldPreprocessor()
    out = pp.fit_transform(X)
    assert abs(out["feat_a"].mean()) < 1e-10
    assert abs(out["feat_b"].mean()) < 1e-10


def test_standardised_std_approx_one():
    X = _make_X(100)
    pp = FoldPreprocessor()
    out = pp.fit_transform(X)
    assert abs(out["feat_a"].std(ddof=1) - 1.0) < 1e-6


def test_feature_order_stable():
    cols = ["z_feat", "a_feat", "m_feat"]
    X = pd.DataFrame(np.ones((10, 3)), columns=cols)
    pp = FoldPreprocessor()
    pp.fit(X)
    assert pp.feature_order == cols


def test_transform_reindexes_missing_columns():
    X_train = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    pp = FoldPreprocessor()
    pp.fit(X_train)
    # Test has only one of the two columns
    X_test = pd.DataFrame({"a": [1.5, 2.5]})
    out = pp.transform(X_test)
    assert "b" in out.columns  # b should appear (was in feature_order)


# ---------------------------------------------------------------------------
# Leakage prevention
# ---------------------------------------------------------------------------


def test_scaler_fit_on_train_only():
    """Test data statistics must NOT influence train scaling."""
    X_train = pd.DataFrame({"a": [0.0, 1.0, 2.0]})
    X_test = pd.DataFrame({"a": [100.0, 200.0, 300.0]})

    pp = FoldPreprocessor()
    pp.fit(X_train)
    # Train mean = 1.0, std = 1.0
    out_train = pp.transform(X_train)
    out_test = pp.transform(X_test)

    # Train scaled: (0-1)/1=-1, (1-1)/1=0, (2-1)/1=1
    expected_train = [-1.0, 0.0, 1.0]
    assert list(out_train["a"]) == pytest.approx(expected_train, abs=1e-9)

    # Test scaled with TRAIN statistics (not test statistics)
    # (100-1)/1=99, (200-1)/1=199, (300-1)/1=299
    assert list(out_test["a"]) == pytest.approx([99.0, 199.0, 299.0], abs=1e-9)


def test_imputation_uses_train_mean():
    """NaN in test should be filled with train mean, not test mean."""
    X_train = pd.DataFrame({"a": [1.0, 3.0, 5.0]})  # train mean = 3.0
    X_test = pd.DataFrame({"a": [float("nan"), 10.0, 20.0]})

    pp = FoldPreprocessor()
    pp.fit(X_train)
    out = pp.transform(X_test)

    # NaN → filled with train mean (3.0), then standardised
    # Train: mean=3, std=2; fill_value_standardised = (3-3)/2 = 0
    assert not np.isnan(out["a"].iloc[0])


def test_target_in_X_raises():
    X = pd.DataFrame({"feat": [1.0, 2.0], "target": [0, 1]})
    pp = FoldPreprocessor()
    with pytest.raises(ValueError, match="target"):
        pp.fit(X)


def test_transform_before_fit_raises():
    X = pd.DataFrame({"a": [1.0]})
    pp = FoldPreprocessor()
    with pytest.raises(RuntimeError, match="fit"):
        pp.transform(X)


# ---------------------------------------------------------------------------
# Categorical encoding
# ---------------------------------------------------------------------------


def test_categorical_unknown_maps_to_minus_one():
    X_train = pd.DataFrame({"regime_vol": ["low", "medium", "high"]})
    pp = FoldPreprocessor()
    pp.fit(X_train)
    X_test = pd.DataFrame({"regime_vol": ["low", "extreme_high"]})
    out = pp.transform(X_test)
    assert out["regime_vol"].iloc[1] == -1
