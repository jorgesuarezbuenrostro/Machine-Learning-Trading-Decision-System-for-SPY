"""Tests for E1: walk-forward split generator (cv.py)."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.cv import (  # noqa: E402
    FoldData,
    InnerFoldData,
    get_fold_data,
    load_walk_forward_folds,
    make_inner_folds,
)
from spy_v2.splits import Fold  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_fold(
    fold_id: int = 0,
    train_start: str = "2021-01-04",
    train_end: str = "2021-06-30",
    embargo_end: str = "2021-07-14",
    test_start: str = "2021-07-15",
    test_end: str = "2021-09-30",
) -> Fold:
    return Fold(
        fold_id=fold_id,
        train_start=date.fromisoformat(train_start),
        train_end=date.fromisoformat(train_end),
        embargo_end=date.fromisoformat(embargo_end),
        test_start=date.fromisoformat(test_start),
        test_end=date.fromisoformat(test_end),
    )


def _make_panel(start: str = "2021-01-04", end: str = "2021-12-31") -> pd.DataFrame:
    idx = pd.date_range(start, end, freq="B")
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "feature_a": rng.standard_normal(len(idx)),
            "feature_b": rng.standard_normal(len(idx)),
            "target": rng.integers(0, 2, len(idx)),
        },
        index=idx,
    )
    return df


# ---------------------------------------------------------------------------
# Fold.to_dict / round-trip
# ---------------------------------------------------------------------------


def test_fold_to_dict_round_trip():
    fold = _make_fold()
    d = fold.to_dict()
    assert d["fold_id"] == 0
    assert d["train_start"] == "2021-01-04"
    assert d["test_end"] == "2021-09-30"


def test_fold_ordering_invariant_enforced():
    with pytest.raises(ValueError):
        Fold(
            fold_id=0,
            train_start=date(2021, 6, 1),
            train_end=date(2021, 1, 1),  # train_end < train_start → invalid
            embargo_end=date(2021, 7, 1),
            test_start=date(2021, 7, 15),
            test_end=date(2021, 9, 30),
        )


# ---------------------------------------------------------------------------
# get_fold_data
# ---------------------------------------------------------------------------


def test_get_fold_data_train_test_no_overlap():
    fold = _make_fold()
    panel = _make_panel()
    fd = get_fold_data(fold, panel, target_col="target")
    assert isinstance(fd, FoldData)
    assert len(fd.X_train) > 0
    assert len(fd.X_test) > 0
    # No overlap between train and test date ranges
    train_dates = set(fd.X_train.index.date)
    test_dates = set(fd.X_test.index.date)
    assert len(train_dates & test_dates) == 0


def test_get_fold_data_holdout_excluded():
    fold = _make_fold(test_end="2021-12-31")
    panel = _make_panel()
    holdout = date(2021, 10, 1)
    fd = get_fold_data(fold, panel, target_col="target", holdout_start=holdout)
    assert all(d < holdout for d in fd.X_test.index.date)


def test_get_fold_data_feature_columns_no_target():
    fold = _make_fold()
    panel = _make_panel()
    fd = get_fold_data(fold, panel, target_col="target")
    assert "target" not in fd.X_train.columns
    assert "target" not in fd.X_test.columns


def test_get_fold_data_y_lengths_match_x():
    fold = _make_fold()
    panel = _make_panel()
    fd = get_fold_data(fold, panel, target_col="target")
    assert len(fd.X_train) == len(fd.y_train)
    assert len(fd.X_test) == len(fd.y_test)


# ---------------------------------------------------------------------------
# make_inner_folds
# ---------------------------------------------------------------------------


def test_make_inner_folds_returns_n_folds():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.standard_normal(100)})
    y = pd.Series(rng.integers(0, 2, 100))
    inner = make_inner_folds(X, y, n_folds=5)
    assert len(inner) == 5


def test_make_inner_folds_no_val_data_in_train():
    n = 50
    X = pd.DataFrame({"a": range(n)})
    y = pd.Series(range(n))
    inner = make_inner_folds(X, y, n_folds=5)
    for fold in inner:
        train_idx = set(fold.X_train["a"].tolist())
        val_idx = set(fold.X_val["a"].tolist())
        assert len(train_idx & val_idx) == 0, f"Overlap in inner fold {fold.inner_fold_id}"


def test_make_inner_folds_train_precedes_val_chronologically():
    n = 100
    X = pd.DataFrame({"a": range(n)})
    y = pd.Series(range(n))
    inner = make_inner_folds(X, y, n_folds=5)
    for fold in inner:
        if len(fold.X_train) > 0 and len(fold.X_val) > 0:
            assert (
                fold.X_train["a"].max() <= fold.X_val["a"].min()
            ), f"Train data is not strictly before val in inner fold {fold.inner_fold_id}"


def test_make_inner_folds_type():
    X = pd.DataFrame({"a": range(50)})
    y = pd.Series(range(50))
    inner = make_inner_folds(X, y, n_folds=5)
    assert all(isinstance(f, InnerFoldData) for f in inner)


# ---------------------------------------------------------------------------
# load_walk_forward_folds round-trip
# ---------------------------------------------------------------------------


def test_load_walk_forward_folds_round_trip(tmp_path):
    folds = [
        _make_fold(fold_id=0),
        _make_fold(
            fold_id=1,
            train_start="2021-01-04",
            train_end="2021-09-30",
            embargo_end="2021-10-14",
            test_start="2021-10-15",
            test_end="2021-12-31",
        ),
    ]
    payload = {
        "config_hash": "abc123",
        "fold_count": len(folds),
        "window_start": "2021-01-04",
        "holdout_start": "2022-01-01",
        "calendar": "NYSE",
        "folds": [f.to_dict() for f in folds],
    }
    (tmp_path / "walk_forward_abc123.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    loaded = load_walk_forward_folds(tmp_path)
    assert len(loaded) == 2
    assert loaded[0].fold_id == 0
    assert loaded[1].fold_id == 1
    assert loaded[0].train_start == date(2021, 1, 4)
