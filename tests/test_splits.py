import hashlib
from datetime import date
from pathlib import Path

import pandas_market_calendars as mcal
import pytest

from spy_v2.config import config_hash, load_config
from spy_v2.splits import Fold, generate_walk_forward_folds, load_folds, write_folds

REPO_ROOT = Path(__file__).parent.parent
CONFIG_DIR = REPO_ROOT / "config"
SPLITS_MODULE = REPO_ROOT / "src" / "spy_v2" / "splits.py"


@pytest.fixture
def cfg():
    return load_config(CONFIG_DIR)


@pytest.fixture
def folds(cfg):
    return generate_walk_forward_folds(cfg.splits, cfg.data.window_start, cfg.data.holdout_start)


# ---------------------------------------------------------------------------
# AC: Fold.__post_init__ rejects invalid orderings
# ---------------------------------------------------------------------------


def test_fold_rejects_train_end_before_train_start():
    with pytest.raises(ValueError):
        Fold(
            fold_id=0,
            train_start=date(2021, 6, 1),
            train_end=date(2021, 1, 29),  # before train_start
            embargo_end=date(2021, 2, 15),
            test_start=date(2021, 2, 16),
            test_end=date(2021, 3, 31),
        )


def test_fold_rejects_embargo_before_train_end():
    with pytest.raises(ValueError):
        Fold(
            fold_id=0,
            train_start=date(2020, 1, 1),
            train_end=date(2021, 1, 29),
            embargo_end=date(2021, 1, 15),  # before train_end
            test_start=date(2021, 2, 16),
            test_end=date(2021, 3, 31),
        )


def test_fold_rejects_test_start_equal_to_embargo_end():
    with pytest.raises(ValueError):
        Fold(
            fold_id=0,
            train_start=date(2020, 1, 1),
            train_end=date(2021, 1, 29),
            embargo_end=date(2021, 2, 16),
            test_start=date(2021, 2, 16),  # equal to embargo_end — must be strictly greater
            test_end=date(2021, 3, 31),
        )


# ---------------------------------------------------------------------------
# AC: generates 12–24 folds for locked config
# ---------------------------------------------------------------------------


def test_fold_count_in_expected_range(folds):
    assert 12 <= len(folds) <= 24, f"Expected 12–24 folds, got {len(folds)}"


# ---------------------------------------------------------------------------
# AC: every fold has embargo_end - train_end >= embargo_days trading days
# ---------------------------------------------------------------------------


def test_embargo_gap_meets_minimum(folds, cfg):
    cal = mcal.get_calendar("NYSE")
    embargo_days = cfg.splits.embargo_days
    for fold in folds:
        schedule = cal.schedule(
            start_date=fold.train_end.isoformat(),
            end_date=fold.embargo_end.isoformat(),
        )
        # Count trading days strictly after train_end, up to and including embargo_end
        gap = sum(1 for ts in schedule.index if ts.date() > fold.train_end)
        assert gap >= embargo_days, f"Fold {fold.fold_id}: embargo gap {gap} < {embargo_days}"


# ---------------------------------------------------------------------------
# AC: no fold test range crosses holdout_start
# ---------------------------------------------------------------------------


def test_no_test_range_crosses_holdout(folds, cfg):
    holdout_start = cfg.data.holdout_start
    for fold in folds:
        assert (
            fold.test_end < holdout_start
        ), f"Fold {fold.fold_id}: test_end {fold.test_end} >= holdout_start {holdout_start}"
        assert fold.test_start < holdout_start


# ---------------------------------------------------------------------------
# AC: consecutive test ranges are non-overlapping
# ---------------------------------------------------------------------------


def test_consecutive_test_ranges_non_overlapping(folds):
    for i in range(len(folds) - 1):
        assert folds[i].test_end < folds[i + 1].test_start, (
            f"Folds {i} and {i + 1}: test_end {folds[i].test_end} "
            f">= next test_start {folds[i + 1].test_start}"
        )


# ---------------------------------------------------------------------------
# AC: write_folds → load_folds round-trips losslessly
# ---------------------------------------------------------------------------


def test_write_load_round_trip(tmp_path, folds, cfg):
    h = config_hash(cfg, SPLITS_MODULE)
    write_folds(folds, tmp_path, h)
    loaded = load_folds(tmp_path, h)
    assert len(loaded) == len(folds)
    for orig, read in zip(folds, loaded):
        assert orig == read


# ---------------------------------------------------------------------------
# AC: all folds share same train_start (expanding window)
# ---------------------------------------------------------------------------


def test_expanding_window_same_train_start(folds, cfg):
    for fold in folds:
        assert fold.train_start == cfg.data.window_start


# ---------------------------------------------------------------------------
# AC: all folds meet min_train_days
# ---------------------------------------------------------------------------


def test_all_folds_meet_min_train_days(folds, cfg):
    cal = mcal.get_calendar("NYSE")
    min_days = cfg.splits.min_train_days
    for fold in folds:
        schedule = cal.schedule(
            start_date=fold.train_start.isoformat(),
            end_date=fold.train_end.isoformat(),
        )
        assert (
            len(schedule) >= min_days
        ), f"Fold {fold.fold_id}: {len(schedule)} training days < {min_days}"


# ---------------------------------------------------------------------------
# AC: write_folds produces bit-identical parquet on repeated writes
# ---------------------------------------------------------------------------


def test_write_folds_is_deterministic(tmp_path, folds, cfg):
    h = config_hash(cfg, SPLITS_MODULE)
    dir1 = tmp_path / "run1"
    dir2 = tmp_path / "run2"
    dir1.mkdir()
    dir2.mkdir()

    write_folds(folds, dir1, h)
    write_folds(folds, dir2, h)

    sha1 = hashlib.sha256((dir1 / f"splits_{h}.parquet").read_bytes()).hexdigest()
    sha2 = hashlib.sha256((dir2 / f"splits_{h}.parquet").read_bytes()).hexdigest()
    assert sha1 == sha2, "write_folds produced different parquet bytes across runs"
