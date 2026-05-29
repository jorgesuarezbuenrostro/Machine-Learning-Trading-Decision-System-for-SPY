"""E1: Walk-forward split management for Phase E.

Wraps the Phase A splits infrastructure to produce the walk-forward folds used
by the experiment matrix. Provides:

- generate_phase_e_folds():  entry-point that writes walk_forward_<hash>.json
- make_inner_folds():        5-fold inner-CV split within an outer training window
- FoldData:                  named container for (X_train, y_train, X_test, y_test)
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from spy_v2.splits import Fold, generate_walk_forward_folds, load_folds

logger = logging.getLogger(__name__)

_SPLITS_DIR_NAME = "splits"


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------


@dataclass
class FoldData:
    """Train/test arrays for one outer fold."""

    fold_id: int
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series

    def __post_init__(self) -> None:
        if len(self.X_train) != len(self.y_train):
            raise ValueError("X_train and y_train length mismatch")
        if len(self.X_test) != len(self.y_test):
            raise ValueError("X_test and y_test length mismatch")


@dataclass
class InnerFoldData:
    """Train/validation arrays for one inner CV fold."""

    fold_id: int
    inner_fold_id: int
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series


# ---------------------------------------------------------------------------
# Fold generation
# ---------------------------------------------------------------------------


def generate_phase_e_folds(
    splits_cfg,
    data_cfg,
    output_dir: Path,
    calendar: str = "NYSE",
) -> list[Fold]:
    """Generate walk-forward folds and persist them to output_dir.

    Writes:
        data/splits/walk_forward_<config_hash>.json

    Returns the list of Fold objects.
    """
    folds = generate_walk_forward_folds(
        cfg=splits_cfg,
        window_start=data_cfg.window_start,
        holdout_start=data_cfg.holdout_start,
        calendar=calendar,
    )

    cfg_hash = _folds_hash(folds)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"walk_forward_{cfg_hash}.json"

    payload = {
        "config_hash": cfg_hash,
        "fold_count": len(folds),
        "window_start": data_cfg.window_start.isoformat(),
        "holdout_start": data_cfg.holdout_start.isoformat(),
        "calendar": calendar,
        "folds": [f.to_dict() for f in folds],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    logger.info(
        "Wrote %d walk-forward folds → %s",
        len(folds),
        json_path.relative_to(output_dir.parent),
    )
    return folds


def _folds_hash(folds: list[Fold]) -> str:
    """Stable hash over fold boundary dates."""
    canonical = json.dumps([f.to_dict() for f in folds], sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Data extraction
# ---------------------------------------------------------------------------


def get_fold_data(
    fold: Fold,
    panel: pd.DataFrame,
    target_col: str = "target",
    holdout_start: date | None = None,
) -> FoldData:
    """Extract train/test DataFrames for one outer fold.

    Enforces that no test row is >= holdout_start (if provided).
    """
    panel = panel.copy()
    panel.index = pd.to_datetime(panel.index)

    train_mask = (panel.index.date >= fold.train_start) & (panel.index.date <= fold.train_end)
    test_mask = (panel.index.date >= fold.test_start) & (panel.index.date <= fold.test_end)

    if holdout_start is not None:
        test_mask = test_mask & (panel.index.date < holdout_start)

    train_df = panel.loc[train_mask]
    test_df = panel.loc[test_mask]

    feature_cols = [c for c in panel.columns if c != target_col]

    return FoldData(
        fold_id=fold.fold_id,
        X_train=train_df[feature_cols],
        y_train=train_df[target_col],
        X_test=test_df[feature_cols],
        y_test=test_df[target_col],
    )


# ---------------------------------------------------------------------------
# Inner-CV split
# ---------------------------------------------------------------------------


def make_inner_folds(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_folds: int = 5,
    outer_fold_id: int = 0,
) -> list[InnerFoldData]:
    """Split outer train into n_folds chronological inner folds.

    Chronological split: fold k uses rows [:split_k] for training and
    rows [split_k:split_{k+1}] for validation. This preserves time order
    and never shuffles.

    Returns a list of InnerFoldData, one per inner fold.
    """
    n = len(X_train)
    if n < n_folds * 2:
        raise ValueError(f"Too few training samples ({n}) for {n_folds} inner folds")

    fold_size = n // n_folds
    inner_folds: list[InnerFoldData] = []

    for k in range(n_folds):
        val_start = k * fold_size
        val_end = (k + 1) * fold_size if k < n_folds - 1 else n

        # Training uses all rows BEFORE val_start (strictly temporal)
        train_end = val_start  # may be 0 for first inner fold → empty train

        X_tr = X_train.iloc[:train_end]
        y_tr = y_train.iloc[:train_end]
        X_val = X_train.iloc[val_start:val_end]
        y_val = y_train.iloc[val_start:val_end]

        inner_folds.append(
            InnerFoldData(
                fold_id=outer_fold_id,
                inner_fold_id=k,
                X_train=X_tr,
                y_train=y_tr,
                X_val=X_val,
                y_val=y_val,
            )
        )

    return inner_folds


# ---------------------------------------------------------------------------
# Load persisted folds
# ---------------------------------------------------------------------------


def load_walk_forward_folds(splits_dir: Path) -> list[Fold]:
    """Load walk-forward folds from splits_dir.

    Tries in order:
      1. walk_forward_*.json  (written by generate_phase_e_folds — full fold data)
      2. splits_*.parquet     (written by build_splits.py via splits.write_folds)
    """
    # Try walk_forward_*.json first
    json_files = sorted(splits_dir.glob("walk_forward_*.json"))
    if json_files:
        payload = json.loads(json_files[-1].read_text(encoding="utf-8"))
        folds = []
        for fd in payload["folds"]:
            folds.append(
                Fold(
                    fold_id=fd["fold_id"],
                    train_start=date.fromisoformat(fd["train_start"]),
                    train_end=date.fromisoformat(fd["train_end"]),
                    embargo_end=date.fromisoformat(fd["embargo_end"]),
                    test_start=date.fromisoformat(fd["test_start"]),
                    test_end=date.fromisoformat(fd["test_end"]),
                )
            )
        return folds

    # Fall back to splits_*.parquet (build_splits.py output)
    parquet_files = sorted(splits_dir.glob("splits_*.parquet"))
    if parquet_files:
        # Derive config_hash from the most-recent parquet filename
        cfg_hash = parquet_files[-1].stem[len("splits_") :]
        return load_folds(splits_dir, cfg_hash)

    raise FileNotFoundError(f"No walk_forward_*.json or splits_*.parquet found in {splits_dir}")
