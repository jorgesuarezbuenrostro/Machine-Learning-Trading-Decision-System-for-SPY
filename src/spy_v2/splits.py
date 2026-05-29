from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq

if TYPE_CHECKING:
    from spy_v2.config import SplitsConfig


@dataclass(frozen=True)
class Fold:
    """One outer walk-forward fold.

    Ordering invariant (enforced in __post_init__):
        train_start < train_end < embargo_end < test_start <= test_end
    """

    fold_id: int
    train_start: date
    train_end: date
    embargo_end: date
    test_start: date
    test_end: date

    def __post_init__(self) -> None:
        if not self.train_start < self.train_end:
            raise ValueError(
                f"train_start ({self.train_start}) must be < train_end ({self.train_end})"
            )
        if not self.train_end < self.embargo_end:
            raise ValueError(
                f"train_end ({self.train_end}) must be < embargo_end ({self.embargo_end})"
            )
        if not self.embargo_end < self.test_start:
            raise ValueError(
                f"embargo_end ({self.embargo_end}) must be < test_start ({self.test_start})"
            )
        if not self.test_start <= self.test_end:
            raise ValueError(
                f"test_start ({self.test_start}) must be <= test_end ({self.test_end})"
            )

    def to_dict(self) -> dict:
        return {
            "fold_id": self.fold_id,
            "train_start": self.train_start.isoformat(),
            "train_end": self.train_end.isoformat(),
            "embargo_end": self.embargo_end.isoformat(),
            "test_start": self.test_start.isoformat(),
            "test_end": self.test_end.isoformat(),
        }


def generate_walk_forward_folds(
    cfg: SplitsConfig,
    window_start: date,
    holdout_start: date,
    calendar: str = "NYSE",
) -> list[Fold]:
    """Generate non-overlapping walk-forward folds for the trainable window.

    Folds are bounded by [window_start, holdout_start). The holdout never appears
    in any fold. Each fold's train_start = window_start (expanding window).

    test_end[N] == train_end[N+1] for consecutive folds; the last fold's
    test_end is the last NYSE trading day before holdout_start.
    """
    import pandas_market_calendars as mcal  # noqa: PLC0415

    # All NYSE trading days in the trainable window
    last_trainable = holdout_start - timedelta(days=1)
    cal = mcal.get_calendar(calendar)
    schedule = cal.schedule(
        start_date=window_start.isoformat(),
        end_date=last_trainable.isoformat(),
    )
    td_dates: list[date] = [ts.date() for ts in schedule.index]

    if not td_dates:
        return []

    td_index: dict[date, int] = {d: i for i, d in enumerate(td_dates)}

    def offset(d: date, n: int) -> date | None:
        new_idx = td_index[d] + n
        if 0 <= new_idx < len(td_dates):
            return td_dates[new_idx]
        return None

    # Last NYSE trading day of each month in the trainable window
    monthly_last: dict[tuple[int, int], date] = {}
    for d in td_dates:
        ym = (d.year, d.month)
        monthly_last[ym] = d  # keep updating — ends with the last day of the month
    refit_dates: list[date] = sorted(monthly_last.values())
    refit_set: set[date] = set(refit_dates)

    folds: list[Fold] = []
    fold_id = 0
    i = 0  # index into refit_dates for the current train_end candidate

    while i < len(refit_dates):
        train_end = refit_dates[i]

        # Require at least min_train_days training days (inclusive count from window_start)
        train_days = td_index[train_end] + 1
        if train_days < cfg.min_train_days:
            i += 1
            continue

        # embargo_end: embargo_days trading days after train_end
        embargo_end = offset(train_end, cfg.embargo_days)
        if embargo_end is None:
            break

        # test_start: next trading day after embargo_end
        test_start = offset(embargo_end, 1)
        if test_start is None:
            break

        # test_end: first refit date >= train_end + test_fold_days trading days.
        # Measuring from train_end (not test_start) makes the fold step ≈ test_fold_days,
        # which yields the expected ~12–18 outer folds for the locked config.
        target = offset(train_end, cfg.test_fold_days)
        if target is None:
            # Fewer than test_fold_days days left — use last trading day
            test_end = td_dates[-1]
        else:
            # Find first refit date on or after target
            test_end = next((rd for rd in refit_dates if rd >= target), td_dates[-1])

        if test_start > test_end:
            break

        folds.append(
            Fold(
                fold_id=fold_id,
                train_start=window_start,
                train_end=train_end,
                embargo_end=embargo_end,
                test_start=test_start,
                test_end=test_end,
            )
        )
        fold_id += 1

        # Next fold's train_end = this fold's test_end (non-overlapping advance)
        if test_end not in refit_set:
            break  # last fold ended at td_dates[-1] (non-refit date edge case)
        i = refit_dates.index(test_end)

    return folds


def write_folds(folds: list[Fold], output_dir: Path, config_hash: str) -> Path:
    """Write folds to a parquet file + sidecar JSON under output_dir.

    File: splits_<config_hash>.parquet
    Sidecar: splits_<config_hash>.json

    Writes are deterministic (same folds + same config_hash → bit-identical parquet).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = output_dir / f"splits_{config_hash}.parquet"

    table = pa.table(
        {
            "fold_id": pa.array([f.fold_id for f in folds], type=pa.int32()),
            "train_start": pa.array([f.train_start for f in folds], type=pa.date32()),
            "train_end": pa.array([f.train_end for f in folds], type=pa.date32()),
            "embargo_end": pa.array([f.embargo_end for f in folds], type=pa.date32()),
            "test_start": pa.array([f.test_start for f in folds], type=pa.date32()),
            "test_end": pa.array([f.test_end for f in folds], type=pa.date32()),
        }
    )
    # Strip metadata that varies across runs (e.g. pandas version fingerprint)
    table = table.replace_schema_metadata({})
    pq.write_table(
        table,
        parquet_path,
        compression="none",
        write_statistics=False,
    )

    sidecar = {
        "config_hash": config_hash,
        "fold_count": len(folds),
        "first_train_end": folds[0].train_end.isoformat() if folds else None,
        "last_test_end": folds[-1].test_end.isoformat() if folds else None,
    }
    (output_dir / f"splits_{config_hash}.json").write_text(
        json.dumps(sidecar, indent=2), encoding="utf-8"
    )

    return parquet_path


def load_folds(output_dir: Path, config_hash: str) -> list[Fold]:
    """Load folds from a parquet file written by write_folds."""
    parquet_path = output_dir / f"splits_{config_hash}.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(f"Splits parquet not found: {parquet_path}")

    table = pq.read_table(parquet_path)
    fold_ids = table["fold_id"].to_pylist()
    train_starts = table["train_start"].to_pylist()
    train_ends = table["train_end"].to_pylist()
    embargo_ends = table["embargo_end"].to_pylist()
    test_starts = table["test_start"].to_pylist()
    test_ends = table["test_end"].to_pylist()

    return [
        Fold(
            fold_id=int(fold_ids[idx]),
            train_start=train_starts[idx],
            train_end=train_ends[idx],
            embargo_end=embargo_ends[idx],
            test_start=test_starts[idx],
            test_end=test_ends[idx],
        )
        for idx in range(len(fold_ids))
    ]
