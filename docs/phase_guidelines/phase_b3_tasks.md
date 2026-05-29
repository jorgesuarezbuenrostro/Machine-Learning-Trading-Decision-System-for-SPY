# Phase B3 Task Specifications

## B3-0: --config v3 for run_null_benchmarks.py
- `scripts/run_null_benchmarks.py` accepts `--config v3`.
- When V3: loads panel from `data/clean/v3/`, checks holdout_start=2017-01-01,
  writes artifacts to `data/results/v3/null_benchmarks_<hash>/`.
- Guards both holdout logs (V2 stays at 1 record; V3 stays at 0 records).
- Sanity checks: vol_target_BH Sharpe in (-3, 4), ann_vol in (0.05, 0.20).

## B3-1: verify_phase.py --phase B3 gate
- `task_b3_integrity`: V3 holdout log still empty; V2 holdout log still 1 record.
- `task_b3_artifacts`: `data/results/v3/null_benchmarks_*/` exists with manifest.json,
  comparison.json, and results for 3 nulls.

## B3-2: Run V3 null benchmarks
- `python scripts/run_null_benchmarks.py --config v3` completes without error.
- `python scripts/verify_phase.py --phase B3` exits 0 (all PASS).
- `python scripts/verify_phase.py --phase A3` still exits 0 (A3 gate unchanged).
