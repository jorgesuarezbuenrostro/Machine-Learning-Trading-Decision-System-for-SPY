# Phase A3 Task Specifications

## A3-0: V3 Branch
- Create git branch `v3-development`.
- Verify all V2 tests pass on the new branch.

## A3-1: DataConfig Extension
- Add `allow_yfinance_move: bool = False` field.
- Update `move_must_be_manual` validator to be a model_validator that checks
  `allow_yfinance_move` before enforcing `__manual__` constraint.
- Tests: `tests/test_config_v3.py` — all pass.

## A3-2: V3 Config Files
- `config/v3/data.yaml` — window 2002-11-13/2020-03-26, holdout 2017-01-01, symbols.
- `config/v3/splits.yaml`, `costs.yaml`, `strategy.yaml` — identical numerics to V2.
- Gate: `load_config(Path("config/v3"))` succeeds without errors.

## A3-3: Script --config Flag
- `ingest_raw.py`, `build_clean.py`, `build_splits.py` all accept `--config v3`.
- Gate: `python scripts/ingest_raw.py --help` shows `--config` option.

## A3-4: data_v3.py
- `build_clean_panel_v3` produces panel with `_V3_COLUMN_ORDER` (15 columns).
- `write_clean_panel_v3` / `load_clean_panel_v3` round-trip bit-identically.
- `load_final_holdout_panel_v3` wrapped with `@look_once("final_holdout_v3")`.
- Tests: `tests/test_data_v3.py` — all pass.

## A3-5: Integrity Infrastructure
- `data/results/holdout_access_v3.log` exists, is empty, is git-tracked.

## A3-6: ^MOVE Quality Gate (data ingestion)
- After running `python scripts/ingest_raw.py --config v3`:
  - ^MOVE snapshot exists under `data/raw/yfinance/^MOVE/`.
  - Gap count ≤ 50 rows (i.e., fewer than 10 weeks of missing data over 20+ years).
  - Rows ≥ 5000 (confirms adequate coverage from 2002-11-12 to present).
- Gate report: written to `reports/phase_a3_move_quality.md`.

## A3-7: Run Full V3 Pipeline
- `python scripts/ingest_raw.py --config v3` — all 6 symbols + DGS10 ingested.
- `python scripts/build_clean.py --config v3` — panel written to `data/clean/v3/`.
- `python scripts/build_splits.py --config v3` — splits written to `data/splits/v3/`.

## A3-8: A3 Gate
- `python scripts/verify_phase.py --phase A3` exits 0.
- Panel rows in [4300, 4500] (training window 2002-11-13 → 2016-12-31).
- Panel has exactly 15 columns matching `_V3_COLUMN_ORDER`.
- `data/results/holdout_access_v3.log` contains 0 records.
- `data/results/holdout_access.log` (V2) unchanged (still exactly 1 record).
