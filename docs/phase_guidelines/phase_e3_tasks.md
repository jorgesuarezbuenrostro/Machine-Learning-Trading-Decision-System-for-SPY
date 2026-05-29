# Phase E3 Task Specifications

## E3-0: V3 Config Lock + Experiment Matrix
- `config/v3/models.yaml` — 3 model families (15 LR + 18 RF + 24 LGB = 57 total combos).
- `config/v3/thresholds.yaml` — threshold_grid [0.50..0.60], tuning cost 10 bps, epsilon 0.02.
- `config/v3/bootstrap.yaml` — n_resamples 10000, block 10, seed 2026, n_random_paths 5000.
- `config/v3/validation.yaml` — inner_cv_folds 5.
- `config/v3/interpretation.yaml` — permutation_importance, n_repeats 10.
- `config/v3/experiment_matrix_v3.yaml` — auto-generated, 8 active headline cells.
- Gate: `python scripts/generate_experiment_matrix_v3.py` runs cleanly; matrix has exactly 8 active cells with feature sets `technical_v3` and `technical_macro_regime_v3`.

## E3-1: Walk-Forward Predictions (--config v3)
- `scripts/run_walk_forward_predictions.py` accepts `--config v3`.
- V3 feature sets: `technical_v3` (27 cols) and `technical_macro_regime_v3` (69 cols).
- Reads from `data/features/v3/`, `data/splits/v3/`, `config/v3/`.
- Writes predictions to `data/results/v3/phase_e3/predictions_<experiment_id>.parquet`.
- Excludes all rows on or after holdout_start (2017-01-01).
- `holdout_access_v3.log` stays empty throughout.
- Gate: `python scripts/run_walk_forward_predictions.py --config v3 --dry-run` shows 6 cells.

## E3-2: V3 Backtests (--config v3)
- `scripts/run_phase_e_backtests.py` accepts `--config v3`.
- Reads from `data/results/v3/phase_e3/predictions_*.parquet`.
- Prices from `data/clean/v3/panel_*.parquet`.
- Writes comparisons to `data/results/v3/phase_e3/comparisons/<experiment_id>.json`.
- Gate: after running, 6 comparison JSON files exist.

## E3-3: Winner Selection (--config v3)
- `scripts/run_winner_selection.py` accepts `--config v3`.
- Reads from `data/results/v3/phase_e3/comparisons/`.
- Writes `config/v3/final_model_spec_v3.yaml`.
- Writes `data/results/v3/phase_e3/model_selection_decision_v3.json`.
- Writes `reports/phase_e3_validation_report.md`.
- `holdout_access_v3.log` stays empty.

## E3-4: Gate + Docs
- `scripts/verify_phase.py --phase E3` exits 0.
- `docs/phase_guidelines/phase_e3_tasks.md` exists.

## E3-5: Run E3 End-to-End + Verify Gate
- Run 6 ML cells with `python scripts/run_walk_forward_predictions.py --config v3`.
- Run `python scripts/run_phase_e_backtests.py --config v3`.
- Run `python scripts/run_winner_selection.py --config v3`.
- `python scripts/verify_phase.py --phase E3` exits 0.
- `holdout_access_v3.log` still empty (0 entries).
