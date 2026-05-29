Phase E Final — Modeling, Walk-Forward Validation, Strategy Selection

Project: DAMO-699 Capstone — SPY Trading Decision System V2
Phase: E — Model Development and Validation
Depends on: Phases A–D
Exit gate: python scripts/verify_phase.py --phase E
Critical rule: no final holdout access.

E0 — Pre-registration config lock

Goal. Lock all experiment configs before predictions.

Inputs

config/phase_d_scope.yaml
data/results/phase_d/sentiment_approval.json
Phase C feature audit
Master decision log

Outputs

config/models.yaml
config/experiment_matrix.yaml
config/thresholds.yaml
config/bootstrap.yaml
config/validation.yaml
config/interpretation.yaml
reports/phase_e_preregistration.md

Acceptance criteria

experiment_matrix.yaml is generated automatically.
If sentiment_approved = true, full 15-cell matrix is generated.
If false, reduced matrix is generated.
Manual editing after E0 is prohibited.
interpretation.yaml is hash-locked from E0 through Phase F.
config/bootstrap.yaml contains:
method: stationary_block_bootstrap
block_length: 10
n_resamples: 10000
bootstrap_seed: 2026
random_null_seed: 202603
config/validation.yaml contains:
inner_cv_folds: 5
config/thresholds.yaml contains:
threshold_grid: [0.50, 0.525, 0.55, 0.575, 0.60]
threshold_tuning_cost_bps: 10
epsilon_sharpe_tie: 0.02

Verification

python scripts/generate_experiment_matrix.py
python scripts/verify_phase.py --task E0
E1 — Walk-forward split generator

Goal. Generate expanding-window splits with embargo.

Inputs

Feature panel
config/validation.yaml
Holdout start date

Outputs

src/spy_v2/cv.py
data/splits/walk_forward_<config_hash>.json
tests/test_cv_walk_forward.py

Acceptance criteria

Expanding-window folds.
Approximately 12–18 outer folds.
Approximately 3-month test windows.
10-trading-day embargo.
No train/test overlap.
No row >= holdout_start.
Deterministic.

Verification

pytest tests/test_cv_walk_forward.py -v
python scripts/verify_phase.py --task E1
E2 — Fold-safe preprocessing

Goal. Prevent preprocessing leakage.

Inputs

Feature panel
Feature groups
Regime categorical columns

Outputs

src/spy_v2/preprocessing.py
tests/test_preprocessing.py

Acceptance criteria

Scaler fit only on train fold.
Encoder fit only on train fold.
Missing-value imputation learned from train fold only.
Target excluded.
Feature order stable.
Unknown categories handled deterministically.
Test catches full-sample-scaling leakage.

Verification

pytest tests/test_preprocessing.py -v
python scripts/verify_phase.py --task E2
E3 — Model wrappers and grids

Goal. Implement common model interface.

Inputs

config/models.yaml
Fold data

Outputs

src/spy_v2/models.py
tests/test_models.py

Acceptance criteria

Models expose fit() and predict_proba().
Probabilities finite and in [0, 1].
Seeds fixed.
No adaptive search.
Unit tests assert exact grid counts:
elastic-net logistic: 15;
random forest: 18;
LightGBM: 24.

Verification

pytest tests/test_models.py -v
python scripts/verify_phase.py --task E3
E4 — Inner-CV tuning

Goal. Tune hyperparameters and threshold inside outer-train only.

Inputs

Outer train fold
inner_cv_folds = 5
config/models.yaml
config/thresholds.yaml

Outputs

src/spy_v2/thresholding.py
src/spy_v2/experiments.py
tests/test_inner_tuning.py

Acceptance criteria

Objective:
maximize mean inner-CV net Sharpe difference vs vol-targeted buy-and-hold at 10 bps
Threshold grid locked.
Tie band: epsilon_sharpe_tie = 0.02.
Tie-breakers:
lower max drawdown;
lower turnover;
lower hyperparameter_complexity_score;
alphabetical model_id.

Complexity score

Logistic Regression:
complexity_score = number_nonzero_coefficients

Random Forest:
complexity_score = n_estimators * max_depth_effective

LightGBM:
complexity_score = num_leaves * n_estimators

If max_depth = None:

max_depth_effective = 30

This intentionally ranks unlimited-depth models as maximally complex and must be documented in METHODOLOGY_AUDIT.md.

Verification

pytest tests/test_inner_tuning.py -v
python scripts/verify_phase.py --task E4
E5 — OOS prediction assembly

Goal. Generate out-of-sample probabilities.

Inputs

Feature panels
Walk-forward splits
Preprocessing
Model wrappers
Tuning outputs

Outputs

scripts/run_walk_forward_predictions.py
data/results/phase_e/predictions_<experiment_id>.parquet
data/results/phase_e/fold_metadata_<experiment_id>.json
tests/test_prediction_assembly.py

Acceptance criteria

Every prediction row comes from a model not trained on that row.
Output includes date, y_true, p_up, model, feature_set, fold_id, threshold, hyperparameter hash.
No duplicate dates per experiment.
Holdout excluded.
Reproducibility tolerance: epsilon = 1e-6.
If reproducibility fails, rerun with n_jobs=1; final artifacts must come from n_jobs=1.
Seed and thread count logged.

Verification

pytest tests/test_prediction_assembly.py -v
python scripts/run_walk_forward_predictions.py
python scripts/verify_phase.py --task E5
E6 — Backtests and nulls

Goal. Evaluate OOS predictions economically.

Inputs

OOS predictions
Strategy config
Phase B backtest utilities
config/bootstrap.yaml

Outputs

scripts/run_phase_e_backtests.py
data/results/phase_e/backtests/
data/results/phase_e/comparisons/
tests/test_phase_e_backtests.py

Acceptance criteria

Backtests use OOS predictions only.
Cost sweep: 0, 5, 10, 25 bps.
Benchmark: vol-targeted buy-and-hold.
Persistence null included.
Turnover-matched random:
n_random_paths = 5000;
seed read from config/bootstrap.yaml;
tolerance = max(0.02 absolute, 10% relative).
Bootstrap:
stationary block bootstrap;
block length 10;
10,000 resamples;
seed read from config.
Report justifies 5,000 random paths vs 10,000 bootstrap resamples.

Verification

pytest tests/test_phase_e_backtests.py -v
python scripts/run_phase_e_backtests.py
python scripts/verify_phase.py --task E6
E7 — Experiment matrix runner

Goal. Run the pre-registered matrix.

Inputs

config/experiment_matrix.yaml
Sentiment approval status
Feature panels
Model configs

Outputs

scripts/run_experiment_matrix.py
data/results/phase_e/matrix_<run_hash>/manifest.json
data/results/phase_e/matrix_<run_hash>/summary.csv
tests/test_experiment_matrix.py

Headline cells if sentiment approved

Cell	Feature set	Model
H1	Technical	Logistic Regression
H2	Technical	Random Forest
H3	Technical	LightGBM
H4	Technical + Macro + Regime	Logistic Regression
H5	Technical + Macro + Regime	Random Forest
H6	Technical + Macro + Regime	LightGBM
H7	Technical + Macro + Regime + GDELT-FinBERT	Logistic Regression
H8	Technical + Macro + Regime + GDELT-FinBERT	Random Forest
H9	Technical + Macro + Regime + GDELT-FinBERT	LightGBM
H10	Persistence null	N/A
H11	Turnover-matched random null	N/A

Ablations

Cell	Ablation
A1	GDELT-FinBERT vs GDELT-Loughran-McDonald
A2a	COVID include/exclude on best non-sentiment headline cell
A2b	COVID include/exclude on best sentiment headline cell, if sentiment approved
A3	Fixed 0.5 threshold vs cost-aware threshold
A4	Raw probabilities vs isotonic recalibration

Acceptance criteria

Manifest distinguishes:
completed;
skipped_sentiment_not_approved;
skipped_runtime_error.
Reddit appears in zero headline or ablation cells.
A2a and A2b reported separately.
Persistence null definition is referenced from Phase B.
Artifact hashes are recomputed from disk.

Verification

pytest tests/test_experiment_matrix.py -v
python scripts/run_experiment_matrix.py
python scripts/verify_phase.py --task E7
E8 — Cross-fitted isotonic calibration

Goal. Test calibration without leakage.

Inputs

OOS raw probabilities
inner_cv_folds = 5
Phase B calibration utilities

Outputs

scripts/run_calibration_ablation.py
reports/phase_e_calibration.md
Reliability plots
tests/test_calibration_ablation.py

Acceptance criteria

Uses cross-fitted calibration:
1. Split outer_train into K=5 inner folds.
2. Train model on inner_train_k.
3. Predict inner_validation_k.
4. Concatenate OOF predictions.
5. Fit isotonic calibrator on OOF predictions.
6. Train final model on full outer_train.
7. Predict outer_test.
8. Apply calibrator to outer_test probabilities.
No calibrator sees outer-test labels.
Raw and calibrated results use identical outer-test rows.
Reports Brier score, ECE, reliability diagram, and strategy impact.

Verification

pytest tests/test_calibration_ablation.py -v
python scripts/run_calibration_ablation.py
python scripts/verify_phase.py --task E8
E9 — Feature retention and interpretation

Goal. Explain model behavior without causal overclaiming.

Inputs

Fold models
Preprocessing metadata
Feature groups
Locked config/interpretation.yaml

Outputs

src/spy_v2/interpretation.py
scripts/run_feature_importance.py
reports/phase_e_feature_importance.md
tests/test_interpretation.py

Acceptance criteria

Logistic Regression reports non-zero elastic-net coefficients.
RF/LightGBM use single-column permutation.
n_repeats = 10.
Computed per outer fold.
Metric impact:
delta_metric = baseline_fold_metric - permuted_fold_metric
Sign convention:
positive delta_metric = important feature

This must be documented in the importance report.

Results include mean, std, fold stability count, and feature group.
No final holdout used.
Interpretation config remains locked through Phase F.

Verification

pytest tests/test_interpretation.py -v
python scripts/run_feature_importance.py
python scripts/verify_phase.py --task E9
E10 — Winner selection and no-deployment branch

Goal. Lock final model decision before holdout.

Inputs

Matrix summary
Backtest comparisons
Calibration report
Feature importance report

Outputs

reports/phase_e_validation_report.md
config/final_model_spec.yaml
data/results/phase_e/model_selection_decision.json

Acceptance criteria
A model is deployable only if validation at 10 bps satisfies:

1. ΔSharpe vs vol-targeted buy-and-hold > 0
2. Two-sided 95% stationary bootstrap CI lower bound for ΔSharpe > 0
3. Turnover-matched random null percentile > 95
4. No leakage audit failure
5. Selected before holdout

If no deployable model exists, diagnostic challenger must still satisfy:

1. ΔSharpe > 0
4. No leakage audit failure
5. Selected before holdout

It may fail CI and random-null criteria.

If no diagnostic challenger exists:

deployment_status: no_ml_deployment
diagnostic_challenger_model: none
phase_f_holdout_mode: benchmark_only_audit
persistence_null_runs_in_benchmark_only_audit: true

Persistence null still runs in benchmark_only_audit mode.

Verification

python scripts/verify_phase.py --task E10
python scripts/verify_phase.py --phase E