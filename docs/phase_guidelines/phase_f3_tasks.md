# Phase F3 Task Specifications

## F3-0: Pre-Holdout Audit
- `scripts/run_phase_f3_pre_audit.py` checks E3 artifacts + V3 holdout log empty.
- Writes `reports/phase_f3_pre_holdout_audit.md`.
- Gate: script exits 0.

## F3-1: V3 Model Freeze
- `scripts/run_phase_f3_freeze.py` reads `config/v3/final_model_spec_v3.yaml`.
- Writes `state/final_model_freeze_v3.json` and `reports/final_model_freeze_v3.md`.
- Gate: `state/final_model_freeze_v3.json` exists, `holdout_mode == benchmark_only_audit`.

## F3-2: V3 Look-Once Holdout (benchmark_only_audit)
- `src/spy_v2/final_holdout_v3.py` + `scripts/run_final_holdout_v3.py`.
- Writes BH + persistence null backtests to `data/results/v3/final_holdout/`.
- Writes lock: `state/holdout_access_v3.lock`.
- Appends exactly 1 entry to `data/results/holdout_access_v3.log`.
- Gate: lock exists, log has exactly 1 entry, `pytest tests/test_final_holdout_v3.py` passes.

## F3-3: V3 Final Comparison
- `scripts/run_final_comparison_v3.py` produces `final_comparison_v3.json` and `reports/final_comparison_v3_summary.md`.
- Gate: both files exist.

## F3-4: V3 Sensitivity Analysis
- `scripts/run_final_sensitivity_v3.py` produces 108-cell grid.
- Gate: `sensitivity_summary_v3.csv` has 108 rows.

## F3-5: V3 Regime Analysis
- `scripts/run_final_regime_analysis_v3.py` produces `regime_metrics_v3.json` and `reports/final_regime_analysis_v3.md`.
- Gate: both files exist.

## F3-6: V3 Final Report
- `scripts/render_final_report_v3.py` produces `reports/final_report_v3.md`.
- Gate: file exists, contains required section headers.

## F3-7: Gate + Docs
- `scripts/verify_phase.py --phase F3` exits 0.
- `docs/phase_guidelines/phase_f3_tasks.md` exists.

## F3-8: Run F3 End-to-End + Verify Gate
- All scripts run in sequence without error.
- `python scripts/verify_phase.py --phase F3` exits 0.
- `data/results/holdout_access_v3.log` has exactly 1 entry.
- `data/results/holdout_access.log` (V2) is unchanged.
