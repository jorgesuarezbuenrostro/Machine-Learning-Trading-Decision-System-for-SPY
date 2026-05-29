Phase F Final — Final Holdout, Report, Poster, Defense

Project: DAMO-699 Capstone — SPY Trading Decision System V2
Phase: F — Final Holdout and Submission Package
Depends on: Phase E completed and frozen
Exit gate: python scripts/verify_phase.py --phase F
Critical rule: final holdout touched exactly once.

F0 — Pre-holdout readiness audit

Goal. Ensure no holdout analysis occurs before F2.

Inputs

Phase E final decision
Holdout access log
Git status
Final model spec

Outputs

reports/phase_f_pre_holdout_audit.md

Acceptance criteria

No pre-F2 holdout EDA.
Banned before F2:
holdout feature summary stats;
holdout missingness stats;
holdout target distribution;
holdout feature correlations;
holdout feature-target correlations;
holdout performance preview.
AI disclosure placeholder exists in report appendix before F6.
Git status checked for referenced configs and holdout modules.

Verification

python scripts/verify_phase.py --task F0
F1 — Freeze final model specification

Goal. Freeze final model decision.

Inputs

config/final_model_spec.yaml
Phase E decision JSON
Git commit hash

Outputs

state/final_model_freeze.json
reports/final_model_freeze.md
tests/test_final_model_freeze.py

Acceptance criteria
Freeze includes:

deployment_status: deployable_ml_strategy | no_ml_deployment
deployment_confidence: high | medium | low_audit
holdout_mode: deployment_test | diagnostic_audit | benchmark_only_audit

Mechanical confidence rules

high:
  deployable_ml_strategy = true
  validation criteria 1–5 pass
  no major sensitivity concern

medium:
  deployable_ml_strategy = true
  but at least one of:
    - CI lower bound within 0.05 of zero
    - random null percentile between 95 and 97.5
    - cost sensitivity turns negative within tested cost range

low_audit:
  no_ml_deployment
  or diagnostic-only challenger
  or benchmark-only audit

Verification

pytest tests/test_final_model_freeze.py -v
python scripts/verify_phase.py --task F1
F2 — Look-once final holdout execution

Goal. Execute final holdout exactly once.

Inputs

Freeze artifact
Full feature panel
Holdout split
Locked final model spec

Outputs

src/spy_v2/final_holdout.py
scripts/run_final_holdout.py
state/holdout_access.lock
data/results/final_holdout/final_holdout_predictions.parquet
data/results/final_holdout/final_holdout_backtest.parquet
data/results/final_holdout/final_holdout.meta.json
tests/test_final_holdout.py

Acceptance criteria

Uses:
@look_once(event_name="final_holdout")

and:

state/holdout_access.lock
Script refuses to run without freeze.
Script refuses second run.
Unit test proves second-run refusal.
F2 always emits a holdout backtest artifact.
Branches:
Branch A: deployable_ml_strategy
- Run frozen ML model.
- Emit ML predictions and benchmark returns.
- deployment_claim_allowed = true.

Branch B: no_ml_deployment + diagnostic_challenger_model exists
- Run diagnostic challenger.
- Emit ML predictions and benchmark returns.
- audit_only = true.
- deployment_claim_allowed = false.
- Reports must say: "Audit-only, not a deployment claim."

Branch C: no_ml_deployment + diagnostic_challenger_model = none
- Do not run ML predictions.
- Emit benchmark returns and persistence null.
- ml_predictions_exist = false.
- deployment_claim_allowed = false.
- holdout_mode = benchmark_only_audit.

All outputs include:

holdout_mode: deployment_test | diagnostic_audit | benchmark_only_audit
audit_only: true | false
deployment_claim_allowed: true | false
ml_predictions_exist: true | false

Verification

pytest tests/test_final_holdout.py -v
python scripts/run_final_holdout.py
python scripts/verify_phase.py --task F2
F3 — Final benchmark and significance comparison

Goal. Compare final strategy, benchmark, and nulls.

Inputs

Final holdout backtest artifact
Benchmark returns
Persistence null
Turnover-matched random null, if ML predictions exist

Outputs

scripts/run_final_comparison.py
data/results/final_holdout/final_comparison.json
reports/final_comparison_summary.md

Acceptance criteria

Benchmark: vol-targeted buy-and-hold.
Persistence null always runs, including benchmark_only_audit.
If ML predictions exist, compute:
ΔSharpe;
two-sided 95% CI;
random-null percentile.
Significant improvement requires:
two_sided_95pct_CI_lower_bound_for_delta_sharpe > 0
AND
turnover_matched_random_null_percentile > 95
If ML predictions do not exist, comparison report states benchmark-only audit.
If audit-only, report says: “Audit-only, not a deployment claim.”

Verification

python scripts/run_final_comparison.py
python scripts/verify_phase.py --task F3
F4 — Final sensitivity analysis

Goal. Test robustness using frozen predictions only.

Inputs

Frozen F2 predictions or benchmark-only artifact
Strategy config
Sensitivity grid

Outputs

scripts/run_final_sensitivity.py
data/results/final_holdout/sensitivity_summary.csv
reports/final_sensitivity.md

Acceptance criteria

No retraining.
No threshold retuning.
No new holdout EDA.
Uses frozen F2 artifacts only.
Grid:
cost_bps: [0, 5, 10, 25]
vol_target: [0.10, 0.15, 0.20]
max_leverage: [1.0, 1.5, 2.0]
ewma_halflife: [10, 20, 40]
total cells = 108
Runtime sanity check:
expected cells = 108;
wall-clock budget ≈ 30 minutes;
exceeding budget raises configuration warning and logs bottleneck.
Headline vol target = 15%.
Break-even cost:
interpolated cost_bps where ΔSharpe first becomes negative

If no crossing:

>25 bps

If negative at 0 bps:

<0 bps / negative before costs

Verification

python scripts/run_final_sensitivity.py
python scripts/verify_phase.py --task F4
F5 — Regime-conditional final evaluation

Goal. Evaluate performance by regime without overclaiming.

Inputs

Final holdout backtest
Phase C regime labels
Phase E validation regime results

Outputs

scripts/run_final_regime_analysis.py
data/results/final_holdout/regime_metrics.json
reports/final_regime_analysis.md

Acceptance criteria

Uses Phase C regime labels.
Bucket rules:
n >= 30: full metrics;
15 <= n < 30: descriptive only, low confidence;
n < 15: suppress metrics.
If holdout crisis bucket n < 15, report:
Holdout crisis-regime sample was insufficient for reliable estimation.
Phase E validation regime results appear in a clearly separated subsection:
Supplementary validation-period regime evidence
Phase E metrics are not mixed into final holdout metrics.

Verification

python scripts/run_final_regime_analysis.py
python scripts/verify_phase.py --task F5
F6 — Final report generation

Goal. Produce final academic report.

Inputs

Phase reports
Final holdout artifacts
Sensitivity and regime results
References
AI disclosure

Outputs

reports/final_report.md
reports/final_report.docx
references.bib
apa.csl
reports/figures/
reports/tables/

Acceptance criteria

Report includes:
Abstract
Introduction
Research question
Literature review
Data
Methodology
Validation design
Results
Robustness
Discussion
Business/investment recommendation
Limitations
Conclusion
References
Appendix
Recommendation section renders one of:
Deploy ML strategy.
Do not deploy ML strategy; maintain benchmark.
Use only as diagnostic/risk overlay.
No ML deployment recommended.
Inconclusive due to pipeline failure.
Limitations must include:
holdout sample size around 120 trading days;
limited statistical power;
note that ΔSharpe may need to be roughly 0.4–0.5 to clear strict 95% CI under reasonable Sharpe levels;
transaction cost assumptions;
sentiment coverage;
market-regime generalizability;
AI tool usage.
AI disclosure is unconditional.
Uses BibTeX + Pandoc + APA CSL.

Verification

python scripts/render_final_report.py
python scripts/verify_phase.py --task F6
F7 — Poster package

Goal. Produce poster-session assets.

Inputs

Final report
Final figures
Architecture diagram
Result tables

Outputs

presentation/poster.pdf
presentation/poster_source.md
presentation/poster_figure_pack/
presentation/poster_defense_notes.md

Acceptance criteria

Poster file is required.
Poster answers:
problem;
data;
method;
validation;
result;
recommendation;
limitation.
Defense notes support Q&A.
Optional slides may be created as secondary artifact only.

Verification

python scripts/render_poster_assets.py
python scripts/verify_phase.py --task F7
F8 — Reproducibility and defense package

Goal. Make repo defensible and reproducible.

Inputs

Full repo
Configs
Reports
Artifacts

Outputs

README.md
REPRODUCIBILITY.md
METHODOLOGY_AUDIT.md
DEFENSE_QA.md
reports/final_reproducibility_check.md

Acceptance criteria

DEFENSE_QA.md includes at least 20 questions:
4 leakage/data-timing;
4 validation/backtesting;
4 model/feature interpretation;
4 finance/business decision;
2 sentiment/source;
2 limitations/ethics/AI use.
Sentiment questions adapt to D9 approval status.
METHODOLOGY_AUDIT.md documents:
final model freeze;
@look_once;
holdout_access.lock;
second-run refusal test;
no pre-F2 holdout EDA;
Pearson-gated / Spearman-reported correlation policy;
negation_mode: flip;
max_depth complexity convention;
interpretation config locked through Phase F.

Verification

pytest -v
python scripts/verify_phase.py --task F8
F9 — Final gate

Goal. Certify submission readiness.

Outputs

reports/phase_f_final_gate.md

Acceptance criteria

Final model frozen before holdout.
Holdout accessed exactly once.
Final comparison exists.
Final sensitivity exists.
Final regime analysis exists.
Final report exists.
Poster exists.
Reproducibility package exists.
Artifact hashes verified.
Allowed final conclusion:
ML outperforms
ML matches
ML underperforms on holdout
no ML deployment
inconclusive

If inconclusive fires:

F6 must name the verifier failure;
F6 must recommend re-execution after fixing the failure;
final report cannot present investment claims.

Verification

python scripts/verify_phase.py --phase F