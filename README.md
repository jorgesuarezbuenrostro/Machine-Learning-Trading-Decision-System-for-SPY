# Machine Learning Trading Decision System for SPY Using Technical, Macroeconomic, and Sentiment Signals

**DAMO-699 Capstone — Graduate Analytics Program**

A fully reproducible, walk-forward-validated, multi-source ML trading decision system for SPY
using strictly free data sources. This repository implements the full research pipeline from
data ingestion through final holdout evaluation.

This repository represents the final validation phase of the Capstone project, focusing on long-term robustness assessment and deployment readiness.

## Capstone Evolution Roadmap

| Phase | Objective |
|---------|---------|
| Phase 1 | Initial proof of concept integrating technical, macroeconomic, and sentiment dimensions |
| Phase 2 | Feature engineering improvements and enhanced validation |
| Phase 3 | Long-term robustness assessment and final evaluation ← Current Repository |

## Relationship to Previous Phases

Version 3 represents the final validation stage of the Capstone project.

Models and insights developed during Phases 1 and 2 were evaluated using an extended historical period and additional robustness tests to determine whether earlier findings generalized across market regimes.

This phase focuses on long-term validation rather than model optimization.

The objective was to determine whether the performance improvements observed in earlier phases remained statistically robust across extended market history and multiple market regimes.

## Final Validation Findings

Phase 3 evaluated the robustness of the trading decision framework using an extended historical period and additional out-of-sample testing.
Although earlier phases demonstrated promising tactical performance under certain market conditions, the extended evaluation did not provide sufficient evidence to support production deployment.

The results suggest that:

- Short-term performance improvements did not consistently generalize across extended long historical periods.
- Additional data and extended testing periods did not necessarily produce stronger predictive signals.
- Risk-adjusted performance remained highly dependent on market regime conditions.
- Robust validation is essential before deploying machine-learning models in financial markets.

The final recommendation was not to deploy the model in its current form and to focus future work on alternative features, longer sentiment histories, and additional market regime analysis.

## Research Question

> Does a multi-source ML signal, deployed as a vol-targeted long/cash SPY strategy under
> realistic transaction costs and walk-forward validation, produce higher out-of-sample Sharpe
> than vol-targeted buy-and-hold SPY, with the improvement being (a) statistically distinguishable
> from a turnover-matched random signal and (b) robust across volatility regimes?

**Headline result: Null confirmed.** No ML deployment recommended. All 6 ML cells (LR, RF, LGB
× technical and technical+macro+regime) produced negative ΔSharpe in walk-forward validation;
no diagnostic challenger qualified. Phase F3 ran in `benchmark_only_audit` mode. V3 independently
confirms V2's null result across a fundamentally different training window (2002–2016 vs 2020–2026).

## Phases

| Phase | Description | Status |
|-------|-------------|--------|
| A3 | Foundation: V3 config, ingestion (QQQ, CL=F, ^MOVE via yfinance), cleaning | Complete |
| B3 | Evaluation: strategy, metrics, nulls, bootstrap (inherited from V2) | Complete |
| C3 | Features: technical V3 (+MA100 stack, crossover flags), macro (QQQ, WTI, MOVE), regimes | Complete |
| D3 | Sentiment: DROPPED (inherited V2 D9 rejection — 0% GDELT coverage) | Complete |
| E3 | Modeling: 45 walk-forward folds, 6 cells evaluated — all negative ΔSharpe, no_ml_deployment | Complete |
| F3 | Final holdout: benchmark_only_audit — vol-BH Sharpe 0.68, no ML deployment | Complete |

## Quick Start

```bash
# Install dependencies
make install

# Run V3 pipeline (ingest must run first)
python scripts/ingest_raw.py --config v3
python scripts/build_clean.py --config v3
python scripts/build_splits.py --config v3
python scripts/build_features.py --config v3
python scripts/run_walk_forward_predictions.py --config v3
python scripts/run_phase_e_backtests.py --config v3
python scripts/run_winner_selection.py --config v3

# Phase F3 (final holdout — runs exactly once)
python scripts/run_phase_f3_pre_audit.py
python scripts/run_phase_f3_freeze.py
python scripts/run_final_holdout_v3.py        # LOOK-ONCE: cannot re-run
python scripts/run_final_comparison_v3.py
python scripts/run_final_sensitivity_v3.py
python scripts/run_final_regime_analysis_v3.py
python scripts/render_final_report_v3.py

# Verify any phase or task
python scripts/verify_phase.py --phase F3
python scripts/verify_phase.py --task F3-2
```

## Key Results

| Metric | Phase E3 Walk-Forward (45 folds, 2003–2016) | Holdout (812 days, 2017–2020, benchmark-only) |
|--------|---------------------------------------------|-----------------------------------------------|
| ML deployment status | no_ml_deployment | Not evaluated |
| Best cell ΔSharpe @ 10 bps | −0.59 (H2: RF + technical) | — |
| Vol-targeted BH Sharpe @ 0 bps | — | 0.68 |
| Persistence null Sharpe @ 10 bps | — | 1.16 |
| Any cell meets deployment criteria | No | No |

## Capstone Lessons Learned

The Capstone project provided several important insights regarding the application of machine learning to financial market prediction.

Key lessons included:

* Financial markets remain highly adaptive and difficult to predict consistently across different market regimes.
* Feature engineering can improve model performance but does not guarantee long-term robustness.
* Additional data does not necessarily lead to stronger predictive signals.
* Risk-adjusted performance should be evaluated alongside predictive accuracy.
* Robust validation and extended out-of-sample testing are essential before considering deployment decisions.
* Transparent reporting of both positive and negative findings strengthens the credibility of analytical research.

The project demonstrated the importance of evidence-based decision making when evaluating machine-learning-based trading systems.

## Repository Structure

The repository is organized to support reproducible research, including data preparation, feature engineering, model development, validation, and reporting components.

## Project Development Approach

This Capstone project was developed collaboratively by the project team as part of the Master of Data Analytics program.

Project design, feature engineering, model selection, validation methodology, interpretation of results, and final conclusions were determined by the researchers based on academic literature, empirical testing, and team discussions.

AI-assisted tools were used as productivity aids for coding support, documentation refinement, and technical troubleshooting. All analytical decisions, research findings, and recommendations remained the responsibility of the project team.
