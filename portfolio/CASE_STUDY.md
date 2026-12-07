# From market signals to a defensible investment decision

**SPY trading decision research · Team capstone · Jorge Suárez portfolio edition**

## The practical problem

A model can classify daily price direction reasonably well and still make a poor investment decision. It can miss a few large up days, trade too often, take excessive risk, or benefit from hindsight in a backtest. Our question was whether combining market signals could improve a daily long/cash SPY decision relative to a risk-matched passive alternative.

The intended user was an investor or analyst evaluating tactical exposure. The output was an evaluation framework and a deployment decision, rather than an automatic trading product. It made the cost of a false sense of confidence explicit.

## My role in the team

I contributed heavily to data collection, the strategy of organizing the research into three phases, practical interpretation and the presentation of the results. I also worked through corrections and explanations in the shared project. Those activities connected the market hypothesis to the data and helped explain what the research could support.

Model development, the validation implementation and the final research artifacts were collaborative team work. [Individual contribution and team attribution](CONTRIBUTIONS.md) describe that distinction.

## The three-phase design

![Research evolution](assets/research-roadmap.png)

### Phase 1 — Explore signal behavior

The initial study compared technical-only, technical-plus-macro and sentiment-augmented configurations. Logistic Regression, Random Forest and MLP were part of the exploratory work. The team evaluated classification results alongside trading consequences.

The technical-plus-macro Logistic Regression strategy showed defensive behavior in the 2022 bear-market subperiod, but participation in rising markets was weaker. For example, the original subperiod analysis records +12.9% versus −15.5% in 2022, followed by +5.2% versus +23.7% in the 2024 bull-market subperiod. Those selected periods illustrate a tradeoff. They do not establish a reliable timing edge.

![Exploratory regime tradeoff](assets/phase1-regime-tradeoff.png)

Source: [frozen Phase 1 subperiod results](evidence/phase1_subperiod_analysis.json). These use the earlier exploratory protocol and are not directly comparable to the subsequent risk-matched strategy design.

### Phase 2 — Audit a candidate under protected validation

The team introduced a daily long/cash strategy with a 15% annual volatility target, 1.5× exposure cap, next-open execution, train-only preprocessing and time-ordered selection. Candidate performance was compared with volatility-targeted buy-and-hold and null strategies, including turnover-matched random signals.

The technical Elastic Net Logistic Regression cell H1 was a **diagnostic challenger**, rather than an approved deployment candidate. In pre-holdout selection, its confidence-interval gate already failed. A subsequent protected holdout audit covered 123 scored return observations, 2025-10-01 through 2026-03-27.

| Cached holdout metric | H1 diagnostic ML | Volatility-targeted SPY |
|---|---:|---:|
| Cumulative return, from stored equity curves | −0.73% | −8.81% |
| Annualized return, from the stored result JSON | −1.49% | −17.22% |
| Maximum drawdown | −3.61% | −9.28% |
| Reported CAGR/volatility ratio, called Sharpe in the source | −0.202 | −1.222 |

The stored difference in the reported performance ratio is +1.021. The separate mean-return Sharpe bootstrap has a point difference of +1.104 and a 95% interval of **[−4.02, +7.27]**. Its interval includes zero. The ML result sits at the **75.5th percentile** of the holdout random-null distribution, below the required >95th percentile.

This was evidence of lower losses and drawdown in one short audit window. It was not enough evidence for deployment. The pre-holdout and holdout gate results are kept distinct rather than presented as the same test.

Sources: [comparison](../data/results/final_holdout/final_comparison.json), [selection decision](../data/results/phase_e/model_selection_decision.json), [ML cached backtest](../data/results/final_holdout/final_holdout_backtest.parquet), [benchmark cached backtest](../data/results/final_holdout/final_holdout_bh_backtest.parquet).

### Phase 3 — Test robustness in an earlier historical window

The team moved to an earlier 2002–2020 design, expanding the trainable period through 2016 and reserving 2017–2020 for the final holdout. The scored walk-forward backtests run from December 2004 through December 2016 after warmup, embargo and execution alignment. There were 45 outer folds.

The final six ML cells combined three model families — Elastic Net Logistic Regression, Random Forest and LightGBM — with two feature sets: technical, and technical plus macro/regime. Sentiment was not admitted to the final headline matrix after the coverage gate failed.

All six cells had negative reported ΔSharpe against the volatility-targeted benchmark at the 10 bps ML cost setting. The strongest was technical Random Forest, at approximately −0.594. No ML cell passed the promotion criteria.

**Consequence:** no ML model was run on the final V3 holdout. The held-out artifacts contain benchmark-only comparisons. They must not be interpreted as ML out-of-sample performance.

Sources: [selection decision](../data/results/v3/phase_e3/model_selection_decision_v3.json), [fold metadata](../data/results/v3/phase_e3/fold_metadata_technical_v3__random_forest.json), [benchmark-only holdout comparison](../data/results/v3/final_holdout/final_comparison_v3.json).

## What makes the framework useful

| User need | What the research provides |
|---|---|
| Distinguish predictive accuracy from investment usefulness | Compare returns, risk, costs, drawdown and benchmark-relative outcomes alongside classification metrics |
| Avoid premature model promotion | Pre-set criteria for positive improvement, uncertainty, random-null evidence, leakage checks and selection before holdout |
| Make market assumptions inspectable | Explicit indicators, asset proxies, timing conventions, feature coverage and target definitions |
| Explain an analytical recommendation | A traceable path from source data through model validation to a clear no-deployment decision |

These are transferable analytics capabilities for forecasting, pricing and other decisions where model error has a real economic cost. The capstone does not demonstrate a live financial benefit or a deployed business outcome.

## Metric and sample notes

- **Two performance-ratio estimators.** The frozen `evaluation.sharpe()` divides annualized compounded return by annualized volatility. The bootstrap helper uses arithmetic mean daily return divided by daily standard deviation, scaled by √252. These are different estimators. The portfolio preserves the published artifacts, names the difference and does not present their point estimates as interchangeable. A future methodological revision should unify the estimators and undergo a new validation design.
- **Costs and benchmarks.** The headline ML comparisons use the 10 bps round-trip setting, with 0/5/10/25 bps sensitivity scenarios. The stored volatility-targeted buy-and-hold comparison uses 0 bps. This is the original benchmark convention, rather than a claim of identical fee treatment. Costs do not model every live execution friction.
- **Different notions of a sample row.** Phase 2 has 124 input/prediction rows but 123 scored backtest rows. V3 has 812 holdout input rows and 811 scored benchmark-return observations. Figures use scored return counts.
- **Collection versus final model history.** The supplied exploratory CSVs cover 2000–May 2026; V3's executed design uses 2002–2020. The broader collection is not the final training sample.
- **Targets differ by workflow.** The uploaded collection notebook includes a five-session close-to-close exploratory label. V2/V3 use a next-session open-to-open outcome following a close-time signal. These targets are not pooled.
- **Sentiment was investigated, then excluded.** The project title reflects the research question. It does not mean sentiment contributed to the final deployed or headline model. No model was deployed.
- **Absence of sufficient evidence is the conclusion.** The study did not establish that an edge could never exist, or prove a zero effect. It found insufficient evidence to promote these models under this design.

## Limits and next research questions

This is daily, single-instrument, long/cash research. Nonstationarity, limited sentiment history and data-provider coverage restrict generalization. Public historical market and macro data do not by themselves establish point-in-time availability or eliminate every revision and release-time issue. Slippage, financing, dividends, market impact and cash treatment need further assessment before any live-use claim.

Possible future work includes a unified metric implementation, explicitly point-in-time data, longer validated sentiment histories and a fresh, untouched evaluation period. These are proposals, not completed portfolio results. The existing look-once holdouts remain frozen.

## Communication and recognition

Our project was shortlisted for presentation from a cohort of 42 capstone poster projects. The invitation cited innovation, analytical sophistication, technical rigor, practical relevance and overall quality. The available evidence does not specify a rank or the number of shortlisted teams.

[Final report](materials/final-report.pdf) · [Poster](materials/research-poster.pdf) · [Presentation](materials/presentation.pdf) · [Invitation](assets/shortlist-invitation.png) · [Provenance](SOURCE_NOTES.md)
