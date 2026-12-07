# Provenance, original materials and reproducibility

This portfolio edition was assembled in December 2026 from Jorge's supplied course materials and the team's published research repositories. Its visuals describe existing results; they are not new model runs.

## Research sources

| Phase | Repository | Pinned source commit |
|---|---|---|
| 1 | [decision-trader-spy](https://github.com/LuisNegreteG/decision-trader-spy) | `24f1da17ffb78b10decdb0581bffa2ee7fd428ba` |
| 2 | [decision_trader_spy_v2](https://github.com/LuisNegreteG/decision_trader_spy_v2) | `fcc6c6a5bff9768678b828c8ecea73964a7da195` |
| 3 | [Machine-Learning-Trading-Decision-System-for-SPY](https://github.com/LuisNegreteG/Machine-Learning-Trading-Decision-System-for-SPY) | `839dfcf16e9dcc1560fd3f485b2898e1ecb98b4c` |

The fork is based on Phase 3. Its `src/`, `config/`, `tests/`, `scripts/`, `state/` and frozen result files are inherited team research. This edition changes the root README and adds `portfolio/` only. The original README is preserved as [UPSTREAM_README.md](UPSTREAM_README.md); its relative links were written for the repository root.

No licensing terms are added on behalf of the other authors or the data providers. Attribution is retained. The market snapshots are historical academic research inputs, with underlying data sourced through the providers described in the team's materials and collection workflow.

## Supplied documents and data

- [Final report](materials/final-report.pdf): original 38-page Group 1 report, June 14, 2026; preserved unchanged.
- [Research poster](materials/research-poster.pdf): original supplied 48 × 36 inch PDF, preserved unchanged.
- [Presentation PDF](materials/presentation.pdf): PDF export of the supplied 22-slide PowerPoint. It preserves the source content; font rendering can differ from native PowerPoint. The [original PowerPoint](materials/presentation.pptx) is also included unchanged.
- [Shortlist invitation](assets/shortlist-invitation.png): original supplied screenshot. It establishes a shortlist invitation from a cohort of 42 poster projects, without an exact rank or number of finalists.
- [Three collection CSVs](data): exact supplied snapshots, with source filenames retained. They are separate from the final research pipeline's provider snapshots and feature panels.
- `Capstone_Data_Collection.ipynb`: reviewed as an original collection source. Its API downloads and five-session target differ from the final pipeline. The portfolio distributes an offline adaptation instead of silently reusing those conventions as final-model code.

The [source manifest](evidence/source-manifest.json) records original filenames, byte counts, SHA-256 hashes and transformations. [Validation summary](evidence/validation-summary.json) records the checks performed for this portfolio edition.

## Clarifications to the original presentation materials

The original documents are preserved as historical submissions. Where summary wording differs from executable artifacts, this portfolio uses the frozen decision logs, configurations and result files.

1. **V3 window.** Some presentation wording describes a broader history through 2026. The final report and V3 decision log specify the executed earlier-history design, approximately November 2002–March 2020. The portfolio does not imply that all 2000–2026 collection dates were used in V3 model evaluation.
2. **Return labels and illustration dates.** The final report's Phase 2 table describes approximately −1.5% and −17.2% as holdout returns. Those values are the result JSON's **annualized returns**. The cached equity curves instead give cumulative returns of approximately −0.73% and −8.81% across the scored holdout. The case study labels both correctly. The original poster's Phase 2 equity illustration displays different dates from the protected holdout; the portfolio's holdout chart instead reads the cached October 2025–March 2026 result directly.
3. **Sharpe convention.** `src/spy_v2/evaluation.py::sharpe` uses compounded annualized return / annualized volatility; `src/spy_v2/bootstrap.py::_sharpe_from_array` uses arithmetic mean / standard deviation × √252. The stored ΔSharpe and bootstrap point difference therefore differ. The portfolio preserves the source values and explicitly distinguishes the estimators.
4. **Validation versus holdout gates.** Phase 2 H1 failed the confidence-interval gate in pre-holdout selection, even though its pre-holdout random-null percentile exceeded 95. In the later diagnostic holdout audit, both the positive-CI and >95th-percentile random-null conditions were not met. Those are different datasets and decisions.
5. **No V3 ML holdout result.** The final-phase decision is `no_ml_deployment`, with `benchmark_only_audit`. Its held-out buy-and-hold and persistence statistics are not ML strategy performance.
6. **Feature count and sentiment.** The supplied master CSV has 49 columns including Date, 46 exploratory input candidates and two outcome fields. The slide reference to 48 market + 17 sentiment features describes a different research layer; it is not the active final-phase feature count. Sentiment was investigated and excluded from final headline cells after failed coverage checks.
7. **Unknown outcomes.** The collection snapshot's final five rows have no observed `future_return_5d`; their binary zeros are placeholders. The portfolio audit excludes both outcome fields from inputs and flags the unknown outcomes. The original CSV is unchanged.

## Reproducing the portfolio

From the repository root, use Python 3.12 and the pinned lightweight [requirements](requirements.txt):

```bash
pip install -r portfolio/requirements.txt
python portfolio/scripts/build_figures.py
python portfolio/scripts/run_notebook.py
```

The figure script reads committed CSV snapshots, copied Phase 1 subperiod results, and already-published V2/V3 result artifacts. It does not call a protected holdout loader. The notebook audits collection snapshots only. Its output includes executed checks, tables and charts.

Full historical research rebuilds require additional raw provider snapshots and the team's original environment. They are not equivalent to the offline portfolio path. The inherited holdout procedures are look-once, frozen operations; they are not a rerunnable demo.

## Visual-to-source map

| Visual | Evidence |
|---|---|
| Hero and roadmap | Shortlist invitation; final report; V3 fold metadata and selection decision |
| Phase 1 tradeoffs | `portfolio/evidence/phase1_subperiod_analysis.json`, copied from pinned Phase 1 |
| Phase 2 holdout | `data/results/final_holdout/final_comparison.json`, ML and benchmark backtest Parquet files |
| Phase 3 validation | `data/results/v3/phase_e3/model_selection_decision_v3.json` and fold metadata |
| Data coverage and indicators | Supplied `SPY_Master_Feature_Engineered.csv`; no new provider download |
| Poster preview and report cover | Renderings of the original supplied PDFs |

## Interpretation limits

The analysis supports a no-deployment decision for these candidates under the tested assumptions. It does not prove that market prediction is impossible. The study is not a live trading record, investment recommendation, or evidence of a deployed financial return. Proposed extensions are described as future work.
