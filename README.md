# Machine Learning Trading Decision System for SPY

**Jorge Suárez · Master of Data Analytics · University of Niagara Falls, Canada**

![From market signals to evidence-based decisions](portfolio/assets/hero.png)

**Shortlisted for presentation from a cohort of 42 capstone poster projects.** The invitation recognized innovation, analytical sophistication, technical rigor, practical relevance and overall quality. [View the invitation](portfolio/assets/shortlist-invitation.png).

[Case study](portfolio/CASE_STUDY.md) · [My contribution](portfolio/CONTRIBUTIONS.md) · [Executed data notebook](portfolio/notebooks/01_data_collection_and_feature_audit.ipynb) · [Final report](portfolio/materials/final-report.pdf) · [Poster](portfolio/materials/research-poster.pdf) · [Presentation PDF](portfolio/materials/presentation.pdf) · [PowerPoint](portfolio/materials/presentation.pptx)

## The decision we set out to improve

Could technical, macroeconomic and sentiment information help an investor decide **when to hold SPY and when to reduce exposure**, after accounting for risk, execution timing, costs and uncertainty?

We built a research framework that turns market data into candidate signals, evaluates their investment consequences, and applies explicit criteria before promoting a model. **The final recommendation was no live ML deployment under the tested design.** Earlier defensive results did not provide sufficiently reliable evidence for deployment.

This is a team research capstone and my portfolio edition. The original implementation, tests and frozen results are preserved in this fork, with credit to all four team members.

## My contribution

My work connected the market problem, the data and the practical decision:

- **Data collection and feature logic.** Worked extensively on collecting and exploring SPY and cross-asset data, moving averages, volatility indicators and market relationships. The supplied snapshots are now inspectable in an offline audit notebook.
- **Three-phase research strategy.** Helped shape the progression from exploration to protected validation and extended-history robustness testing.
- **Practical interpretation.** Explained what the model could be useful for, how defensive behavior differed from reliable outperformance, and what the evidence supported.
- **Presentations and synthesis.** Contributed to the poster, presentation materials, explanations and revisions that made the technical work understandable to an audience.

[Contribution details and team attribution →](portfolio/CONTRIBUTIONS.md)

## How the research evolved

![Three phases with increasingly demanding evidence](portfolio/assets/research-roadmap.png)

| Phase | Question | Evidence and decision |
|---|---|---|
| **1 · Explore** | Could combined signals be useful? | Some defensive behavior appeared in selected regimes, with opportunity cost in rising markets. Further investigation warranted. |
| **2 · Validate** | Would a selected candidate survive a protected holdout? | Lower drawdown, but the confidence interval crossed zero and the holdout random-null threshold was not cleared. Diagnostic evidence only. |
| **3 · Test robustness** | Would the evidence generalize to an earlier, longer history? | All six ML cells had negative reported ΔSharpe against risk-matched SPY in 45 walk-forward folds. No ML candidate qualified for promotion. |

Each phase uses its own sample and protocol. The phases are a research progression, rather than a like-for-like performance ranking.

## What the results actually show

![Protected holdout evidence and its uncertainty](portfolio/assets/phase2-holdout-evidence.png)

In the Phase 2 protected holdout, the technical Elastic Net Logistic Regression challenger had **−3.61% maximum drawdown**, compared with **−9.28%** for volatility-targeted buy-and-hold. That was a useful defensive observation, but insufficient deployment evidence across only 123 scored daily return observations.

![Six ML validation cells below the benchmark](portfolio/assets/phase3-validation.png)

In Phase 3, **0 of 6 ML cells met the promotion criteria**. The final holdout was therefore a **benchmark-only audit**. No ML model was evaluated on that V3 holdout, and its benchmark results are not ML performance claims.

The reported ΔSharpe values preserve the frozen code's CAGR/volatility performance ratio; the bootstrap uses mean-return Sharpe. The difference between those estimators, the 10 bps ML / 0 bps benchmark cost convention, and the exact sample windows are documented in the [case study](portfolio/CASE_STUDY.md#metric-and-sample-notes). No result has been re-tuned for this portfolio.

## Technical substance

| Layer | Implementation |
|---|---|
| Data | SPY OHLCV; volatility, equity, bond and oil-market proxies; FRED rates in the final pipeline; sentiment investigated subject to coverage checks |
| Feature engineering | Trend levels and gaps, moving-average states and crossovers, Bollinger-band measures, trailing returns, cross-asset interactions and regime variables |
| Models | Logistic Regression, Random Forest and MLP in the exploratory phase; Elastic Net Logistic Regression, Random Forest and LightGBM in the final validation matrix |
| Validation | Expanding walk-forward evaluation; time-ordered inner selection; train-only preprocessing; embargo; leakage checks; protected holdout controls |
| Decision economics | Long/cash SPY exposure, 15% annual volatility target, 1.5× exposure cap, next-open execution and 0/5/10/25 bps cost scenarios |
| Statistical evidence | Stationary block bootstrap with 10,000 resamples; 5,000 turnover-matched random paths; explicit model-promotion criteria |
| Final scope | Six ML cells across two feature sets; sentiment excluded from final headline cells after coverage checks |

## Inspect my data workstream

![Coverage of the supplied collection snapshot](portfolio/assets/data-coverage.png)

The [executed notebook](portfolio/notebooks/01_data_collection_and_feature_audit.ipynb) walks through **6,636 SPY dates**, three source snapshots, coverage constraints, feature families and target separation. It keeps 46 exploratory input candidates separate from two forward-outcome columns, and identifies five unavailable outcome rows at the end of the snapshot.

The collection snapshot spans **2000–May 2026**. The executed V3 research window is **2002–2020**, with scored walk-forward tests in **2004–2016**. Those windows serve different purposes.

## Review or reproduce

The portfolio review path is fully offline and uses committed data and published result artifacts. It does not train a model, fetch fresh market data or reopen a protected holdout.

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r portfolio/requirements.txt
python portfolio/scripts/build_figures.py
python portfolio/scripts/run_notebook.py
```

For the inherited research implementation, start with [the original engineering README](portfolio/UPSTREAM_README.md), [validation code](src/spy_v2), [tests](tests) and [master decisions](docs/master_decision_log_v3.md). The research holdout routines are look-once procedures and remain frozen. Raw provider snapshots needed for a full historical rebuild are not all distributed in this fork.

## Research communication

The original [38-page report](portfolio/materials/final-report.pdf), [poster](portfolio/materials/research-poster.pdf) and [22-slide presentation](portfolio/materials/presentation.pdf) show how we communicated the question, methods and practical implications. The [original PowerPoint](portfolio/materials/presentation.pptx) is also available to download. [Source notes](portfolio/SOURCE_NOTES.md) clarify historical wording and metric labels in those original materials.

<details>
<summary>View the original capstone poster</summary>

Historical submission reproduced as supplied. For the audited sample windows and metric definitions, use the portfolio charts above and the source notes.

[![Original capstone research poster](portfolio/assets/research-poster-preview.png)](portfolio/materials/research-poster.pdf)

</details>

## Team and provenance

**Jorge Suarez · Luis Negrete · Jose Ayon · Hiro Bonsol**

**Supervisor:** William Pourmajidi · DAMO-699-3 · Spring 2026

Research developed jointly across [Phase 1](https://github.com/LuisNegreteG/decision-trader-spy), [Phase 2](https://github.com/LuisNegreteG/decision_trader_spy_v2) and [Phase 3](https://github.com/LuisNegreteG/Machine-Learning-Trading-Decision-System-for-SPY). This portfolio edition retains the Phase 3 repository history and adds my contribution narrative, source materials, offline data audit and evidence-based visuals. See [provenance and limitations](portfolio/SOURCE_NOTES.md).

Academic research; no live trading system or proven deployable alpha is claimed.
