# Poster Defense Notes — SPY Trading Decision System V3

## Core Narrative (30-second pitch)

"We ran two independent ML studies on SPY — V2 using 2020–2026 data and V3 using 2002–2020 data with richer features and 45 walk-forward folds. Both found the same thing: no ML signal meets the pre-committed deployment criteria. V3 strengthens the case because all 6 model-feature combinations had negative walk-forward ΔSharpe — not even a diagnostic challenger. The honest answer is: extended history and richer macro features don't help. No deployment."

---

## Expected Questions and Responses

### Leakage and Data Timing

**Q: How do you ensure there's no look-ahead bias in your features?**
A: Three-layer enforcement: (1) compute-time lag contracts that perturb future data and verify outputs don't change; (2) future-invariance audit at feature-panel build time; (3) target-correlation audit with hard Pearson threshold of 0.7. A pre-commit hook blocks any `shift(-n)` outside the targets file. All 14 technical features have `min_lag >= 1`.

**Q: Why open-to-open returns instead of close-to-close?**
A: Signal is generated at market close. If we used close prices, we'd need to execute at the same close—impossible without trading at the auction. Open-to-open: signal at close of day t, execution at open of t+1, return measured from open of t+1 to open of t+2. This matches actual trading mechanics.

**Q: When was the holdout accessed?**
A: Exactly once, in Phase F task F2. The holdout_access.log file (git-tracked) had zero entries when the winner was selected in Phase E. The `@look_once` decorator raises HoldoutAlreadyTouchedError on any subsequent call.

**Q: What's in the holdout log?**
A: A JSONL file with one entry per function call: timestamp, git commit, caller module, holdout_id. It's git-tracked so any pre-Phase-F access would be visible in commit history.

### Validation and Backtesting

**Q: Why 45 folds? How does fold count affect your results?**
A: With a 14-year training window (2002–2016) and ~3-month test folds, 45 folds provide approximately 3,357 training days with monthly refit cadence. More folds mean more evaluation points and smaller individual test sets; fewer folds mean larger sets but fewer points. Monthly refit matches typical institutional practice.

**Q: Why not use time-series CV libraries like sklearn's TimeSeriesSplit?**
A: TimeSeriesSplit doesn't support embargos between train and test. Our custom implementation enforces a 10-trading-day embargo to prevent leakage from short-term autocorrelation in returns. This is standard in financial ML.

**Q: What's the stationary block bootstrap and why does it matter?**
A: Daily returns are autocorrelated (momentum, volatility clustering). Standard i.i.d. bootstrap underestimates uncertainty. The Politis-Romano stationary block bootstrap resamples contiguous blocks of length ~ Geometric(1/10), preserving local temporal structure. Our 10-day expected block length is conservative but appropriate.

**Q: All 6 cells had negative ΔSharpe in walk-forward. Isn't that a stronger null than V2?**
A: Yes. V2 had a diagnostic challenger (H1, LR+technical, ΔSharpe +1.02) that showed some positive signal but lacked statistical power. V3 has no positive cell at all — the best result is H2 at −0.59. The V3 result is a cleaner null: the extended history and richer features not only failed to improve, they produced consistently negative results in walk-forward.

### Model and Feature Interpretation

**Q: Why logistic regression instead of neural networks?**
A: Neural networks are explicitly prohibited by our locked methodology. More importantly, logistic regression with elastic-net gives sparse, interpretable coefficients. With n ~ 3,357 training days, regularization is still important. All three model families (LR, RF, LGB) were evaluated — none produced a positive ΔSharpe, so model class doesn't explain the null result.

**Q: Which technical features matter most?**
A: From Phase E feature importance (elastic-net coefficients): MA crossover gaps (particularly ema9_ma20_gap) and momentum features (return_5d) tend to have the largest non-zero coefficients. Bollinger width (volatility signal) also appears consistently. Full results in `data/results/phase_e/feature_importance/importance_logistic_regression.parquet`.

**Q: Why didn't the macro and regime features help?**
A: H4 (LR + Tech+Macro+Regime) showed negative ΔSharpe. Hypothesis: the additional features (VIX, MOVE, USO) add noise without signal in this period. The elastic-net regularization may have been insufficient to prevent overfitting on the 20 macro features. Alternatively, macro signals have longer horizons than our 1-day target.

**Q: How is the threshold tuned?**
A: Inner CV (5-fold) within each outer training fold. Threshold grid: [0.50, 0.525, 0.55, 0.575, 0.60]. Objective: mean Sharpe difference vs vol-BH at 10 bps across inner validation folds. Tie-breaking: lower max drawdown, then lower turnover, then lower complexity score.

### Finance and Business Decision

**Q: No ML was even evaluated on the holdout. What does that tell us?**
A: It tells us the walk-forward evidence was sufficiently negative that no model qualified even as a diagnostic challenger. V3's pre-committed criteria require at least ΔSharpe > 0 in walk-forward to access the holdout for ML evaluation. All 6 cells failed that bar, so the holdout remains clean: benchmark-only. The null is established at the walk-forward level, not just at the holdout.

**Q: What's the economic significance of the holdout result?**
A: The V3 holdout (2017–2020) covers the 2018 vol spike, 2019 melt-up, and COVID crash onset — three distinct market regimes. The vol-targeted buy-and-hold achieved Sharpe 0.68 and the persistence null 1.16. Since no ML was evaluated, we can't make comparative claims. The positive benchmark Sharpe confirms the vol-targeting framework works as expected in this period.

**Q: What would you recommend for a V4 study?**
A: Two paths: (a) alternative data sources — not GDELT, which had 0% coverage; consider paid news feeds or alternative sentiment; (b) shift to lower-frequency (weekly/monthly) signals where regime persistence may provide detectable edge. The combined V2+V3 evidence makes a V4 case for daily-frequency technical/macro features weak without new data families.

**Q: What does the sensitivity analysis show for V3?**
A: Since no ML was deployed, the sensitivity analysis covers the vol-targeted benchmark only (108-cell grid: cost_bps × vol_target × max_leverage × ewma_halflife). The vol-targeted BH benchmark is robust across the grid. See `reports/final_sensitivity_v3.md`. Transaction cost sensitivity for ML is not applicable — there is no ML signal to evaluate.

### Sentiment and Sources

**Q: Why did you exclude sentiment?**
A: Mechanically: GDELT article coverage was 0% in the training window. The D9 gate requires ≥ 80% monthly coverage, ≥ 70% trading-day coverage, and ≥ 98% FinBERT completion. All criteria failed because the GDELT API returned no parseable articles during data collection. The failure was documented and traceable.

**Q: Could you have used Twitter/Reddit instead?**
A: Reddit data is in the system as an appendix-only source (never used for headline claims). The methodology explicitly prohibits using Reddit for model selection. Twitter/X was not planned as a data source. Adding new data sources after Phase D would violate the locked methodology.

### Limitations and Ethics

**Q: What are the biggest limitations?**
A: (1) All 6 ML cells produced negative ΔSharpe — the predictability limit may be inherent to daily SPY direction for these signal families; (2) sentiment exclusion means the "multi-source" hypothesis was not fully tested in either study; (3) V3 holdout covers only 812 days (2017–2020) — post-COVID recovery (2020–2026) is V2's territory; (4) the model was implemented with AI assistance (Claude Code, Anthropic); all methodology decisions made by researcher.

**Q: Is this system appropriate for live trading?**
A: No, based on current evidence. Even if we overcame the statistical hurdles, additional safeguards would be needed: live paper trading for 12+ months, transaction cost modeling beyond simple linear, market impact assessment for position sizing, operational infrastructure. This is a research prototype, not a production system.

**Q: What ethical considerations apply?**
A: Methodology commits to not biasing toward positive outcomes (null result is acceptable). AI disclosure is unconditional. All data from free sources reduces information asymmetry concerns. The strategy is long/cash only (no shorting), reducing potential negative market impact.

---

## Quick Stats (for memory)

- Training period: 2002-11-13 to 2016-12-31 (~3,357 days, ~14 years)
- Holdout: 2017-01-01 to 2020-03-25 (812 days, benchmark-only audit)
- Features: ~27 technical + 25 macro + cross-asset + regimes (~69 total columns)
- Models evaluated: LR (15 combos), RF (18 combos), LGB (24 combos) — 6 cells total
- Outer folds: 45 | Inner folds: 5 | Embargo: 10 days
- Threshold grid: [0.50, 0.525, 0.55, 0.575, 0.60]
- Bootstrap: 10,000 resamples, block=10, seed=2026
- Random null: 5,000 paths
- Holdout: No ML evaluated — benchmark_only_audit mode
- Holdout BH Sharpe @ 0 bps: +0.68 | Persistence @ 10 bps: +1.16
- Walk-forward best cell ΔSharpe @ 10 bps: −0.59 (H2: RF + technical)
- No diagnostic challenger (all cells negative ΔSharpe)
- Deployment status: **no_ml_deployment** (all criteria failed)
