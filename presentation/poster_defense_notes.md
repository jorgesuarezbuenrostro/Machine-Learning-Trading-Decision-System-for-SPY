# Poster Defense Notes — SPY Trading Decision System V2

## Core Narrative (30-second pitch)

"We built a machine learning trading signal for SPY using free data and strict walk-forward validation. The signal consistently beats buy-and-hold in both the validation period and the final holdout—but doesn't pass our statistical bar. The honest answer is: no deployment, but promising enough to watch."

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

**Q: Why only 13 folds? Isn't that a small sample?**
A: With a 5-year training window and ~3-month test folds, 13 folds × ~63 days = ~820 OOS days (some overlap with embargo). Fewer larger folds reduce variance but increase bias; more smaller folds give noisy individual estimates. Monthly refit matches typical institutional practice.

**Q: Why not use time-series CV libraries like sklearn's TimeSeriesSplit?**
A: TimeSeriesSplit doesn't support embargos between train and test. Our custom implementation enforces a 10-trading-day embargo to prevent leakage from short-term autocorrelation in returns. This is standard in financial ML.

**Q: What's the stationary block bootstrap and why does it matter?**
A: Daily returns are autocorrelated (momentum, volatility clustering). Standard i.i.d. bootstrap underestimates uncertainty. The Politis-Romano stationary block bootstrap resamples contiguous blocks of length ~ Geometric(1/10), preserving local temporal structure. Our 10-day expected block length is conservative but appropriate.

**Q: The random null percentile is 99.9% in validation but 75.5% in holdout. What explains the drop?**
A: Two possible explanations: (1) genuine regime shift—the Oct 2025–Mar 2026 period was uniformly bearish, different from training-period market structure; (2) statistical noise from small holdout sample (124 days vs 745 validation days). With 5,000 random paths and 124-day returns, the random distribution is itself noisier. We can't fully distinguish these explanations.

### Model and Feature Interpretation

**Q: Why logistic regression instead of neural networks?**
A: Neural networks are explicitly prohibited by our locked methodology. More importantly, logistic regression with elastic-net gives sparse, interpretable coefficients and doesn't overfit on 1,184 training rows. With n ~ 1000, a linear model is typically competitive with more complex models after proper regularization.

**Q: Which technical features matter most?**
A: From Phase E feature importance (elastic-net coefficients): MA crossover gaps (particularly ema9_ma20_gap) and momentum features (return_5d) tend to have the largest non-zero coefficients. Bollinger width (volatility signal) also appears consistently. Full results in `data/results/phase_e/feature_importance/importance_logistic_regression.parquet`.

**Q: Why didn't the macro and regime features help?**
A: H4 (LR + Tech+Macro+Regime) showed negative ΔSharpe. Hypothesis: the additional features (VIX, MOVE, USO) add noise without signal in this period. The elastic-net regularization may have been insufficient to prevent overfitting on the 20 macro features. Alternatively, macro signals have longer horizons than our 1-day target.

**Q: How is the threshold tuned?**
A: Inner CV (5-fold) within each outer training fold. Threshold grid: [0.50, 0.525, 0.55, 0.575, 0.60]. Objective: mean Sharpe difference vs vol-BH at 10 bps across inner validation folds. Tie-breaking: lower max drawdown, then lower turnover, then lower complexity score.

### Finance and Business Decision

**Q: If ΔSharpe is +1.02, why not deploy?**
A: Two reasons: (1) the 95% bootstrap CI includes zero—with 124 holdout days, we lack statistical power to distinguish true alpha from luck; (2) the random null percentile (75.5%) means a turnover-matched random signal has a 24.5% chance of doing as well. That's not a signal we'd bet money on.

**Q: What's the economic significance of the holdout result?**
A: Both strategies lose money in this period (SPY was down). The ML strategy loses much less (Sharpe −0.20 vs −1.22 for BH). In dollar terms: on $1M, the ML strategy significantly reduces drawdown. The strategy is essentially timing cash exits more effectively. But with 124 days of evidence, this could still be luck.

**Q: When would you recommend deployment?**
A: When cumulative OOS exceeds ~500 days AND CI lower is positive at the primary cost level (10 bps). Based on current trajectory, this might be reached with another 12–18 months of live paper trading. Additionally, re-collecting GDELT sentiment data (with better rate-limit handling) and including the full experiment matrix would strengthen the evidence base.

**Q: What's the transaction cost sensitivity?**
A: Break-even cost is above 25 bps—the highest level we tested. At 25 bps, ΔSharpe is still +0.07. This means the signal is robust even under very conservative cost assumptions (25 bps round-trip is extreme for SPY ETF, typical spreads are < 1 bp). The primary risk is not transaction costs but signal decay over time.

### Sentiment and Sources

**Q: Why did you exclude sentiment?**
A: Mechanically: GDELT article coverage was 0% in the training window. The D9 gate requires ≥ 80% monthly coverage, ≥ 70% trading-day coverage, and ≥ 98% FinBERT completion. All criteria failed because the GDELT API returned no parseable articles during data collection. The failure was documented and traceable.

**Q: Could you have used Twitter/Reddit instead?**
A: Reddit data is in the system as an appendix-only source (never used for headline claims). The methodology explicitly prohibits using Reddit for model selection. Twitter/X was not planned as a data source. Adding new data sources after Phase D would violate the locked methodology.

### Limitations and Ethics

**Q: What are the biggest limitations?**
A: (1) 124-day holdout is very short for rigorous statistical inference; (2) sentiment exclusion means the "multi-source" hypothesis was not fully tested; (3) all testing in a single holdout period—no multiple evaluation windows; (4) the model was implemented with AI assistance, which could introduce subtle biases (see AI disclosure).

**Q: Is this system appropriate for live trading?**
A: No, based on current evidence. Even if we overcame the statistical hurdles, additional safeguards would be needed: live paper trading for 12+ months, transaction cost modeling beyond simple linear, market impact assessment for position sizing, operational infrastructure. This is a research prototype, not a production system.

**Q: What ethical considerations apply?**
A: Methodology commits to not biasing toward positive outcomes (null result is acceptable). AI disclosure is unconditional. All data from free sources reduces information asymmetry concerns. The strategy is long/cash only (no shorting), reducing potential negative market impact.

---

## Quick Stats (for memory)

- Training period: 2020-03-27 to 2025-09-30 (1,184 days)
- Holdout: 2025-10-01 to 2026-03-30 (124 days)
- Features: 14 technical
- Models evaluated: LR (15 combos), RF (18 combos)
- Outer folds: 13 | Inner folds: 5 | Embargo: 10 days
- Threshold grid: [0.50, 0.525, 0.55, 0.575, 0.60]
- Bootstrap: 10,000 resamples, block=10, seed=2026
- Random null: 5,000 paths
- Holdout ML Sharpe: −0.20 | BH: −1.22 | ΔSharpe: +1.02
- CI (95%): (−4.02, +7.27) | p-value: 0.70
- Random null percentile: 75.5%
- Validation ΔSharpe: +1.16 | Random null pct: 99.9%
- Deployment status: diagnostic_challenger_only → **no deployment**
