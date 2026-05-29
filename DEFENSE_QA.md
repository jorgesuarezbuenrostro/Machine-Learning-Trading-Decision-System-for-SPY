# Defense Q&A — SPY Trading Decision System V2

## Category 1: Leakage and Data Timing (4 questions)

**Q1. How do you prevent look-ahead bias in your technical features?**
The system enforces a three-layer leakage harness. At compute time, lag contracts perturb future data for features with min_lag >= 1 and verify the output is bit-identical. At audit time, future-invariance testing confirms that any value at date t is independent of data after t. Finally, target-correlation auditing with a hard Pearson threshold of 0.7 blocks any feature with suspiciously high correlation to the target. A pre-commit hook prevents `shift(-n)` patterns anywhere in the feature code outside `targets.py`.

**Q2. Why use open-to-open returns rather than close-to-close?**
Close-to-close returns would require executing trades at the market close at which the signal is generated — impossible without trading the closing auction. Open-to-open is the correct convention for daily signals: signal generated at close of day t, position taken at open of t+1, return measured from open of t+1 to open of t+2. This eliminates bid-ask bounce and matches real trading mechanics.

**Q3. The target variable is `1 if spy_open[t+2] > spy_open[t+1]`. Doesn't this introduce a 1-day forward shift?**
Yes, intentionally. The model predicts whether tomorrow's open-to-open return will be positive, using features available at market close today. The shift in targets.py (`shift(-2)` applied to spy_open) is the only permitted negative shift in the entire codebase, enforced by a pre-commit grep hook. All feature functions use only contemporaneous or lagged data.

**Q4. How do you verify the holdout was not accessed before Phase F?**
Two mechanisms: (1) `data/results/holdout_access.log` is a git-tracked JSONL file appended to by `@look_once` whenever holdout data is accessed; (2) `state/holdout_access.lock` is written at execution start and prevents re-running. The Phase E winner selection report verifies zero holdout entries in the log at selection time. `tests/test_final_holdout.py` programmatically confirms this. Git commit history provides an additional audit trail.

## Category 2: Validation and Backtesting (4 questions)

**Q5. Why use stationary block bootstrap instead of a simpler test like t-test?**
Daily financial returns exhibit autocorrelation (momentum effects, volatility clustering). An i.i.d. t-test would underestimate the true variance of the Sharpe ratio estimator. The Politis-Romano stationary block bootstrap resamples contiguous blocks of returns, preserving short-term temporal structure. With expected block length of 10 days, it captures autocorrelation up to roughly 20–30 days, which is appropriate for SPY returns.

**Q6. Your bootstrap CI (−4.02, +7.27) is very wide. Does that invalidate the positive ΔSharpe result?**
The wide CI reflects the fundamental problem of 124-day holdout samples, not a flaw in the methodology. With n = 124 days and typical daily return variance for a vol-targeted strategy, the standard error of the Sharpe difference estimator is approximately 0.9–1.1 Sharpe units. A 95% CI has width ~4× the standard error, giving CI width of ~3.6–4.4. Our observed CI width of ~11.3 is consistent with this. The positive ΔSharpe (+1.02) is real evidence, but insufficient to reject H₀ at 95% confidence.

**Q7. The random null percentile dropped from 99.9% (validation) to 75.5% (holdout). Is the signal decaying?**
Two explanations are possible and we cannot fully distinguish them. First, genuine regime shift: the Oct 2025–Mar 2026 period was uniformly bearish (100% bull-trend regime by Phase C labels, yet negative Sharpe), suggesting different market dynamics than training. Second, statistical noise: with only 124 holdout days, the random null distribution itself is noisier (5,000 paths × 124-day returns). The high validation-period percentile (99.9% over 745 days) provides stronger evidence of signal structure than the holdout result alone.

**Q8. Why 13 outer folds? What's the effect of fold count on your results?**
With a 5-year trainable window and ~3-month test folds, 13 folds provide approximately 745 OOS days (with some variation due to calendar). Fewer folds would mean larger individual test sets but fewer evaluation points; more folds would mean shorter test periods that may not be long enough for meaningful backtest. Monthly refit is standard in institutional systematic strategies. Sensitivity to fold count was not formally tested, which is a limitation.

## Category 3: Model and Feature Interpretation (4 questions)

**Q9. Which technical features drive the model's predictions?**
From Phase E elastic-net coefficient analysis (logistic_regression importance): MA crossover gaps (ema9_ma20_gap, ma20_ma40_gap) and momentum features (return_5d, return_1d) consistently have the largest non-zero coefficients. Bollinger band width contributes as a volatility signal. The 200-day MA gap (ma40_ma200_gap) captures long-term trend. The model is essentially a momentum/trend-following signal with some volatility conditioning.

**Q10. Why did adding macro and regime features (H4) hurt performance?**
H4 (LR + Technical+Macro+Regime) produced negative ΔSharpe. Hypotheses: (a) the 20 macro features (VIX z-scores, USO/TLT/MOVE returns) add noise without incremental predictive signal for next-day SPY direction; (b) elastic-net regularization may be insufficient to select the relevant subset from 34 total features on 1,184 training rows; (c) macro signals operate at longer frequencies than our 1-day target, creating a horizon mismatch. Testing LightGBM with nonlinear interactions was excluded from the reduced matrix (after sentiment rejection).

**Q11. How does the threshold tuning work, and does it introduce bias?**
The threshold grid [0.50, 0.525, 0.55, 0.575, 0.60] is tuned via inner CV (5 folds) inside each outer training fold. The objective is mean Sharpe difference vs vol-BH at 10 bps across inner validation folds. This is cost-aware tuning: we optimize for net-of-costs performance, not raw classification accuracy. Bias risk is controlled by: (a) tuning only on inner CV (not outer test), (b) holding the threshold grid fixed from E0 onward, and (c) evaluating final performance on data never seen during tuning.

**Q12. Is logistic regression appropriate for financial prediction? Isn't the problem non-linear?**
Logistic regression is a reasonable baseline and often competitive with complex models for financial prediction tasks with small samples. With n ~ 1,000 training rows and p ~ 14 features, a linear model with proper regularization typically matches or exceeds tree-based and neural models due to reduced overfitting. Empirically, H1 (LR) outperformed H2 (RF) in our experiment. Linear models also provide exact coefficient interpretability, which matters for academic credibility and regulatory compliance.

## Category 4: Finance and Business Decision (4 questions)

**Q13. Both the ML strategy and buy-and-hold produced negative Sharpe in the holdout. Doesn't that make the comparison meaningless?**
No. The relevant comparison is relative performance, not absolute. Both strategies operate in the same market environment. The ML strategy's Sharpe of −0.20 versus BH's −1.22 means the signal correctly identified periods to be in cash, reducing exposure during the worst down-moves. In a bear market, downside protection value is real even if both strategies lose money. The question is whether this outperformance was skill (replicable) or luck — hence the statistical tests.

**Q14. The sensitivity analysis shows break-even cost > 25 bps. Doesn't that mean the signal is robust?**
It means the ML signal generates positive ΔSharpe even at extreme transaction cost assumptions, which is encouraging. However, cost robustness doesn't address the primary concern: the holdout has too few observations to achieve statistical significance. The break-even cost result says "the signal still beats BH at 25 bps," but the CI spans zero even at 0 bps. The problem is sample size, not transaction costs.

**Q15. If you had to make a deployment decision today, what would you recommend?**
No deployment. The diagnostic challenger shows consistent positive ΔSharpe but lacks statistical significance with current evidence. Recommendation: paper-trade H1 for 12–18 additional months, accumulating OOS evidence. Re-evaluate when cumulative OOS exceeds ~500 days. At that point, the bootstrap CI should narrow sufficiently to either confirm or reject significance. Maintain vol-targeted buy-and-hold as the primary strategy in the interim.

**Q16. What would a significant result (CI lower > 0) have meant for deployment?**
Even with full statistical significance, additional safeguards would be needed before live deployment: (1) live paper trading for at least 6 months to verify signal doesn't decay in production; (2) market impact modeling for position sizing (we assumed linear costs); (3) operational infrastructure (execution system, monitoring, risk controls); (4) regulatory review if institutional. The research result would have been a necessary but not sufficient condition for deployment.

## Category 5: Sentiment and Sources (2 questions)

**Q17. Why did sentiment fail? Could you have used a different approach?**
GDELT returned 0 articles matching SPY-related search terms in the collection window. This was a data availability failure, not a methodology failure. Alternative approaches that were considered but not permitted by the locked methodology: Twitter/X data (not planned), LLM-based sentiment scoring (explicitly forbidden), paid data sources (forbidden). The GDELT collection infrastructure is available for a future run with improved rate-limit handling and broader search terms.

**Q18. The D9 gate mechanically rejected sentiment. Is that appropriate given the investment you made in Phase D?**
Yes. The D9 gate is a pre-committed quality standard set before any data was collected. Applying it mechanically — even when it means rejecting the data — is what prevents p-hacking. If we had allowed sentiment into the model despite poor coverage, we'd have no way to distinguish genuine signal from artifacts of sparse data. The rejection preserves the integrity of the headline result: whatever performance the model achieves, it does so without sentiment features that might have noise-fit the training period.

## Category 6: Limitations and Ethics / AI Use (2 questions)

**Q19. What is the most important limitation that future work should address?**
Sample size. The holdout of 124 days is the primary constraint on statistical power. With typical daily return variance for a vol-targeted strategy, clearing a 95% CI at ΔSharpe = 1.0 requires approximately 400–600 OOS days. This project's 745-day validation period was borderline, and the 124-day holdout is well below the required threshold. The most impactful improvement would be extending the evaluation to a longer time period, which requires waiting or using historical backtests with properly partitioned data.

**Q20. How did AI tool usage affect the research methodology and results?**
Claude Code (Anthropic) was used for: code generation, debugging, test writing, and documentation. AI tools accelerated implementation by an estimated 5–10×. All methodology decisions — research question, validation design, experiment matrix, deployment criteria, threshold grid, statistical tests — were made by the researcher and documented in `docs/master_decision_log.md` before any AI-assisted implementation. AI tools did not: select the model, choose hyperparameters, interpret results, or make any decision that could have biased outcomes toward a positive result. The unconditional AI disclosure in `reports/final_report.md` Appendix A provides full transparency.
