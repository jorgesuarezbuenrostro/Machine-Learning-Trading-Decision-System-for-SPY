# Defense Q&A — SPY Trading Decision System V3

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

**Q6. V3 had no ML on the holdout. Does that mean bootstrap CI is not reported?**
Correct. V3 Phase F3 ran in `benchmark_only_audit` mode — only the vol-targeted buy-and-hold benchmark and persistence null were evaluated on the holdout. No ML model was evaluated, so there is no ΔSharpe or bootstrap CI for ML. The walk-forward results (all cells negative ΔSharpe, best cell −0.59) were sufficient to establish the null before any holdout access. V2's CI (−4.02, +7.27) was from its 124-day holdout and the V3 design deliberately avoids the small-holdout-sample problem by not deploying a model that failed walk-forward.

**Q7. In V3, all cells had negative ΔSharpe in walk-forward. How does that compare to V2?**
V2 had a diagnostic challenger (H1: LR + technical, ΔSharpe +1.16 in validation, +1.02 in holdout) that showed positive signal but failed the CI threshold. V3's walk-forward result is a cleaner null: all 6 cells negative (best: −0.59 for H2 RF+technical), no positive ΔSharpe at all. The random null percentile is therefore not reported for V3 at the holdout level since no ML model was evaluated. The V3 null is established entirely at the walk-forward level.

**Q8. Why 45 outer folds in V3? What's the effect of fold count on your results?**
V3 uses a 14-year trainable window (2002–2016) with monthly refit and ~3-month test folds, yielding approximately 45 outer folds. V2 had 13 folds over its 5.5-year window. More folds provide more OOS evaluation points but shorter individual test windows. The expanded fold count in V3 provides a more comprehensive walk-forward evaluation. Sensitivity to fold count was not formally tested, which is a limitation.

## Category 3: Model and Feature Interpretation (4 questions)

**Q9. V3 used ~27 technical features instead of V2's 14. Did the additional features help?**
No. V3's technical feature set adds the MA100 stack (6 features), bb_position, return_10d, and EMA9/SMA20 crossover flags to V2's baseline. The expanded technical set still produced negative ΔSharpe (H1: −0.63). V2's technical-only cell (H1, LR) had positive ΔSharpe (+1.16), suggesting the additional features did not improve and may have added noise. See `reports/phase_e3_validation_report.md` for per-cell details.

**Q10. Why did adding macro and regime features (H4–H6) not help in V3?**
H4–H6 (macro+regime feature set) all produced more negative ΔSharpe than H1–H3 (technical only), with H6 (LGB+macro) at −1.04. Hypotheses: (a) 25 macro features (VIX, MOVE, TLT, CL=F, QQQ × 5 transforms) add noise without incremental daily-frequency signal; (b) macro signals operate at longer time horizons than the 1-day target; (c) even with ~3,357 training days, regularization may be insufficient to select relevant features from ~55+ total. This pattern mirrors V2's H4 result.

**Q11. How does the threshold tuning work, and does it introduce bias?**
The threshold grid [0.50, 0.525, 0.55, 0.575, 0.60] is tuned via inner CV (5 folds) inside each outer training fold. The objective is mean Sharpe difference vs vol-BH at 10 bps across inner validation folds. This is cost-aware tuning: we optimize for net-of-costs performance, not raw classification accuracy. Bias risk is controlled by: (a) tuning only on inner CV (not outer test), (b) holding the threshold grid fixed from E0 onward, and (c) evaluating final performance on data never seen during tuning.

**Q12. Is logistic regression appropriate for financial prediction? Isn't the problem non-linear?**
Logistic regression is a reasonable baseline and often competitive with complex models for financial prediction tasks with small samples. With n ~ 1,000 training rows and p ~ 14 features, a linear model with proper regularization typically matches or exceeds tree-based and neural models due to reduced overfitting. Empirically, H1 (LR) outperformed H2 (RF) in our experiment. Linear models also provide exact coefficient interpretability, which matters for academic credibility and regulatory compliance.

## Category 4: Finance and Business Decision (4 questions)

**Q13. V3's holdout was benchmark-only. What does the positive BH Sharpe (0.68) tell us?**
The V3 holdout (2017–2020) covers a generally positive period (2018 vol spike recovery, 2019 melt-up) before the COVID crash onset. The vol-targeted BH achieved Sharpe 0.68 and persistence null 1.16, which are economically reasonable for this period. The benchmark-only result confirms the strategy framework functions correctly. The absence of ML evaluation means we cannot make skill-vs-luck arguments for any model — the walk-forward evidence established the null before holdout.

**Q14. What does the V3 sensitivity analysis show?**
V3 sensitivity analysis covers the vol-targeted benchmark across a 108-cell grid (cost_bps × vol_target × max_leverage × ewma_halflife). Since no ML was deployed, there is no ML signal sensitivity to report. The benchmark performance (Sharpe 0.68) is robust across the grid. See `reports/final_sensitivity_v3.md`. V2's break-even cost result (>25 bps) applies to V2's H1 signal and is not transferable to V3.

**Q15. If you had to make a deployment decision today, what would you recommend?**
No deployment. V3 confirms V2's null result with no positive walk-forward signal across 6 cells, two feature sets, three model families, and a 14-year training window. The combined V2+V3 evidence provides strong support for the null. Recommendation: maintain vol-targeted buy-and-hold. For further development, pursue V4 with alternative data families (not GDELT) or lower-frequency signals, not a V4 re-run of the same technical/macro features.

**Q16. What would a significant result (CI lower > 0) have meant for deployment?**
Even with full statistical significance, additional safeguards would be needed before live deployment: (1) live paper trading for at least 6 months to verify signal doesn't decay in production; (2) market impact modeling for position sizing (we assumed linear costs); (3) operational infrastructure (execution system, monitoring, risk controls); (4) regulatory review if institutional. The research result would have been a necessary but not sufficient condition for deployment.

## Category 5: Sentiment and Sources (2 questions)

**Q17. Why did sentiment fail? Could you have used a different approach?**
GDELT returned 0 articles matching SPY-related search terms in the collection window. This was a data availability failure, not a methodology failure. Alternative approaches that were considered but not permitted by the locked methodology: Twitter/X data (not planned), LLM-based sentiment scoring (explicitly forbidden), paid data sources (forbidden). The GDELT collection infrastructure is available for a future run with improved rate-limit handling and broader search terms.

**Q18. The D9 gate mechanically rejected sentiment. Is that appropriate given the investment you made in Phase D?**
Yes. The D9 gate is a pre-committed quality standard set before any data was collected. Applying it mechanically — even when it means rejecting the data — is what prevents p-hacking. If we had allowed sentiment into the model despite poor coverage, we'd have no way to distinguish genuine signal from artifacts of sparse data. The rejection preserves the integrity of the headline result: whatever performance the model achieves, it does so without sentiment features that might have noise-fit the training period.

## Category 6: Limitations and Ethics / Implementation Support (2 questions)

**Q19. What is the most important limitation that future work should address?**
Signal family. V3's 45-fold walk-forward with all cells negative ΔSharpe suggests the predictability limit is not primarily a data-volume problem (V2's 5.5 years vs V3's 14 years) but a signal-family problem: technical and macro daily-frequency features may not contain reliable directional signal for SPY under these model classes. Future work should address the signal family — alternative data sources, lower-frequency targets, or richer non-linear signal architectures — rather than extending training history further.

**Q20. How did implementation support affect the research methodology and results?**
Development support resources were used for implementation assistance, debugging, test writing, and documentation review. All methodology decisions — research question, validation design, experiment matrix, deployment criteria, threshold grid, and statistical tests — were made by the researcher and documented in `docs/master_decision_log.md` before implementation. These resources did not select the model, choose hyperparameters, interpret results, or make any decision that could have biased outcomes toward a positive result. The project documentation provides the methodological basis for all final decisions.
