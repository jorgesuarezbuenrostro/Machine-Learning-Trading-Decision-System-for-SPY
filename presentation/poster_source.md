# SPY Trading Decision System V2
## Walk-Forward Validated ML Tactical Allocation

**DAMO-699 Capstone | Graduate Analytics Program | May 2026**

---

## Problem

Can a machine learning signal—trained on freely available market data with strict walk-forward validation—improve upon a passive, volatility-targeted buy-and-hold SPY strategy after realistic transaction costs?

**Research question:** Does a multi-source ML signal produce higher out-of-sample Sharpe than vol-targeted buy-and-hold SPY, with improvement statistically distinguishable from a turnover-matched random signal?

---

## Data

| Source | Series | Period |
|--------|--------|--------|
| yfinance | SPY (total return) | 2020-03-27 – 2026-03-30 |
| yfinance | ^VIX, USO, TLT | 2020-03-27 – 2026-03-30 |
| CBOE/ICE | MOVE Index | 2020-03-27 – 2026-03-17 |
| FRED | DGS10 | 2020-03-27 – 2026-03-30 |

**1,184 training days | 124 holdout days**

All data: immutable Parquet snapshots with SHA-256 integrity verification.
Sentiment (GDELT/FinBERT): mechanically rejected at Phase D gate (0% article coverage).

---

## Method

**Feature engineering:** 14 technical indicators (EMA, MA crossovers, Bollinger width, returns, volume ratio). All features are pure functions with three-layer leakage audit.

**Validation:** Expanding walk-forward CV, 13 outer folds, 10-day embargo, monthly refit. Inner CV (5-fold) for joint hyperparameter + threshold tuning.

**Models:** Logistic Regression (elastic-net, 15 combos), Random Forest (18 combos). Null baselines: persistence and turnover-matched random (5,000 paths).

**Strategy:** Vol-targeted, long/cash only. Target vol = 15% ann., max leverage 1.5×, 20-day EWMA, open-to-open returns. Cost sweep: 0/5/10/25 bps.

**Statistical tests:** Stationary block bootstrap (10 days, 10,000 resamples, seed 2026); turnover-matched random null percentile.

---

## Validation Results (Phase E — Pre-Holdout)

Walk-forward OOS period: 745 days (2020-03-27 to 2025-09-30)

| Model | ΔSharpe @ 10 bps | CI 95% Lower | Random Null %ile |
|-------|-----------------|--------------|-----------------|
| **H1: LR + Technical** | **+1.16** | −5.83 | **99.9%** |
| H2: RF + Technical | <0 | — | — |
| H4: LR + Tech+Macro | <0 | — | — |

**Diagnostic challenger selected: H1 (LR + Technical)**
- Positive ΔSharpe and no leakage failure
- CI wide due to n = 745 OOS days (requires ~500+ for adequate power)
- No model meets all 5 deployment criteria → **deployment_status = no_ml_deployment**

---

## Result

**Holdout: 2025-10-01 to 2026-03-30 (124 trading days) — Diagnostic Audit Only**

| Strategy | Sharpe |
|----------|--------|
| Vol-targeted buy-and-hold (0 bps) | −1.22 |
| ML: H1 — LR + Technical (10 bps) | −0.20 |
| Persistence null (10 bps) | −2.17 |

**ΔSharpe = +1.02** — positive and consistent with Phase E evidence

| Statistical Test | Result |
|-----------------|--------|
| Bootstrap 95% CI | (−4.02, +7.27) → spans zero |
| p-value (two-sided) | 0.70 |
| Random null percentile | 75.5% |
| Significant improvement | **No** |

**Break-even cost: >25 bps** — signal adds value across the entire tested cost range.

---

## Recommendation

**No ML deployment recommended.**

The positive ΔSharpe (+1.02 holdout) is economically meaningful—the ML signal reduces drawdown versus passive buy-and-hold in a challenging market period. However, statistical evidence is insufficient: bootstrap CI spans zero and random null percentile is below 95%.

**Recommended action:**
- Maintain vol-targeted buy-and-hold as primary strategy
- Monitor H1 signal in paper-trading mode for 12–18 additional months
- Re-evaluate once cumulative OOS exceeds ~500 days

---

## Limitation

1. **Holdout n = 124 days** — severely limits statistical power; CI lower > 0 requires ΔSharpe ~1.8–2.0 with this sample size
2. **Sentiment rejected** — GDELT/FinBERT excluded due to 0% article coverage; multi-source hypothesis partially untested
3. **Uniform holdout regime** — 100% bull-trend, 0% crisis days; no regime-conditional evidence
4. **AI tool usage** — implementation accelerated with Claude Code (Anthropic); all methodology decisions made by researcher

---

## Holdout Integrity

- Winner (H1) selected before holdout access ✓
- `data/results/holdout_access.log` had zero entries at selection time ✓
- Final holdout accessed exactly once, under `@look_once("final_holdout")` ✓
- `state/holdout_access.lock` prevents second execution ✓

*This research demonstrates that rigorous walk-forward validation with proper holdout integrity can distinguish between economically meaningful signals and statistically defensible ones.*
