# SPY Trading Decision System V3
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
| yfinance | SPY (total return) | 2002-11-13 – 2020-03-26 |
| yfinance | ^VIX, TLT, QQQ | 2002-11-13 – 2020-03-26 |
| yfinance | CL=F (WTI oil), ^MOVE | 2002-11-13 – 2020-03-26 |
| FRED | DGS10 | 2002-11-13 – 2020-03-26 |

**~3,357 training days | 812 holdout days**

All data: immutable Parquet snapshots with SHA-256 integrity verification.
Sentiment (GDELT/FinBERT): mechanically rejected — inherited from V2 D9 gate (0% article coverage).

---

## Method

**Feature engineering:** ~27 technical indicators (V2 baseline + MA100 stack, bb_position, crossover flags) + 25 macro (VIX, MOVE, TLT, CL=F, QQQ × 5 transforms) + cross-asset and regime features. ~69 total columns. Three-layer leakage audit.

**Validation:** Expanding walk-forward CV, 45 outer folds, 10-day embargo, monthly refit. Inner CV (5-fold) for joint hyperparameter + threshold tuning.

**Models:** Logistic Regression (elastic-net, 15 combos), Random Forest (18 combos), LightGBM (24 combos) — 6 cells total. Null baselines: persistence and turnover-matched random (5,000 paths).

**Strategy:** Vol-targeted, long/cash only. Target vol = 15% ann., max leverage 1.5×, 20-day EWMA, open-to-open returns. Cost sweep: 0/5/10/25 bps.

**Statistical tests:** Stationary block bootstrap (10 days, 10,000 resamples, seed 2026); turnover-matched random null percentile.

---

## Validation Results (Phase E3 — Pre-Holdout)

Walk-forward OOS period: 2003–2016 (45 folds)

| Cell | Model | Feature Set | ΔSharpe @ 10 bps | Deployable |
|------|-------|-------------|-----------------|------------|
| H1 | LR | technical_v3 | −0.63 | No |
| H2 | RF | technical_v3 | −0.59 | No |
| H3 | LGB | technical_v3 | −0.84 | No |
| H4 | LR | technical+macro+regime | −0.71 | No |
| H5 | RF | technical+macro+regime | −0.63 | No |
| H6 | LGB | technical+macro+regime | −1.04 | No |

**No diagnostic challenger — all cells negative ΔSharpe**
- No model meets any deployment criterion → **deployment_status = no_ml_deployment**
- Phase F3 runs in **benchmark_only_audit** mode

---

## Result

**Holdout: 2017-01-01 to 2020-03-25 (812 trading days) — Benchmark-Only Audit**

> No ML model was evaluated on the V3 holdout. Phase F3 ran in `benchmark_only_audit` mode.

| Strategy | Sharpe |
|----------|--------|
| Vol-targeted buy-and-hold (0 bps) | +0.68 |
| Persistence null (10 bps) | +1.16 |

**No ML ΔSharpe to report** — all cells failed walk-forward deployment criteria.

V3 independently confirms V2's null result across a fundamentally different training window,
data sources (QQQ, WTI, ^MOVE), and market regime (pre-COVID vs post-COVID).

---

## Recommendation

**No ML deployment recommended.**

Both V2 (2020–2026) and V3 (2002–2020) studies failed to produce a deployable ML signal.
The combined evidence from two independent studies with different training windows provides
stronger support for the null hypothesis than either study alone.

**Recommended action:**
- Maintain vol-targeted buy-and-hold as primary strategy
- If further development is desired: (a) V4 with alternative data sources, or (b) shift to lower-frequency (weekly/monthly) signals where regime persistence may provide detectable edge

---

## Limitation

1. **No ML signal survived walk-forward** — extended history and richer features did not produce a deployable signal; predictability limit may reflect genuine EMH for daily SPY direction
2. **Sentiment rejected (inherited)** — GDELT/FinBERT excluded from V2; multi-source hypothesis remains partially untested
3. **Crisis-regime coverage** — holdout includes only 9 crisis-regime days; COVID crash onset is the boundary
4. **AI tool usage** — implementation accelerated with Claude Code (Anthropic); all methodology decisions made by researcher

---

## Holdout Integrity

- No ML winner selected (all cells failed) — holdout integrity preserved ✓
- `data/results/holdout_access_v3.log` had zero entries before Phase F3 ✓
- Final holdout accessed exactly once, under `@look_once("final_holdout_v3")` ✓
- `state/holdout_access_v3.lock` prevents second execution ✓

*Two independent studies (V2: 2020–2026, V3: 2002–2020) with rigorous holdout integrity both confirm the null: daily SPY direction is not predictable by these signal families.*
