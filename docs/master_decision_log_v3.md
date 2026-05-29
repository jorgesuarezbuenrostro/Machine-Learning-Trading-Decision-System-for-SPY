# Master Decision Log — V3

V3 is a separate study from V2. V2's result (null result, no ML deployment) stands.
This log records V3-specific decisions; inherit V2's decisions unless overridden here.

## Window and Holdout

- **V3-W1:** Universe 2002-11-13 → 2020-03-26 (^MOVE yfinance inception dictates start).
- **V3-W2:** Trainable 2002-11-13 → 2016-12-31; Final holdout 2017-01-01 → 2020-03-26 (~820 days, pre-V2 carve-out, never touched before Phase F3).
- **V3-W3:** 2020-04-01 onward belongs to V2's published report and is excluded from V3 entirely.

## Data Sources

- **V3-D1:** ^MOVE allowed via yfinance (`allow_yfinance_move: true` in config/v3/data.yaml). A Phase A3 quality gate checks gap count and spot-verifies values. Fallback to TLT realized-vol if gate fails.
- **V3-D2:** USO replaced by CL=F (WTI front-month futures) via yfinance. Rollover artifacts are flagged in the A3 quality gate. V2's USO is never referenced in V3.
- **V3-D3:** QQQ added as a macro asset (close-only, 5 transforms). Inception 1999-03-10 — pre-dates V3 window; no coverage gap.
- **V3-D4:** Sentiment dropped entirely (GDELT 2015-only; V2 D9 gate rejected sentiment).

## Features

- **V3-F1:** MA100 stack added (6 features). All min_lag=0.
- **V3-F2:** return_10d and bb_position added to technical.
- **V3-F3:** Crossover event flags added (at minimum ema9 ↔ sma20 up/down).
- **V3-F4:** 3 MOVE-based interactions added: bb_width×move_z20, return_5d×move_z20, tlt_ret_1d×move_ret_1d.

## Methodology

All V2 methodology decisions apply unchanged unless overridden here:
- B-D1 through B-D9, C-D1 through C-D13 carry over.
- **V3-M1:** Walk-forward estimated ~45–55 outer folds (V2: 13) due to 15-year training window.
- **V3-M2:** COVID-include/exclude ablation from V2 is NOT applicable (COVID falls in V3's holdout).
- **V3-M3:** Pre-2008 / post-2008 split IS an applicable ablation if a winner is selected.
