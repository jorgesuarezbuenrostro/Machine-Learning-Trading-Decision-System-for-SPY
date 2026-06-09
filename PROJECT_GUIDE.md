# Project Guide

This file provides project guidance, repository conventions, implementation notes, and development standards for contributors working on this Capstone repository.

---

## 1. Project Identity

This is **DAMO-699 Capstone — SPY Trading Decision System V3**, a graduate-level analytics capstone building on the DAMO-699 V2 baseline. The project implements a fully reproducible, walk-forward-validated, multi-source ML trading decision system for SPY using strictly free data sources. Implementation follows a structured phase-based workflow, with each phase validated through verification procedures and reviewed by the project team before proceeding. The project is academic in nature and must meet publication-quality standards of methodological rigor, reproducibility, and interpretability.

**Research question (exact wording, locked):**
> Does a multi-source ML signal, deployed as a vol-targeted long/cash SPY strategy under realistic transaction costs and walk-forward validation, produce higher out-of-sample Sharpe than vol-targeted buy-and-hold SPY, with the improvement being (a) statistically distinguishable from a turnover-matched random signal and (b) robust across volatility regimes?

**A null result is a valid and acceptable headline outcome.** Never bias implementation choices toward producing a positive result.

---

## 2. What Is Locked — Cannot Change Without Explicit User Approval

### Strategy
- Daily cadence, long/cash only (no long/short in primary deliverable)
- Vol-targeted sizing: 15% annualized target, 1.5× max leverage, 20-day EWMA vol
- Signal at EOD; position executed at next-day open (open-to-open convention)
- Three-way comparison: (1) buy-and-hold SPY, (2) vol-targeted BH SPY, (3) vol-targeted ML strategy
- Headline claim is (3) vs (2)
- Cost sweep: 0, 5, 10, 25 bps round-trip
- Sensitivity grid: vol_target ∈ {10,15,20}%, max_leverage ∈ {1.0,1.5,2.0}, ewma_halflife ∈ {10,20,40}

### Models
- Logistic Regression with elastic net: exactly 15 hyperparameter combinations
- Random Forest: exactly 18 combinations
- LightGBM: exactly 24 combinations
- Persistence null and turnover-matched random null are first-class models
- **Forbidden:** neural networks of any kind, ensemble stacking, RL, Bayesian/adaptive hyperparameter search, exhaustive GridSearch beyond the defined combinations, conformal prediction, portfolio optimization, dynamic threshold adaptation

### Data
- Sources: yfinance (SPY, VIX, QQQ, TLT, CL=F, ^MOVE), FRED API (DGS10). GDELT rejected at D9 gate (0% coverage, inherited from V2). Reddit: appendix-only.
- Storage: local Parquet only; `data/raw/` is immutable after write
- **Forbidden:** Spark, Databricks, any database, paid data sources, alternative data beyond GDELT/Reddit, LLM-based sentiment scoring

### Window
- Full window: 2002-11-13 to 2020-03-26 (^MOVE yfinance inception dictates start)
- Trainable window: 2002-11-13 to 2016-12-31 (~3,357 trading days, ~14 years)
- **Final holdout: 2017-01-01 to 2020-03-26 (~820 days) — accessed once in Phase F3 (`benchmark_only_audit` mode)**

### Validation
- Walk-forward, expanding window, monthly refit, ~3-month test folds, 10-trading-day embargo
- ~45 outer folds over the 14-year trainable period
- Hyperparameter tuning via inner CV (5 folds) inside training folds only
- Threshold tuning via inner CV with cost-aware objective (10 bps)

### Experimental Matrix
- 8 cells: (technical_v3 / technical_macro_regime_v3) × 3 models (LR, RF, LGB) + 2 nulls (persistence, turnover-matched random)
- Sentiment cells dropped (GDELT D9 gate rejected; 0% article coverage)
- `config/experiment_matrix.yaml` is auto-generated at E0; never manually edited

---

## 3. Execution Rules — Always Follow

- **Config over code:** every tunable choice lives in a YAML file under `config/`. No hardcoded values in `.py` files.
- **No hardcoded dates or market times.** Use `pandas_market_calendars` for all NYSE calendar operations; never hardcode "16:00 ET".
- **No `shift(-n)` anywhere except `src/spy_v2/targets.py`.** The leakage harness enforces this via grep on every commit.
- **`data/raw/` is immutable after write.** Downstream code reads snapshots via manifest; never edits or deletes raw files.
- **One task at a time.** Run `python scripts/verify_phase.py --task X<n>` after each task; do not advance to the next task until it passes. Do not advance to the next phase until `--phase X` exits 0 and the human has reviewed the gate report.
- **Never touch `load_final_holdout_panel()` before Phase F3.** The look-once decorator enforces this; `data/results/holdout_access_v3.log` must remain empty for `final_holdout_panel` through Phase E3.
- **Ask before assuming on any ambiguity.** If the phase spec is silent on a decision and the master decision log does not cover it, stop and ask the human before implementing.
- **No proposals for work outside the current phase.** If you find yourself about to "just sketch" a feature or model from a later phase, stop.
- **Feature determinism:** every feature function must be pure (no I/O, no global state); re-running with the same config must produce a bit-identical Parquet.
- **Leakage is a hard stop.** If `audit_future_invariance` or `audit_target_correlation` fails hard, fix the feature before proceeding — never silence the check, never weaken the threshold.

---

## 4. File Authority Hierarchy

When guidance conflicts, this is the resolution order (highest to lowest):

1. **`docs/master_decision_log_v3.md`** (V3-specific decisions, overrides V2 where noted) + **`docs/master_decision_log.md`** (V2 baseline decisions, inherited unless overridden) — both are authoritative
2. **`docs/phase_guidelines/phase_X_tasks.md`** — active phase spec; defines tasks, acceptance criteria, verification commands
3. **`docs/project_conventions.md`** — coding rules, naming conventions, file layout
4. **`PROJECT_GUIDE.md`** (this file) — session memory; summarizes the above for quick reference
5. Code and tests — must conform to all of the above

If this file contradicts `docs/master_decision_log.md`, the master decision log wins. Update this file to match.

---

## 5. Repository Structure

```
repo/
├── PROJECT_GUIDE.md                  # this file
├── pyproject.toml
├── Makefile
├── .env.example                      # committed; .env is gitignored
├── .pre-commit-config.yaml
├── config/                           # all choices in YAML
│   ├── data.yaml
│   ├── splits.yaml
│   ├── costs.yaml
│   ├── models.yaml
│   ├── strategy.yaml
│   ├── regimes.yaml                  # Phase C
│   ├── feature_overrides.yaml        # Phase C soft-warn overrides
│   ├── phase_d_scope.yaml            # Phase D
│   ├── experiment_matrix.yaml        # Phase E (auto-generated, never hand-edited)
│   ├── thresholds.yaml               # Phase E
│   ├── bootstrap.yaml                # Phase E
│   ├── validation.yaml               # Phase E
│   ├── interpretation.yaml           # Phase E (hash-locked through Phase F)
│   └── final_model_spec.yaml         # Phase E→F
├── src/spy_v2/
│   ├── config.py
│   ├── logging.py
│   ├── integrity.py                  # look-once, leakage harness, run hash
│   ├── splits.py
│   ├── ingest.py                     # ONLY file that may import yfinance/fredapi
│   ├── data.py
│   ├── features/
│   │   ├── __init__.py               # exports build_feature_panel()
│   │   ├── technical.py
│   │   ├── macro.py
│   │   ├── regimes.py
│   │   ├── interactions.py
│   │   ├── sentiment_contracts.py    # Phase C reservations
│   │   └── sentiment.py             # Phase D only
│   ├── targets.py                    # ONLY file where shift(-n) is permitted
│   ├── pipeline.py
│   ├── nulls.py
│   ├── bootstrap.py
│   ├── strategy.py
│   ├── evaluation.py
│   ├── reporting.py
│   ├── cv.py                         # Phase E
│   ├── preprocessing.py              # Phase E
│   ├── models.py
│   ├── thresholding.py               # Phase E
│   ├── experiments.py                # Phase E
│   ├── interpretation.py             # Phase E
│   └── final_holdout.py             # Phase F
├── tests/
├── scripts/
│   ├── verify_phase.py               # phase gate — must pass before advancing
│   └── ...
├── data/
│   ├── raw/           # gitignored, immutable after write
│   ├── clean/         # gitignored, regenerable
│   ├── features/      # gitignored, regenerable
│   ├── splits/        # gitignored, regenerable
│   └── results/       # GIT-TRACKED
│       └── holdout_access.log
├── state/             # gitignored (audit.jsonl, lock files)
├── docs/
│   ├── master_decision_log.md        # authority source
│   ├── project_conventions.md
│   ├── phase_guidelines/
│   └── leakage_harness.md           # Phase C
└── reports/           # gitignored content; .gitkeep tracked
```

---

## 6. Current Phase Status

| Phase | Status | Gate command |
|-------|--------|-------------|
| A3 — Foundation (V3 config, ingestion: QQQ, CL=F, ^MOVE via yfinance, cleaning) | **Complete** (signed off 2026-05-21) | `python scripts/verify_phase.py --phase A3` |
| B3 — Evaluation (strategy, metrics, nulls, bootstrap — inherited from V2) | **Complete** (signed off 2026-05-22) | `python scripts/verify_phase.py --phase B3` |
| C3 — Features (technical V3: +MA100 stack, crossover flags; macro: QQQ, WTI, MOVE; regimes) | **Complete** (signed off 2026-05-22) | `python scripts/verify_phase.py --phase C3` |
| D3 — Sentiment: DROPPED (inherited V2 D9 rejection — 0% GDELT coverage) | **Complete** (signed off 2026-05-22) | `python scripts/verify_phase.py --phase D3` |
| E3 — Modeling (45 walk-forward folds, 6 cells: all negative ΔSharpe, `no_ml_deployment`) | **Complete** (signed off 2026-05-22) | `python scripts/verify_phase.py --phase E3` |
| F3 — Final holdout: `benchmark_only_audit` — vol-BH Sharpe 0.68, persistence 1.16, no ML deployment | **Complete** (signed off 2026-05-23) | `python scripts/verify_phase.py --phase F3` |

Update this table as phases complete. A phase is complete only after `--phase X` exits 0 **and** the human has reviewed the gate report (`reports/phase_X_report.md`) and signed off in writing.

---

## 7. All Locked Decisions (from Master Decision Log + Phase Specs)

### Data and ingestion
- **D1 (MOVE data source, V3):** ^MOVE allowed via yfinance (`allow_yfinance_move: true` in `config/v3/data.yaml`). Phase A3 quality gate checks gap count and spot-verifies values; fallback to TLT realized-vol if gate fails. V2's three-tier waterfall and ^MOVE prohibition do **not** apply to V3 (overridden by V3-D1 in `docs/master_decision_log_v3.md`).
- **D2 (yfinance reproducibility):** Snapshot-once. `data/raw/yfinance/<symbol>/<fetch_iso_date>.parquet` + manifest with sha256. Downstream reads snapshots only via manifest. `--refresh` re-fetches and logs `yfinance_retroactive_change` audit event when historical values differ.
- **D3 (SPY return basis):** Total return via `auto_adjust=True`. Same series used for strategy underlying, returns, and both BH benchmarks.
- **D4 (look-once mechanism):** Git-tracked `data/results/holdout_access.log` (JSONL, append-only). Second access raises `HoldoutAlreadyTouchedError` unless `SPY_V2_OVERRIDE_HOLDOUT_LOCK=1` env var is set. Override writes a second log record.
- **D5 (config hash inputs):** `sha256(canonical_yaml_bytes ‖ module_git_sha)`. No Python/library versions. Dirty modules emit a verifier warning.
- **N1 (FRED):** DGS10 sentinel only in Phase A; full series list decided in Phase C.
- **N3 (TLT):** Ingested unconditionally in Phase A. Substitution decision for MOVE is Phase C.

### Strategy and returns
- **B-D1 (signal interface):** Models emit `p(up) ∈ [0, 1]` daily. Threshold converts to `{0, 1}`. Vol targeting scales to `w ∈ [0, max_leverage]`.
- **B-D2 (return convention):** Open-to-open. Signal at close of t → position at open of t+1 → return from open of t+1 to open of t+2.
- **B-D3 (risk-free rate):** Zero. Headline claim is Sharpe difference between two vol-targeted strategies; Rf cancels.
- **B-D4 (cost model):** `cost_t = |Δw_t| × (roundtrip_bps / 2) / 10000`. Linear in bps.
- **B-D5 (vol estimation):** 20-day EWMA std of open-to-open returns, annualized by √252. **No `.shift()` applied.** The open-to-open convention already provides the lag. Adding `.shift(1)` would discard legitimately available data.
- **B-D6 (leverage clamp):** `w_t = signal_t × min(vol_target / realized_vol_t, max_leverage)`. Cold-start (first 20 days): w = 0.
- **B-D7 (annualization):** 252 trading days/year. √252 for vol. ×252 for return.
- **B-D8 (bootstrap):** Stationary block bootstrap (Politis-Romano). Expected block length 10 days. 10,000 resamples. Seed: 2026. 95% percentile CI.
- **B-D9 (hit rate):** Per-day fraction of days with strategy daily return > 0.

### Features and targets
- **C-D1 (feature set strategy):** Hybrid — pre-register full V1 feature universe plus additions; let elastic-net regularization decide which survive. Phase C builds all; Phase E reports retention.
- **C-D2 (leakage enforcement):** Three-layer: (1) compute-time per-feature lag contracts (active for `min_lag >= 1` only), (2) audit-time future-invariance (canonical for `min_lag = 0`), (3) audit-time target-correlation.
- **C-D2a (target-correlation thresholds):** `|Pearson| > 0.7` = hard fail. `0.4 < |Pearson| ≤ 0.7` = soft warn requiring written override in `config/feature_overrides.yaml`. `|Pearson| ≤ 0.4` passes. Spearman reported but does not gate.
- **C-D3 (target convention):** `target[t] = 1 if (spy_open[t+2] / spy_open[t+1] - 1) > 0 else 0`. Open-to-open, 1-day forward, binary. Strict inequality; zero-return days labeled SELL (0).
- **C-D4 (target class structure):** Binary BUY (1) / SELL (0). No HOLD class.
- **C-D5 (sentiment reservation):** Phase C reserves 17 lag contracts for Phase D sentiment features; all have `min_lag=1`, `source_timestamp_rule="news_published_at < market_close_t"`.
- **C-D6 (crisis regime algorithm):** Data-driven, live-mode-only peak-to-trough-to-recovery on SPY adjusted close. Crisis flag = 1 iff drawdown from expanding-window peak ≥ 20% AND price has not recovered to that peak. Pre-window peak seeded from `config/v3/regimes.yaml` (value: 96.72 SPY adj. close, date: 2000-03-24) to detect the dot-com-era crash at window start (V3 window begins 2002-11-13, already deep in the post-crash bear market).
- **C-D10 (function purity):** Every feature function is pure — no I/O, no global state. Input → output, deterministic.
- **C-D11 (negative-shift prohibition):** Pre-commit hook greps entire `src/spy_v2/features/` for `shift(-` patterns. Any match outside `targets.py` fails the build.
- **C-D12 (quantile-based regimes use expanding window):** Thresholds at date t computed from `[window_start, t]`. Full-sample quantiles are forbidden.
- **C-D13 (override workflow):** `config/feature_overrides.yaml` requires `correlation_observed`, `justification`, `approved_by`, `approved_on` per soft-warn feature. Hard-fail features cannot be overridden.

### Sentiment
- **Reddit:** Appendix-only. Never used in headline cells, winner selection, or deployment claims.
- **FinBERT:** `ProsusAI/finbert`, pinned to full 40-character model commit SHA. Model loading fails if SHA does not match.
- **Loughran-McDonald:** 2020 lexicon, `negation_mode: flip`, `negation_window_tokens: 3`.
- **Lag convention:** All sentiment features are lag-1 with close-cutoff via `pandas_market_calendars`. "news_published_at < market_close_t" for date t eligibility.
- **Sentiment enters Phase E only if D9 mechanically approves it** (GDELT coverage ≥ 80% months, trading-day coverage ≥ 70%, FinBERT completion ≥ 98%, leakage checks all pass, no hard Pearson fail, join loss ≤ 2%).

### Modeling and validation
- **Threshold grid:** `[0.50, 0.525, 0.55, 0.575, 0.60]` (locked at E0).
- **Tuning cost:** 10 bps inside inner CV (cost-aware objective).
- **Epsilon tie band:** 0.02 Sharpe for tie-breaking.
- **Tie-breakers (in order):** lower max drawdown → lower turnover → lower hyperparameter_complexity_score → alphabetical model_id.
- **Complexity scores:** LR = number of non-zero coefficients; RF = n_estimators × max_depth_effective (None → 30); LightGBM = num_leaves × n_estimators.
- **Reproducibility:** if walk-forward predictions are not bit-identical across runs, rerun with `n_jobs=1`; final artifacts must come from `n_jobs=1`.
- **Turnover-matched random:** 5,000 paths, seed from `config/bootstrap.yaml`. Tolerance = `max(0.02 absolute, 10% relative)`. Headline metric is ML model's Sharpe **percentile** within the random-path distribution.
- **Calibration:** cross-fitted isotonic recalibration using PAV (`sklearn.isotonic.IsotonicRegression`, `out_of_bounds='clip'`, `y_min=0.0`, `y_max=1.0`). No calibrator sees outer-test labels.

### Final holdout
- **Touched exactly once, in Phase F3 (task F3-2), in `benchmark_only_audit` mode — no ML model evaluated.**
- **`@look_once("final_holdout_v3")`** wraps `load_final_holdout_panel()`. Second call raises `HoldoutAlreadyTouchedError`.
- `state/holdout_access_v3.lock` is written at F3-2; script refuses to run without Phase E3 freeze and refuses to run a second time.
- **No holdout EDA of any kind before F2:** no feature summary stats, no missingness stats, no target distribution, no feature-target correlations on holdout rows.
- **Winner selected before holdout** — this is a non-negotiable acceptance criterion for E10.

### Serialization
- `BacktestResult` round-trips via `.parquet` + sidecar `.meta.json`.
- `StrategyComparison` round-trips via single pretty-printed JSON.
- Artifact directories include `manifest.json` listing every file with sha256; verifier confirms set-equality with files on disk.
- `pickle` is never used for artifacts.

---

## 8. Common Commands

```bash
# Install
make install          # installs core deps; use [modeling] extras from Phase B3 onward

# Lint and test
make lint             # ruff check + format
make test             # pytest
pytest tests/test_X.py -v   # single test file

# Phase verification
python scripts/verify_phase.py --task A3-1    # single task
python scripts/verify_phase.py --phase A3     # full phase gate

# V3 data pipeline (run in order)
python scripts/ingest_raw.py --config v3               # fetch and snapshot V3 raw data
python scripts/build_clean.py --config v3              # produce V3 clean panel
python scripts/build_splits.py --config v3             # generate V3 walk-forward folds
python scripts/build_features.py --config v3           # Phase C3 feature panel
python scripts/run_null_benchmarks.py --config v3      # Phase B3 end-to-end

# V3 modeling and final holdout
python scripts/run_walk_forward_predictions.py --config v3
python scripts/run_phase_e_backtests.py --config v3
python scripts/run_winner_selection.py --config v3
python scripts/run_phase_f3_freeze.py
python scripts/run_final_holdout_v3.py        # LOOK-ONCE: cannot re-run

# One-time scripts (idempotent)
python scripts/lookup_pre_window_peak_v3.py   # populate config/v3/regimes.yaml pre-window peak
python scripts/_generate_test_fixture.py      # write tests/fixtures/real_panel_slice.parquet
```

---

## 9. Key Design Invariants

- `src/spy_v2/ingest.py` is the **only** file that may import `yfinance` or `fredapi`. Enforced by verifier static check.
- `src/spy_v2/targets.py` is the **only** file where `shift(-n)` is permitted. Enforced by pre-commit hook and `audit_negative_shifts()`.
- `data/results/` is **git-tracked**. All other `data/` subdirectories are gitignored.
- `config/experiment_matrix.yaml` is **auto-generated** at E0; never manually edited.
- `config/v3/interpretation.yaml` is **hash-locked** from E0 through Phase F3; changing it after E0 is a methodology violation.
- The Phase B3 `_placeholder_regimes()` function is **deleted** at end of Phase C3.
- Every phase's modules that belong to a later phase raise `NotImplementedError("Module <name> is implemented in Phase <X>")` until that phase implements them.
