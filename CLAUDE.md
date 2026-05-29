# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

---

## 1. Project Identity

This is **DAMO-699 Capstone — SPY Trading Decision System V2**, a graduate-level analytics capstone building on the DAMO-630 V1 baseline. The project implements a fully reproducible, walk-forward-validated, multi-source ML trading decision system for SPY using strictly free data sources. Implementation is done by Claude Code phase-by-phase, with each phase gated by `scripts/verify_phase.py` and reviewed by the human before proceeding. The project is academic in nature and must meet publication-quality standards of methodological rigor, reproducibility, and interpretability.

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
- Sources: yfinance (SPY, VIX, USO, TLT, MOVE), FRED API, GDELT, Reddit (appendix-only)
- Storage: local Parquet only; `data/raw/` is immutable after write
- **Forbidden:** Spark, Databricks, any database, paid data sources, alternative data beyond GDELT/Reddit, LLM-based sentiment scoring

### Window
- Full window: 2020-03-27 to 2026-03-31
- Trainable window: 2020-03-27 to 2025-09-30
- **Final holdout: 2025-10-01 onward — NEVER touched before Phase F**

### Validation
- Walk-forward, expanding window, monthly refit, ~3-month test folds, 10-trading-day embargo
- Expected ~12–18 outer folds over the trainable period
- Hyperparameter tuning via inner CV (5 folds) inside training folds only
- Threshold tuning via inner CV with cost-aware objective (10 bps)

### Experimental Matrix
- 11 headline cells: (technical / technical+macro+regime / +GDELT-FinBERT) × 3 models + 2 nulls
- 4 ablations: FinBERT vs LM, COVID-include vs COVID-exclude, fixed-0.5 vs cost-aware threshold, raw vs isotonic-recalibrated
- 15 total cells; `config/experiment_matrix.yaml` is generated automatically at E0 and never manually edited

---

## 3. Execution Rules — Always Follow

- **Config over code:** every tunable choice lives in a YAML file under `config/`. No hardcoded values in `.py` files.
- **No hardcoded dates or market times.** Use `pandas_market_calendars` for all NYSE calendar operations; never hardcode "16:00 ET".
- **No `shift(-n)` anywhere except `src/spy_v2/targets.py`.** The leakage harness enforces this via grep on every commit.
- **`data/raw/` is immutable after write.** Downstream code reads snapshots via manifest; never edits or deletes raw files.
- **One task at a time.** Run `python scripts/verify_phase.py --task X<n>` after each task; do not advance to the next task until it passes. Do not advance to the next phase until `--phase X` exits 0 and the human has reviewed the gate report.
- **Never touch `load_final_holdout_panel()` before Phase F.** The look-once decorator enforces this; `data/results/holdout_access.log` must remain empty for `final_holdout_panel` through Phase E.
- **Ask before assuming on any ambiguity.** If the phase spec is silent on a decision and the master decision log does not cover it, stop and ask the human before implementing.
- **No proposals for work outside the current phase.** If you find yourself about to "just sketch" a feature or model from a later phase, stop.
- **Feature determinism:** every feature function must be pure (no I/O, no global state); re-running with the same config must produce a bit-identical Parquet.
- **Leakage is a hard stop.** If `audit_future_invariance` or `audit_target_correlation` fails hard, fix the feature before proceeding — never silence the check, never weaken the threshold.

---

## 4. File Authority Hierarchy

When guidance conflicts, this is the resolution order (highest to lowest):

1. **`docs/master_decision_log.md`** — locked architectural and methodological decisions; cannot be overridden by any other file
2. **`docs/phase_guidelines/phase_X_tasks.md`** — active phase spec; defines tasks, acceptance criteria, verification commands
3. **`docs/project_conventions.md`** — coding rules, naming conventions, file layout
4. **`CLAUDE.md`** (this file) — session memory; summarizes the above for quick reference
5. Code and tests — must conform to all of the above

If this file contradicts `docs/master_decision_log.md`, the master decision log wins. Update this file to match.

---

## 5. Repository Structure

```
repo/
├── CLAUDE.md                         # this file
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
| A — Foundation (scaffold, config, logging, integrity, splits, ingestion, cleaning) | **Complete** (signed off 2026-05-19) | `python scripts/verify_phase.py --phase A` |
| B — Evaluation infrastructure (strategy, metrics, nulls, bootstrap, reporting) | **Complete** (signed off 2026-05-19) | `python scripts/verify_phase.py --phase B` |
| C — Features (leakage harness, technical, macro, regimes, interactions, sentiment contracts) | **Complete** (signed off 2026-05-19) | `python scripts/verify_phase.py --phase C` |
| D — Sentiment (GDELT, FinBERT, LM, aggregation, approval gate) | **Complete** (signed off 2026-05-19/20) — Sentiment REJECTED (0 GDELT articles; see decision log) | `python scripts/verify_phase.py --phase D` |
| E — Modeling (walk-forward, tuning, experiment matrix, calibration, winner selection) | **Complete** (gate: 74 pass, 7 warn; signed off 2026-05-20) — 8-cell reduced matrix (sentiment rejected); `deployment_status=no_ml_deployment` pending pipeline run | `python scripts/verify_phase.py --phase E` |
| F — Final holdout, report, poster, defense package | **Complete** (gate: 76 pass, 2 warn; signed off 2026-05-20) — null result: ΔSharpe=+1.02, CI(−4.02,+7.27), no ML deployment | `python scripts/verify_phase.py --phase F` |

Update this table as phases complete. A phase is complete only after `--phase X` exits 0 **and** the human has reviewed the gate report (`reports/phase_X_report.md`) and signed off in writing.

---

## 7. All Locked Decisions (from Master Decision Log + Phase Specs)

### Data and ingestion
- **D1 (MOVE data source):** Three-tier waterfall. Tier 1: V1 CSV → `data/raw/manual/move_index.parquet`. Tier 2: manual CBOE/ICE bulk download. Tier 3: TLT realized-vol substitute (Phase C decision). `^MOVE` yfinance ticker is **forbidden** — enforced by static check.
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
- **C-D6 (crisis regime algorithm):** Data-driven, live-mode-only peak-to-trough-to-recovery on SPY adjusted close. Crisis flag = 1 iff drawdown from expanding-window peak ≥ 20% AND price has not recovered to that peak. Pre-window peak seeded from `config/regimes.yaml` (value: 339.08, date: 2020-02-19) to detect the COVID episode at window start.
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
- **Touched exactly once, in Phase F (task F2).**
- **`@look_once("final_holdout")`** wraps `load_final_holdout_panel()`. Second call raises `HoldoutAlreadyTouchedError`.
- `state/holdout_access.lock` is written at F2; script refuses to run without Phase E freeze and refuses to run a second time.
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
make install          # installs core deps; use [modeling] extras from Phase B onward

# Lint and test
make lint             # ruff check + format
make test             # pytest
pytest tests/test_X.py -v   # single test file

# Phase verification
python scripts/verify_phase.py --task A1    # single task
python scripts/verify_phase.py --phase A    # full phase gate

# Data pipeline (run in order after Phase A)
python scripts/ingest_raw.py                # fetch and snapshot raw data
python scripts/build_clean.py              # produce clean panel
python scripts/build_splits.py             # generate walk-forward folds
python scripts/build_features.py           # Phase C feature panel
python scripts/build_features.py --include-sentiment finbert   # Phase D
python scripts/run_null_benchmarks.py      # Phase B end-to-end

# One-time scripts (idempotent)
python scripts/_migrate_move_from_v1.py    # migrate MOVE from V1 CSV
python scripts/lookup_pre_window_peak.py   # populate config/regimes.yaml pre-window peak
python scripts/_generate_test_fixture.py   # write tests/fixtures/real_panel_slice.parquet
```

---

## 9. Key Design Invariants

- `src/spy_v2/ingest.py` is the **only** file that may import `yfinance` or `fredapi`. Enforced by verifier static check.
- `src/spy_v2/targets.py` is the **only** file where `shift(-n)` is permitted. Enforced by pre-commit hook and `audit_negative_shifts()`.
- `data/results/` is **git-tracked**. All other `data/` subdirectories are gitignored.
- `config/experiment_matrix.yaml` is **auto-generated** at E0; never manually edited.
- `config/interpretation.yaml` is **hash-locked** from E0 through Phase F; changing it after E0 is a methodology violation.
- The Phase B `_placeholder_regimes()` function is **deleted** at end of Phase C.
- Every phase's modules that belong to a later phase raise `NotImplementedError("Module <name> is implemented in Phase <X>")` until that phase implements them.
