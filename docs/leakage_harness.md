# Leakage Harness — DAMO-699 Capstone

## Overview

Feature leakage is any case where information available only at time t+k (k > 0) influences a feature computed at time t. In a live trading system, this produces features that cannot be replicated out-of-sample, inflating backtest performance. This document describes the three-layer leakage harness that enforces correctness.

---

## Layer 1: Compute-time lag enforcement (active for `min_lag >= 1`)

**What it does.** When a feature has `min_lag >= 1` in its `LagContract`, `validate_compute_time` verifies at build time that the feature value does not change when future rows are perturbed. This is the strongest guarantee: the feature literally cannot see future data.

**When it runs.** During `build_feature_panel` for any feature with `min_lag >= 1`. Features with `min_lag = 0` (most technical and macro features) are governed by Layer 2 instead.

**How it works.** Given a build function `build_fn` and the panel, `validate_compute_time`:
1. Computes the feature on the full panel.
2. Sets all rows after index `t` to NaN.
3. Re-computes on the truncated panel.
4. Asserts that values at `[0:t+1]` match.

**What fails.** Any feature that peeks at row t+1 or beyond when computing row t will differ between the two runs, triggering `LeakageError`.

**Sentiment features.** All 17 Phase D sentiment contracts have `min_lag=1` and `source_timestamp_rule="news_published_at < market_close_t"`, encoding the close-cutoff convention: only articles published before market close on day t are eligible for features at t.

---

## Layer 2: Audit-time future-invariance (`min_lag = 0` features)

**What it does.** For features that use only same-day closes (technical, macro, regimes, interactions), a perturbation test runs after the feature panel is built. This audits the features against a different set of test dates to confirm no future dependence.

**When it runs.** At the end of `build_feature_panel`, after all features are computed.

**How it works.** `audit_future_invariance(feature_panel, panel, build_fn, n_test_dates=5)`:
1. Selects 5 random interior dates.
2. For each date t, sets all panel rows after t to NaN.
3. Re-runs `build_fn` on the truncated panel.
4. Checks that feature values at `[0:t+1]` are bit-identical.

**What fails.** Any feature that computes a rolling statistic using future rows — e.g., full-sample quantiles instead of expanding-window quantiles — will fail.

**Key implementation pattern.** Regime features that use quantile thresholds (e.g., `vix_tercile`) must use `expanding(min_periods=N)` rather than `quantile()` on the full series. The expanding window ensures that at time t, only observations `[0:t]` influence the threshold.

---

## Layer 3: Audit-time target-correlation

**What it does.** Checks each feature's Pearson correlation with the forward target. High correlation is a strong signal of leakage (since the target contains future price information by definition).

**When it runs.** At the end of `build_feature_panel`.

**How it works.** `audit_target_correlation(feature_panel, target, overrides_path)`:
- **Hard fail:** `|Pearson| > 0.7` → raises `LeakageError`. Cannot be overridden.
- **Soft warn:** `0.4 < |Pearson| <= 0.7` → logs warning and checks `config/feature_overrides.yaml` for a matching entry. Raises `LeakageError` if no override found.
- **Pass:** `|Pearson| <= 0.4` → no action.

**Override workflow.** If a feature legitimately falls in the soft-warn band (e.g., a momentum feature during a trending period), add an entry to `config/feature_overrides.yaml`:

```yaml
return_1d:
  correlation_observed: 0.52
  correlation_threshold: 0.4
  justification: >
    1-day return is a momentum signal, not a leaky look-ahead. The correlation
    with the next-day binary target reflects genuine momentum persistence,
    not data leakage. Confirmed by passing Layer 2 future-invariance check.
  approved_by: Luis Negrete
  approved_on: "2026-05-19"
```

The `approved_by` and `approved_on` fields create an audit trail. The harness reads this file and matches by feature name; a matching entry with all required fields passes the soft-warn gate.

**Pre-registered soft-warn features.** The following features are expected to appear in the soft-warn band based on V1 findings and are pre-registered in `config/feature_overrides.yaml`:
- `return_1d` — 1-day momentum
- `return_5d` — 5-day momentum
- `ema9_above_ma20` — MA crossover binary
- `bullish_ma_stack` — MA stack binary

Interaction features may also appear; add overrides as needed after the first audit run.

---

## Negative-shift grep (static analysis)

**What it does.** Ensures no feature function calls `.shift(-n)` (negative shift = look-ahead). Negative shifts advance the time series forward, introducing future values into present-day features.

**Where negative shifts are permitted.** Only in `src/spy_v2/targets.py`. The target `y[t] = 1 if (spy_open[t+2] / spy_open[t+1] - 1) > 0 else 0` legitimately requires `shift(-2)` and `shift(-1)`.

**CLI tool.** `python scripts/check_negative_shifts.py` exits 0 if clean, exits 1 with file path and line number on any violation.

**Pre-commit hook.** `.pre-commit-config.yaml` contains a `no-negative-shifts-in-features` hook that runs `check_negative_shifts.py` on every commit touching files under `src/spy_v2/features/`. This prevents accidental commits of leaky code.

**Audit function.** `integrity.audit_negative_shifts(features_module_path)` returns a list of `(filename, lineno, line_content)` tuples. Used by both the CLI and `build_feature_panel`.

---

## Troubleshooting

### `LeakageError: future invariance failed for feature X`
The feature at row t depends on rows after t. Common causes:
- Used `.rolling(N)` with a full-window rolling quantile instead of `.expanding()`.
- Used `.fillna(method='bfill')` or similar backward fill.
- Called `.shift(-N)` (which the negative-shift grep should have caught earlier).

**Fix:** Use `expanding(min_periods=N)` for quantile-based thresholds. Use `rolling(N, min_periods=N)` for rolling statistics. Verify no backward fills.

### `LeakageError: hard Pearson threshold exceeded for feature X (r=0.82)`
The feature has `|Pearson| > 0.7` with the forward target. This is a hard fail — no override is permitted. The feature contains future price information.

**Fix:** Investigate the feature definition. A likely cause is that the feature was computed without a lag when one is required, or that the feature directly encodes the target (e.g., using `spy_open[t+1]` instead of `spy_open[t]`).

### `LeakageError: soft-warn threshold exceeded for feature X (r=0.55), no override found`
The feature has `0.4 < |Pearson| <= 0.7` and no matching entry in `config/feature_overrides.yaml`.

**Fix:** If the correlation is genuinely spurious (not leakage), add an override entry following the template above. If you cannot justify why the correlation does not represent leakage, the feature should be removed.

### `[check_negative_shifts] FAIL — N violation(s) found`
One or more feature files contain `.shift(-N)`.

**Fix:** Replace `series.shift(-N)` with `series.shift(N)` and adjust the logic. If the shift is genuinely needed for a target-like computation, move it to `targets.py`. If there is no valid justification, remove the feature.

### Pre-commit hook fires on clean files
The hook runs when any file matching `^src/spy_v2/features/.*\.py$` is staged. If you're committing unrelated changes and the hook fires, it means a feature file was inadvertently staged. Unstage the unrelated feature files or run `git add -p` to stage only the intended hunks.

---

## Design rationale

The three-layer approach is deliberate:

- **Layer 1 (compute-time)** catches the most dangerous case — a sentiment or macro feature that reads a future file or API response — before the feature panel is built.
- **Layer 2 (audit-time future-invariance)** catches rolling-window bugs that produce identical outputs by coincidence on some dates but leak on others.
- **Layer 3 (target-correlation)** is a canary. A high correlation with the next-day target is almost always a sign of leakage. The soft-warn band forces deliberate review; the hard-fail band is unconditional.

The negative-shift grep (Layer 3 static analysis) is the fastest check: it runs in milliseconds at commit time and catches the most obvious class of bug before any tests run.
