# Phase C — AI-Assisted Task Instructions (v1.1, Consolidated)

**Project:** DAMO-699 Capstone — SPY Trading Decision System V2
**Phase:** C (Features, Targets, Leakage Harness) — Weeks 5–6 (slip to week 7 acceptable; leakage takes precedence over schedule)
**Scope:** Targets module, leakage harness (compute-time + audit-time + target-correlation), regime features (with data-driven crisis algorithm seeded by pre-window peak), all non-sentiment feature families, sentiment lag-contract reservations, feature panel build pipeline
**Exit gate:** `python scripts/verify_phase.py --phase C` returns 0 and produces `reports/phase_c_report.md`
**Depends on:** Phases A and B complete and verified.

**Changes from v1:** Crisis-regime pre-window peak handled via documented config scalar rather than Phase A backport; `validate_compute_time` correctly scoped to `min_lag >= 1` features; expected soft-warn features pre-registered with override templates; real-data fixtures added to C3–C6 acceptance; C1 convention test rewritten as clean worked example; C4 lag resolution cleaned up; C8 pre-commit hook YAML specified; Phase E permutation-importance threshold deferred to Phase E task doc.

---

## How to use this document

This is the canonical Phase C spec. Work tasks in order C1 → C10. Do not skip ahead. Do not implement sentiment in Phase C (Phase D). Do not implement models in Phase C (Phase E).

Each task has Goal, Outputs, Implementation notes, Acceptance criteria, Verification. Run `python scripts/verify_phase.py --task C<n>` after each task; do not advance on failures.

**Critical mindset for Phase C.** This is the highest-stakes phase methodologically. Every leakage risk in the project lives here. If the verifier flags a leakage issue, fix it before proceeding — do not silence the check, do not weaken the threshold, do not add an override unless the justification is genuinely defensible to a thesis committee.

---

## 0. Pre-flight decisions (locked, with rationale)

| ID | Decision | Resolution | Rationale |
|---|---|---|---|
| C-D1 | Feature set strategy | Hybrid: pre-register full V1 feature universe plus additions; let elastic-net regularization (in Phase E) determine which features survive. Phase C builds all features; Phase E reports retention per model class. | Pre-committing to feature count before seeing regularization output is theatre. V1's macro+interaction findings are the strongest empirical signal to preserve. |
| C-D2 | Leakage enforcement | Three-layered. (1) Compute-time per-feature lag contract validation via `LagContract` registry (active for `min_lag >= 1` features only; no-op for `min_lag = 0`). (2) Audit-time future-invariance test on the full feature panel (canonical for `min_lag = 0`). (3) Audit-time target-correlation check (Pearson primary, Spearman secondary). | Defense in depth. Each layer catches a different failure mode. Compute-time and future-invariance partition the work cleanly. |
| C-D2a | Target-correlation thresholds | Per-feature, on the full trainable period (window_start to holdout_start − 1): `|Pearson corr(feature, target)| > 0.7` is hard fail. `0.4 < |corr| <= 0.7` is soft warn requiring written override in `config/feature_overrides.yaml`. `|corr| <= 0.4` passes. Spearman corr computed and reported but does not gate. | Catches catastrophic leakage (target accidentally in feature matrix) and forces deliberate review of borderline cases. |
| C-D3 | Target convention | Open-to-open, 1-day forward, binary. `target[t] = 1 if (spy_open[t+2] / spy_open[t+1] - 1) > 0 else 0`. Strict inequality; zero-return days labeled SELL (0). | Target horizon matches strategy rebalancing cadence and Phase B's return convention. Avoids the apples-to-oranges leakage path of evaluating a multi-day target with a daily strategy. |
| C-D4 | Target class structure | Binary BUY (1) / SELL (0). No HOLD class. The strategy's signal_threshold mechanism in Phase B reproduces a no-trade zone via threshold = 0.5 → predictions in [0.5 − band, 0.5 + band] effectively map to weight = 0 after binarization. | V1's three-class attempt produced an unseparable HOLD class. Phase B's strategy interface is `p(up) ∈ [0, 1]`; three-class output requires interface redesign or lossy mapping. |
| C-D5 | Sentiment reservation | Phase C reserves column names and full lag contracts for Phase D sentiment features. No code, no stubs. Contracts registered in `LagContract` registry with `source_timestamp_rule="news_published_at < market_close_t"` for lag-1 features. | Phase D implements without renegotiating architectural choices. Leakage harness audits sentiment features the moment they arrive. |
| C-D6 | Crisis regime algorithm | Data-driven, live-mode-only peak-to-trough-to-recovery detection on SPY adjusted close. Crisis flag at t = 1 iff drawdown from expanding-window peak (seeded with documented pre-window scalar from `config/regimes.yaml`) >= 20% AND price has not yet returned to that peak. Validation: for the 2020-03-27 onward window, expects exactly one episode starting at t=0 (window starts mid-crisis), recovery near 2020-08-18. | Avoids hand-picked dates. Live-mode-only is leak-safe by construction. Single config scalar is the minimum information needed for window-start crisis detection; avoids cross-phase pipeline contamination. |
| C-D7 | Feature panel shape | Wide. One row per date (NYSE trading day), one column per feature, plus target column. | Phase B's `metrics_by_regime` expects wide; Phase E models expect wide. |
| C-D8 | Feature panel storage | Single parquet `data/features/features_<config_hash>.parquet` + sidecar `features_<config_hash>.meta.json`. Config hash uses Phase A's convention: `sha256(canonical_yaml_bytes ‖ module_git_sha)`. | Inherits Phase A/B hashing convention. Single panel makes the audit trivial. |
| C-D9 | Determinism testing | Every feature function tested on 5+ random panel fixtures generated via `np.random.default_rng(seed)` with seeds 0–4, panel shape (250 days, all symbols), realistic value ranges. Plus a real-data fixture (`tests/fixtures/real_panel_slice.parquet`, 2020-03-15 to 2020-04-15). Assert `f(panel_k) == f(panel_k)` across two calls. | Single-fixture determinism tests can pass on fixtures that dodge non-determinism sources. Real-data slice exposes failure modes around regime transitions that pure random data hides. |
| C-D10 | Function purity | Every feature function is pure: no I/O, no global state, no random sampling without explicit seed argument. Input → output, deterministic. | Enables compute-time leakage check and determinism testing. |
| C-D11 | Negative-shift prohibition | The leakage harness greps the entire `src/spy_v2/features/` directory for `shift(-`, `shift(neg`, and `shift(-1` patterns. Any match outside `src/spy_v2/targets.py` fails the audit. | Negative shifts are the canonical leakage signature. Crude grep is effective self-defense. |
| C-D12 | Quantile-based regime features use expanding window | Per Phase B B-D10a: thresholds at date t computed from data in [window_start, t]. Full-sample quantiles forbidden. Future-invariance test applied to every regime function. | Locked from Phase B. |
| C-D13 | Override workflow | `config/feature_overrides.yaml` schema: per-feature `correlation_observed`, `correlation_threshold`, `justification`, `approved_by`, `approved_on`. Audit-time harness reads file; soft-warn requires matching entry; hard-fail rejects all entries. Expected soft-warn features (return_1d, return_5d, ema9_above_ma20, bullish_ma_stack, possibly some interactions) pre-registered with substantive justifications before audit runs. | Forces deliberate review of borderline-leaky features without enabling silent passage. Pre-registration prevents post-hoc justification of unexpected correlations. |

---

## 1. Module map

```
src/spy_v2/
├── targets.py                  <- C1: open-to-open 1-day forward target
├── features/                   <- C2-C8: feature engineering package
│   ├── __init__.py             <- exports build_feature_panel()
│   ├── technical.py            <- C3: price-vs-MA, MA gaps, MA crosses, momentum, volume, volatility
│   ├── macro.py                <- C4: VIX/USO/MOVE/TLT returns, z-scores, distances
│   ├── regimes.py              <- C5: data-driven crisis, high-VIX, oil-spike, MOVE-stress, risk-off
│   ├── interactions.py         <- C6: technical x macro interaction features
│   └── sentiment_contracts.py  <- C7: LagContract reservations for Phase D (no code)
├── integrity.py                <- C8: leakage harness body (skeleton from Phase A)
└── pipeline.py                 <- C9: build_feature_panel orchestrator (NEW module)
```

`models.py`, `evaluation.py`, `strategy.py` are not modified in Phase C. `evaluation._placeholder_regimes` is deprecated by C5 (deleted at end of Phase C per Phase B cross-phase note).

---

## Task C1: Targets module

**Goal.** Pure function producing the binary forward-return target series aligned to the strategy's open-to-open convention.

**Outputs.**
- `src/spy_v2/targets.py`:
  - `def compute_target(panel: pd.DataFrame) -> pd.Series` — returns a binary `pd.Series` indexed identically to `panel`, dtype `Int8` (nullable), with values in `{0, 1}` and NaN for the last two rows.
  - Module-level docstring containing the literal text below.
- `tests/test_targets.py`.

**Module docstring (literal text required):**

```
Target convention (locked per C-D3):

target[t] = 1 if (spy_open[t+2] / spy_open[t+1] - 1) > 0 else 0

Timing interpretation:
- target[t] is the label associated with the signal generated at close of day t.
- The strategy uses signal[t] to take a position at open of day t+1.
- The position earns the return from open of t+1 to open of t+2.
- That return's sign IS the target at row t.

Why open-to-open: the strategy in Phase B uses open-to-open returns for
backtesting. Predicting a different return convention (close-to-close, multi-day)
would create a target-strategy mismatch — the model could be right about the
predicted quantity while the strategy loses money on the actual quantity.

Strict inequality: zero-return days are labeled SELL (0). The probability of an
exact zero is negligible on adjusted prices but the convention is locked.

Last two rows: target[T-1] and target[T] are NaN because they would require
open[T+1] and open[T+2] which do not exist. These rows are dropped before
joining with features.
```

**Implementation notes.**
- Pure function. Single line of computation plus the NaN handling:
  ```python
  forward_return = panel["spy_open"].shift(-2) / panel["spy_open"].shift(-1) - 1
  target = (forward_return > 0).astype("Int8")
  target[forward_return.isna()] = pd.NA
  ```
- **This is the ONLY place in `src/spy_v2/` where `shift(-` is permitted.** The leakage harness whitelists `targets.py`.

**Acceptance criteria.**
- [ ] `compute_target` returns a Series indexed identically to `panel`.
- [ ] Output dtype is `Int8` (nullable) allowing NaN encoding.
- [ ] Last two rows are NaN.
- [ ] All non-NaN values are in `{0, 1}`.
- [ ] **Convention test:** synthetic panel with `spy_open = [100, 101, 103, 102, 104]` produces target `[1, 0, 1, NaN, NaN]`. Worked: `target[0] = 1` because `open[2]/open[1] - 1 = 103/101 - 1 > 0`. `target[1] = 0` because `open[3]/open[2] - 1 = 102/103 - 1 < 0`. `target[2] = 1` because `open[4]/open[3] - 1 = 104/102 - 1 > 0`. `target[3]` and `target[4]` are NaN (insufficient forward data).
- [ ] **Strict-inequality test:** synthetic panel with `spy_open = [100, 100, 100]` produces `target[0] = 0` (zero return labeled SELL).
- [ ] **Purity:** two calls with the same panel return equal Series.
- [ ] **Module docstring contains the literal text "Target convention (locked per C-D3)".**
- [ ] **No shift(-1 or shift(-2 outside this module:** grep `src/spy_v2/` for `shift(-` and confirm only `targets.py` matches.
- [ ] `pytest tests/test_targets.py` >= 8 cases passing.

**Verification.**
```bash
pytest tests/test_targets.py -v
python scripts/verify_phase.py --task C1
```


---

## Task C2: Leakage harness body

**Goal.** Implement the three-layered leakage harness whose skeleton was shipped in Phase A. Compute-time per-feature lag contracts (for `min_lag >= 1` features), audit-time future-invariance (canonical for `min_lag = 0`), audit-time target-correlation with pre-registered expected soft-warns.

**Outputs.**
- `src/spy_v2/integrity.py` extensions (skeleton already exists from Phase A):

  **Compute-time enforcement (`min_lag >= 1` only):**
  - `class LagContract(BaseModel)` — Phase A skeleton; Phase C adds validation logic:
    - `feature: str`
    - `min_lag: int`
    - `source_columns: list[str]`
    - `description: str`
    - `source_timestamp_rule: str | None = None` — for sentiment-like features with intra-day timing
  - `def register_contract(contract: LagContract) -> None` — adds to the global registry. Raises if feature name already registered.
  - `def get_registered_contracts() -> dict[str, LagContract]` — pure read.
  - `def validate_compute_time(feature_name: str, feature_series: pd.Series, panel: pd.DataFrame, strict: bool = True) -> None`:
    ```
    For features with min_lag >= 1, verify the feature does not depend on
    panel[source_columns] rows at index >= t - min_lag + 1 for the feature's
    output at index t.

    For features with min_lag = 0, this check is a no-op (logged as a skip)
    and audit-time future-invariance is the canonical leak detector.
    ```
    - For `min_lag = 0` features: log a skip note and return.
    - For `min_lag >= 1`: perturb `panel[source_column]` at rows with index `>= t - min_lag + 1` (forbidden range from t's perspective); recompute feature; assert `feature_series[:t+1]` is bit-identical. Test on 3 random `t` values from the interior of the panel.
    - If `strict=True`: raises `LeakageError` on violation. If `strict=False`: logs warning and returns.

  **Audit-time enforcement:**
  - `def audit_future_invariance(feature_panel: pd.DataFrame, panel: pd.DataFrame, build_fn: Callable[[pd.DataFrame], pd.DataFrame], n_test_dates: int = 5, seed: int = 0) -> dict[str, list[str]]`:
    - For each of `n_test_dates` randomly chosen interior dates `t`: create perturbed panel by replacing rows at index > t with NaN; call `build_fn(perturbed_panel)`; assert all feature columns' values at index <= t are bit-identical to the original.
    - Returns dict `{date_t: list_of_violating_columns}`. Empty dict on success.
  - `def audit_target_correlation(feature_panel: pd.DataFrame, target: pd.Series, overrides_path: Path, soft_threshold: float = 0.4, hard_threshold: float = 0.7) -> dict`:
    - For each feature column: compute Pearson and Spearman correlation with target on rows where both are non-NaN.
    - Hard fail if `|pearson| > hard_threshold` — raise `LeakageError` listing offending features.
    - Soft warn if `soft_threshold < |pearson| <= hard_threshold` — require matching entry in `config/feature_overrides.yaml`; raise `LeakageError` if any soft-warn feature lacks an override.
    - Returns a report dict with per-feature `pearson`, `spearman`, `status` (`"pass"` / `"soft_warn_overridden"` / `"hard_fail"`).
  - `def audit_negative_shifts(features_module_path: Path = Path("src/spy_v2/features")) -> list[tuple[str, int, str]]`:
    - Greps every `.py` file in the features directory for patterns: `shift(-`, `shift(neg`, `shift(-1`, `shift(-2`. Returns list of `(filename, line_number, line_content)`.
    - Whitelist: `src/spy_v2/targets.py` is exempt (but it shouldn't be in features/ anyway — defense in depth).
    - Used by C8 verifier; raises if any matches.

  **Exception class:**
  - `class LeakageError(Exception)` — message must include feature name, check type (compute_time | future_invariance | target_correlation | negative_shift), and diagnostic detail.

  **Expected soft-warn features (NOT a bug to fix).** The 0.4 soft-warn threshold is calibrated to catch unexpected target correlations, not legitimate momentum-shaped signals. The following features are expected to land in the 0.4–0.65 correlation band and require pre-written override entries in `config/feature_overrides.yaml`:

  - `return_1d` — by construction, recent return correlates with near-term momentum.
  - `return_5d` — similar, weaker but real momentum signal.
  - `ema9_above_ma20` — binary momentum indicator; correlation depends on period's bull/bear mix.
  - `bullish_ma_stack` — strongest binary momentum indicator; likely to hit soft-warn band.
  - `ema9_ma20_x_vix` — interaction may amplify into soft-warn band depending on period.

  For each of these, the override entry's `justification` should explain *why the correlation is structural and not leakage*. The template:

  ```yaml
  overrides:
    - feature: return_1d
      correlation_observed: <filled in by audit>
      correlation_threshold: 0.4
      justification: |
        return_1d is yesterday's return. Its correlation with tomorrow's
        target reflects short-horizon momentum, a well-documented market
        property. The feature uses spy_close.pct_change(1), which depends
        only on spy_close[t] and spy_close[t-1] — both known at close of t
        and strictly prior to target's open[t+1] -> open[t+2] window. Leakage
        paths verified via audit_future_invariance (passes) and
        audit_negative_shifts (no matches).
      approved_by: <human reviewer name>
      approved_on: <ISO date>
  ```

  **What the AI-assisted workflow should NOT do** when these features hit soft-warn:
  - Weaken the feature (e.g., shift by an extra day) to push correlation below threshold.
  - Remove the feature.
  - Lower the soft-warn threshold.
  - Submit an override with a generic "this is fine" justification.

  **What the AI-assisted workflow SHOULD do:**
  - Write a substantive justification per the template, citing the leakage-harness checks that DID pass.
  - If the feature hits soft-warn AND fails any of the other leakage checks (future-invariance, negative-shift), reject the override and treat as a hard fail.
  - Surface the expected-override list to the human reviewer at the Phase C exit checklist for sign-off.

- `config/feature_overrides.yaml` — initial entries for expected soft-warns:
  ```yaml
  overrides:
    - feature: return_1d
      correlation_observed: null  # populated by first audit
      correlation_threshold: 0.4
      justification: |
        return_1d = spy_close.pct_change(1) uses close[t] and close[t-1]. Both
        are known at close of t, strictly prior to the target's open[t+1] to
        open[t+2] window. Its correlation with target reflects short-horizon
        momentum, a documented market property. Future-invariance and
        negative-shift checks pass independently.
      approved_by: <human reviewer name>
      approved_on: <ISO date>
    - feature: return_5d
      correlation_observed: null
      correlation_threshold: 0.4
      justification: |
        return_5d = spy_close.pct_change(5) uses close[t-5..t]. Same momentum
        rationale as return_1d, weaker signal at 5-day horizon. Leakage checks
        pass independently.
      approved_by: <human reviewer name>
      approved_on: <ISO date>
    - feature: ema9_above_ma20
      correlation_observed: null
      correlation_threshold: 0.4
      justification: |
        Binary structural momentum indicator. EMA9 > MA20 reflects short-term
        trend strength. Both inputs use spy_close[<=t]; no future leakage.
        Future-invariance and negative-shift checks pass.
      approved_by: <human reviewer name>
      approved_on: <ISO date>
    - feature: bullish_ma_stack
      correlation_observed: null
      correlation_threshold: 0.4
      justification: |
        Conjunction of three structural momentum flags. All inputs use
        spy_close[<=t]. Strongest momentum signal in the technical family,
        expected to land in the upper soft-warn band. Leakage checks pass.
      approved_by: <human reviewer name>
      approved_on: <ISO date>
  ```

  Interaction features may be added to this list after the first audit run; if `ema9_ma20_x_vix` or similar lands in the soft-warn band, write its override following the same template before re-running.

- `tests/test_integrity_leakage.py`.

**Test infrastructure:**
- `scripts/_generate_test_fixture.py` — one-time script that reads the Phase A clean panel and writes `tests/fixtures/real_panel_slice.parquet` containing rows from 2020-03-15 to 2020-04-15 plus all required columns. Committed and re-runnable. If the clean panel is missing, the script prints regeneration instructions.
- `tests/fixtures/real_panel_slice.parquet` — committed. Small (~22 rows × ~15 cols, well under 50KB).
- `tests/conftest.py` — pytest fixture `real_panel_slice` that loads the parquet once per test session.

**Implementation notes.**
- The compute-time check works by mutation-testing the source columns for features with `min_lag >= 1`. For `min_lag = 0` features (all of Phase C), audit-time future-invariance carries the load. This division concentrates the compute-time machinery where it does unique work — primarily Phase D sentiment features.
- The target-correlation check is computed on the trainable period only — verify `target.index.max() < cfg.holdout_start`.
- Pearson correlation on a binary target with NaN handling: drop pairs where either is NaN; raise if fewer than 100 non-NaN pairs (statistical reliability floor).
- Spearman is informational only in Phase C; report it but do not gate.

**Acceptance criteria.**
- [ ] `LagContract` registration: duplicate registration raises with clear message.
- [ ] `validate_compute_time` is a no-op for features with `min_lag = 0` and logs a skip note.
- [ ] `validate_compute_time` correctly detects a deliberately leaky `min_lag=1` feature (test fixture: feature that uses `panel["sent_avg"][t]` — current row — when contract claims `min_lag=1`). Raises `LeakageError`.
- [ ] `validate_compute_time` passes a correctly-lagged `min_lag=1` feature (test fixture: feature that uses `panel["sent_avg"][t-1]`).
- [ ] `audit_future_invariance` returns empty dict for the Phase B `signal_to_weight` function (sanity: known-clean function).
- [ ] `audit_future_invariance` detects a deliberately leaky feature panel (fixture: feature that depends on future panel rows).
- [ ] `audit_target_correlation` hard-fails on a feature that IS the target (correlation = 1.0). Raises with feature name in message.
- [ ] `audit_target_correlation` soft-warns at 0.5 correlation absent an override; passes with a matching override entry.
- [ ] `audit_target_correlation` returns full report dict including Spearman.
- [ ] `audit_target_correlation` raises if fewer than 100 non-NaN feature-target pairs.
- [ ] `audit_negative_shifts` returns the line numbers and file paths of grep matches; passes (empty list) when no matches.
- [ ] `LeakageError` messages include feature name and check type.
- [ ] `config/feature_overrides.yaml` initially contains expected-override entries for `return_1d`, `return_5d`, `ema9_above_ma20`, `bullish_ma_stack`. Each has a substantive justification matching the template above. `approved_by` and `approved_on` populated through the AI-assisted workflow with human reviewer name and ISO date at C2 sign-off.
- [ ] `tests/fixtures/real_panel_slice.parquet` exists, is committed, and is loaded by `real_panel_slice` pytest fixture without error.
- [ ] The fixture covers 2020-03-15 to 2020-04-15 and contains all SPY/VIX/USO/MOVE/TLT columns from the clean panel.
- [ ] Regeneration script `scripts/_generate_test_fixture.py` is committed and re-runnable.
- [ ] `pytest tests/test_integrity_leakage.py` >= 16 cases passing.

**Verification.**
```bash
pytest tests/test_integrity_leakage.py -v
python scripts/verify_phase.py --task C2
```


---

## Task C3: Technical features

**Goal.** Build the technical feature family. All features pure, all registered with `LagContract`, all tested for leakage and determinism on both random and real-data fixtures.

**Outputs.**
- `src/spy_v2/features/technical.py`:

  **Price-vs-MA features:**
  - `def price_ema9(panel) -> pd.Series` — `spy_close / EMA9 - 1`.
  - `def price_ma20(panel) -> pd.Series`.
  - `def price_ma40(panel) -> pd.Series`.
  - `def price_ma200(panel) -> pd.Series`.

  **MA gap features:**
  - `def ema9_ma20_gap(panel) -> pd.Series` — `EMA9 / MA20 - 1`.
  - `def ma20_ma40_gap(panel) -> pd.Series`.
  - `def ma40_ma200_gap(panel) -> pd.Series`.

  **MA cross flags:**
  - `def ema9_above_ma20(panel) -> pd.Series` — `(EMA9 > MA20).astype(int8)`.
  - `def ma20_above_ma40(panel) -> pd.Series`.
  - `def ma40_above_ma200(panel) -> pd.Series`.
  - `def bullish_ma_stack(panel) -> pd.Series` — all four MAs in bullish order.
  - `def bearish_ma_stack(panel) -> pd.Series`.

  **Momentum and volume:**
  - `def return_1d(panel) -> pd.Series` — `spy_close.pct_change(1)`.
  - `def return_5d(panel) -> pd.Series` — `spy_close.pct_change(5)`.
  - `def volume_ratio(panel) -> pd.Series` — `spy_volume / spy_volume.rolling(20).mean()`.
  - `def bollinger_width(panel) -> pd.Series` — `(Bollinger_Top - Bollinger_Bottom) / MA20`.

  **Internal helpers (not registered):**
  - `def _ma(panel, window) -> pd.Series` — `spy_close.rolling(window, min_periods=window).mean()`.
  - `def _ema(panel, span) -> pd.Series` — `spy_close.ewm(span=span, min_periods=span, adjust=False).mean()`.
  - `def _bollinger_top(panel, window=20, n_std=2) -> pd.Series`.
  - `def _bollinger_bottom(panel, window=20, n_std=2) -> pd.Series`.

- `LagContract` registrations for every public feature. All technical features have `min_lag=0` because they depend only on `spy_close` and `spy_volume`, known at close of t.

- `tests/test_features_technical.py`.

**Implementation notes.**
- Every feature is a pure function: `panel: pd.DataFrame -> pd.Series`.
- Use `min_periods` equal to the window length on rolling computations.
- Helper functions prefixed with `_` are internals; not registered.
- `min_lag=0` means: feature[t] uses spy_close[t] but not spy_close[t+1]. Audit-time future-invariance is the canonical leak check.

**Acceptance criteria.**
- [ ] Every feature function is pure (two calls with same panel return equal Series).
- [ ] Every feature function output is indexed identically to input panel.
- [ ] Every feature function is registered in `LagContract` registry at module import.
- [ ] **Determinism (random fixtures):** for each feature, 5 random panel fixtures (seeds 0-4, ~250 days, realistic OHLCV ranges) produce bit-identical output on repeated calls.
- [ ] **Determinism (real fixture):** for each feature, the `real_panel_slice` fixture (2020-03-15 to 2020-04-15) produces bit-identical output on repeated calls.
- [ ] **Future-invariance (random fixtures):** for each feature, perturbing panel rows at index > t leaves feature[:t+1] bit-identical across all 5 random fixtures.
- [ ] **Future-invariance (real fixture):** same check passes on `real_panel_slice`.
- [ ] **No negative shifts:** grep `src/spy_v2/features/technical.py` for `shift(-` returns no matches.
- [ ] **Convention test for MAs:** `_ma(panel, 20)` on a synthetic panel of constant prices = 100 returns 100.0 from row 19 onward, NaN before.
- [ ] **bullish_ma_stack consistency:** if `bullish_ma_stack[t] == 1`, then `ema9_above_ma20[t] == 1` AND `ma20_above_ma40[t] == 1` AND `ma40_above_ma200[t] == 1`.
- [ ] `pytest tests/test_features_technical.py` >= 22 cases passing.

**Verification.**
```bash
pytest tests/test_features_technical.py -v
python scripts/verify_phase.py --task C3
```

---

## Task C4: Macro features

**Goal.** Build the macro feature family. VIX, USO, MOVE, TLT-derived features. All registered with `LagContract`.

**Outputs.**
- `src/spy_v2/features/macro.py`:

  For each macro asset in `[vix, uso, move, tlt]`, build the parallel set: `ret_1d`, `ret_5d`, `dist_ma10`, `z20`, `vol_10`. 5 transforms × 4 assets = 20 functions.

  **Functions:**
  - `def vix_ret_1d(panel) -> pd.Series` — `panel["vix_close"].pct_change(1)`.
  - `def vix_ret_5d(panel) -> pd.Series` — `panel["vix_close"].pct_change(5)`.
  - `def vix_dist_ma10(panel) -> pd.Series` — `vix_close / vix_close.rolling(10).mean() - 1`.
  - `def vix_z20(panel) -> pd.Series` — rolling-20 z-score.
  - `def vix_vol_10(panel) -> pd.Series` — 10-day rolling std of vix_ret_1d.
  - (Same 5 transforms for USO, MOVE, TLT.)

  **TLT-specific note:** TLT was ingested in Phase A as a contingency for MOVE substitution. Phase C builds TLT features unconditionally per C-D1 (let regularization decide). If MOVE coverage in the trainable window is incomplete (per Phase A's three-tier waterfall), document the affected dates in the module docstring.

- `LagContract` registrations. All macro features have `min_lag = 0`. Per the master decision log: "macro at lag-0 (settles at close)." Macro values at close of t are known at close of t and can be used in signal[t]. This matches the convention applied to technical features. Future-invariance is the canonical leak test for `min_lag = 0` features per C2 implementation notes.

- `tests/test_features_macro.py`.

**Implementation notes.**
- Z-score features use `min_periods=window` to avoid early-period instability. First `window-1` rows are NaN.
- All rolling computations use the asset's close price as the source.
- Each macro feature's `LagContract.source_columns` lists the single corresponding `<asset>_close` column.

**Acceptance criteria.**
- [ ] All 20 functions exist and are pure.
- [ ] Every function registered in `LagContract` with `min_lag=0` and the correct single source column.
- [ ] **Determinism (random fixtures):** 5-fixture determinism test passes for every function.
- [ ] **Determinism (real fixture):** `real_panel_slice` produces bit-identical output on repeated calls for every function.
- [ ] **Future-invariance (random fixtures):** passes for every function across all 5 random fixtures.
- [ ] **Future-invariance (real fixture):** passes on `real_panel_slice`.
- [ ] **No negative shifts:** grep `src/spy_v2/features/macro.py` returns no matches.
- [ ] **Z-score sanity:** for a constant input series, z-score is NaN before window; after window, rolling std = 0, handled by setting z-score to 0.0 with documentation in docstring.
- [ ] **Distance-from-MA sanity:** for a constant input series, `dist_ma10` is 0.0 from row 9 onward.
- [ ] `pytest tests/test_features_macro.py` >= 24 cases passing.

**Verification.**
```bash
pytest tests/test_features_macro.py -v
python scripts/verify_phase.py --task C4
```


---

## Task C5: Regime features (data-driven crisis with config-scalar pre-window peak)

**Goal.** Build regime features with expanding-window quantiles (per Phase B B-D10a) and the data-driven crisis algorithm (per C-D6) seeded by a documented pre-window peak from `config/regimes.yaml`. Deprecate Phase B's `_placeholder_regimes`.

**Outputs.**
- `config/regimes.yaml` (NEW file):

  ```yaml
  crisis_regime:
    dd_threshold: -0.20
    pre_window_peak_lookup:
      value: 339.08
      asset: SPY
      series: spy_close (auto-adjusted via yfinance auto_adjust=True)
      peak_date: 2020-02-19
      lookup_date: <populated during the first run>
      source: yfinance one-time query, cross-checked against published SPY all-time-high records
      rationale: |
        The trainable window begins 2020-03-27, already mid-COVID-drawdown.
        The crisis_regime function requires an expanding-window peak to compute
        drawdown, but the in-window expanding peak at t=0 is spy_close[0] itself
        — roughly 30% below the true pre-window peak. Without this seed, the
        algorithm would not detect drawdown from a peak it cannot see, and would
        miss the COVID episode entirely.

        The single scalar is the minimum information needed. A full data-window
        extension into Phase A would be disproportionate to the surgical
        requirement.

        Verification: this value was looked up via yfinance on lookup_date.
        Reproducibility: run scripts/lookup_pre_window_peak.py to regenerate.

  vix_tercile:
    cold_start_days: 60

  high_vix_flag:
    threshold_z: 1.0
    cold_start_days: 60

  oil_spike_flag:
    threshold_5d: 0.05

  move_stress_flag:
    threshold_z: 1.0

  spy_trend:
    ma_window: 200
    slope_window: 20
    cold_start_days: 220
  ```

- `scripts/lookup_pre_window_peak.py` — one-time utility: queries yfinance for SPY from 2019-01-01 to 2020-03-26, finds the max adjusted close, prints `value`, `peak_date`, `lookup_date`. Output human-readable; human pastes values into `config/regimes.yaml`. Committed and re-runnable; not invoked from other code.

- `src/spy_v2/features/regimes.py`:

  **Core regime orchestrator (matches Phase B's cross-phase contract):**
  ```python
  def compute_regimes(panel: pd.DataFrame, regime_spec: dict) -> pd.DataFrame
  ```
  Returns DataFrame indexed identically to panel with one column per regime in regime_spec.

  **Individual regime functions:**

  - `def vix_tercile(panel: pd.DataFrame) -> pd.Series`:
    - Expanding-window terciles of `vix_close`.
    - At date t: compute quantiles q33, q67 over `vix_close[:t+1]` inclusive.
    - Label: `"low"` if `vix_close[t] <= q33`, `"high"` if `>= q67`, else `"mid"`.
    - Cold-start: first 60 trading days return `"unknown"`.

  - `def high_vix_flag(panel: pd.DataFrame, threshold_z: float = 1.0) -> pd.Series`:
    - Binary flag: 1 if VIX z-score (expanding window) exceeds threshold.
    - Cold-start: 0 for first 60 days.

  - `def oil_spike_flag(panel: pd.DataFrame, threshold_5d: float = 0.05) -> pd.Series`:
    - Binary flag: 1 if `uso_close.pct_change(5) > threshold_5d`.

  - `def move_stress_flag(panel: pd.DataFrame, threshold_z: float = 1.0) -> pd.Series`:
    - Binary flag: 1 if MOVE z-score (expanding window) exceeds threshold.

  - `def risk_off_flag(panel: pd.DataFrame) -> pd.Series`:
    - Binary flag: 1 if `(high_vix_flag + oil_spike_flag + move_stress_flag) >= 2`.

  - `def spy_trend(panel: pd.DataFrame, window: int = 200) -> pd.Series`:
    - Bull/bear: `"bull"` if `MA200` slope over last 20 days is positive, else `"bear"`.
    - Cold-start: first 220 days return `"unknown"`.

  - `def crisis_regime(panel: pd.DataFrame, dd_threshold: float = -0.20, pre_window_peak: float | None = None) -> pd.Series`:
    - **Data-driven peak-to-trough-to-recovery detection (live-mode only) per C-D6.**
    - Algorithm:
      1. Initialize `running_peak = pre_window_peak if pre_window_peak is not None else -float("inf")`.
      2. Initialize state variable `in_crisis = False` and `crisis_peak_value = None`.
      3. For each row t in order:
         - `running_peak = max(running_peak, spy_close[t])`.
         - If not `in_crisis`:
           - Compute `dd = spy_close[t] / running_peak - 1`.
           - If `dd <= dd_threshold`: set `in_crisis = True`, `crisis_peak_value = running_peak`.
         - Else (`in_crisis`):
           - If `spy_close[t] >= crisis_peak_value`: set `in_crisis = False`, `crisis_peak_value = None`.
         - `crisis_regime[t] = 1 if in_crisis else 0`.
      4. Returns `pd.Series` of int8.
    - When `pre_window_peak` is None, behaves as pure in-window detector (suitable for unit tests starting from normal market state).
    - When supplied, the seeded peak unlocks detection of an in-progress crisis at window start.

  **Caller wiring:** `pipeline.build_feature_panel` reads `config/regimes.yaml` and passes `pre_window_peak` to `crisis_regime` via `regime_spec`. Example:
  ```python
  regime_spec = {
      "crisis": {
          "type": "crisis_regime",
          "kwargs": {"pre_window_peak": cfg.regimes.crisis.pre_window_peak_lookup.value}
      }
  }
  ```

- `tests/test_features_regimes.py`.

**Implementation notes.**
- Expanding-window quantile computation: `panel["vix_close"].expanding(min_periods=60).quantile(0.33)`. Pandas supports this directly.
- Categorical features (`vix_tercile`, `spy_trend`) returned as string Series. Phase E one-hot encodes inside training folds only.
- Binary flags are int8.
- `crisis_regime` uses a stateful loop. The one feature where a simple vectorized expression isn't possible — implement as a single pass with state variables.

**Acceptance criteria.**
- [ ] All 8 functions exist and are pure (with `pre_window_peak` controlling crisis seed).
- [ ] All functions registered in `LagContract` with `min_lag=0`.
- [ ] **Determinism (random fixtures):** 5-fixture determinism test passes for every function. Crisis function tested with both `pre_window_peak=None` and a synthetic seed value.
- [ ] **Determinism (real fixture):** `real_panel_slice` produces bit-identical output on repeated calls.
- [ ] **Future-invariance (random fixtures):** for each function, perturbing rows at index > t leaves output[:t+1] bit-identical across all 5 random fixtures. This is the critical test for expanding-window quantiles.
- [ ] **Future-invariance (real fixture):** passes on `real_panel_slice`.
- [ ] **No negative shifts:** grep `src/spy_v2/features/regimes.py` returns no matches.
- [ ] **Expanding-window quantile test:** synthetic panel with `vix_close = [10, 20, 30, ..., 100]` produces tercile labels reflecting expanding distributions.
- [ ] **`config/regimes.yaml` validation:** file exists, parses as valid YAML, contains a populated `pre_window_peak_lookup.value` (numeric, not null) and `lookup_date` (ISO date string). If `value` is null or `lookup_date` is unset, C5 verifier fails with instructions to run `scripts/lookup_pre_window_peak.py`.
- [ ] **Crisis algorithm validation:** on the trainable window 2020-03-27 to holdout_start with `pre_window_peak` from config, `crisis_regime` flags exactly one episode with:
  - Start (`in_crisis = True`) at t=0 (window starts mid-crisis).
  - End (recovery) date within 5 trading days of 2020-08-18.
  - Length between 100 and 130 trading days.
- [ ] **Crisis algorithm without seed:** when `pre_window_peak=None`, the algorithm runs without error and produces 0s until any in-window 20% drawdown occurs.
- [ ] **Crisis algorithm live-mode:** at any date t within the COVID episode, `crisis_regime[t] = 1`. Outside the episode, 0.
- [ ] **`compute_regimes` orchestrator:** accepts `regime_spec={"vix_tercile": {"type": "vix_tercile"}, "crisis": {"type": "crisis_regime", "kwargs": {"pre_window_peak": 339.08}}}` and returns a DataFrame with two columns.
- [ ] **Phase B placeholder deprecation:** `evaluation._placeholder_regimes` is deleted from `src/spy_v2/evaluation.py`. Any remaining import in test code is moved to a test fixture.
- [ ] **Phase A and Phase B verifiers NOT re-run** as part of C5. They remain valid from their phase boundaries; no Phase A backport is performed.
- [ ] `pytest tests/test_features_regimes.py` >= 18 cases passing.

**Verification.**
```bash
python scripts/lookup_pre_window_peak.py  # one-time; populate config/regimes.yaml
pytest tests/test_features_regimes.py -v
python scripts/verify_phase.py --task C5
```


---

## Task C6: Interaction features

**Goal.** Build the technical × macro interaction features identified in V1 as informative. All registered with `LagContract`.

**Outputs.**
- `src/spy_v2/features/interactions.py`:
  - `def ema9_ma20_x_vix(panel) -> pd.Series` — `ema9_ma20_gap(panel) * vix_z20(panel)`.
  - `def ma20_ma40_x_move(panel) -> pd.Series` — `ma20_ma40_gap(panel) * move_z20(panel)`.
  - `def return5d_x_vix(panel) -> pd.Series` — `return_5d(panel) * vix_ret_1d(panel)`.
  - `def bollinger_x_move(panel) -> pd.Series` — `bollinger_width(panel) * move_ret_5d(panel)`.
  - `def volume_x_oil(panel) -> pd.Series` — `volume_ratio(panel) * uso_ret_1d(panel)`.

- `LagContract` registrations: `min_lag = 0` for all interactions. Source columns: union of source columns from the two component features.

- `tests/test_features_interactions.py`.

**Implementation notes.**
- Interactions call the component feature functions and multiply. They do NOT re-derive from raw panel columns — the canonical implementation is the one in technical.py / macro.py.
- Interactions inherit the leakage properties of their components. If components pass leakage checks, interactions do too — but the checks must be re-run anyway because multiplication can amplify near-target-correlation features into above-threshold ones.
- The target-correlation check is especially important for interactions; some may exceed the 0.4 soft threshold. New override entries written following the C2 template before re-running the audit.

**Acceptance criteria.**
- [ ] All 5 interaction functions exist and are pure.
- [ ] All registered in `LagContract`.
- [ ] **Determinism (random fixtures):** 5-fixture test passes for every interaction.
- [ ] **Determinism (real fixture):** `real_panel_slice` produces bit-identical output on repeated calls.
- [ ] **Future-invariance (random fixtures):** passes for every interaction across all 5 random fixtures.
- [ ] **Future-invariance (real fixture):** passes on `real_panel_slice`.
- [ ] **Component consistency:** for a test panel, `ema9_ma20_x_vix(panel)` equals `ema9_ma20_gap(panel) * vix_z20(panel)` exactly (no NaN-handling drift).
- [ ] **No negative shifts.**
- [ ] `pytest tests/test_features_interactions.py` >= 7 cases passing.

**Verification.**
```bash
pytest tests/test_features_interactions.py -v
python scripts/verify_phase.py --task C6
```

---

## Task C7: Sentiment lag contract reservations

**Goal.** Reserve column names and full lag contracts for Phase D sentiment features per C-D5. No code, no stubs, just registry entries.

**Outputs.**
- `src/spy_v2/features/sentiment_contracts.py`:
  - Module docstring: "Phase C reserves LagContract entries for Phase D sentiment features. No functions are implemented here. Phase D adds implementations in `src/spy_v2/features/sentiment.py`."
  - `def register_phase_d_contracts() -> None`:
    - Registers `LagContract` entries for the following reserved feature names. Each has `min_lag=1`, `source_timestamp_rule="news_published_at < market_close_t"`, and a description indicating Phase D ownership.
    - Reserved names:
      - `sent_avg_lag1` — daily mean FinBERT sentiment score.
      - `sent_std_lag1` — daily std of FinBERT sentiment.
      - `sent_balance_lag1` — bullish count minus bearish count.
      - `sent_bullish_ratio_lag1` — bullish_count / total_count.
      - `sent_bearish_ratio_lag1` — bearish_count / total_count.
      - `sent_news_count_lag1` — total article count.
      - `sent_change_1d_lag1` — first difference of sent_avg_lag1.
      - `sent_ma3_lag1` — 3-day rolling mean of sent_avg.
      - `sent_ma5_lag1` — 5-day rolling mean of sent_avg.
      - `sent_vol_5_lag1` — 5-day rolling std of sent_avg.
      - `sent_extreme_bullish_lag1` — binary, sent_avg > 0.4.
      - `sent_extreme_bearish_lag1` — binary, sent_avg < -0.4.
      - `sent_x_vix_z20_lag1` — interaction: sent_avg × vix z-score.
      - `sent_x_move_z20_lag1` — interaction: sent_avg × move z-score.
      - `sent_x_uso_z20_lag1` — interaction: sent_avg × uso z-score.
      - `sent_bearish_ratio_x_vix_z20_lag1` — interaction.
      - `sent_news_count_x_bollinger_width_lag1` — interaction.

- `register_phase_d_contracts` called at module import. Loading `features/__init__.py` triggers registration.
- `tests/test_sentiment_contracts.py`.

**Implementation notes.**
- All 17 reserved names follow the convention `sent_*_lag1`. The lag-1 suffix is part of the name; Phase D builders use the same naming.
- No actual feature computation. Calling any of these names through a feature builder would fail until Phase D implements them.
- The `source_timestamp_rule` encodes: "news must have been published before market close on day t to be eligible for feature[t]." The compute-time check (active for `min_lag >= 1`) audits this at Phase D arrival.

**Acceptance criteria.**
- [ ] Module exists and contains no executable feature code.
- [ ] `register_phase_d_contracts` registers exactly 17 contracts.
- [ ] After import of `src/spy_v2/features/`, calling `get_registered_contracts()` returns at least 17 contracts whose names start with `sent_`.
- [ ] Every reserved contract has `min_lag=1` and a non-empty `source_timestamp_rule`.
- [ ] Attempting to compute any sentiment feature through the feature builder pipeline raises a clear "Not yet implemented; Phase D" message.
- [ ] `pytest tests/test_sentiment_contracts.py` >= 5 cases passing.

**Verification.**
```bash
pytest tests/test_sentiment_contracts.py -v
python scripts/verify_phase.py --task C7
```

---

## Task C8: Final leakage harness checks (negative-shift grep, override file, pre-commit hook)

**Goal.** Wire up the static-analysis components of the leakage harness so they run in the Phase C verifier and on every commit.

**Outputs.**
- `scripts/check_negative_shifts.py` — standalone CLI: calls `audit_negative_shifts` on `src/spy_v2/features/`; exits non-zero with diagnostic on any match. Used by both pre-commit hooks and the Phase C verifier.
- `.pre-commit-config.yaml` — append the hook below:

  ```yaml
  # .pre-commit-config.yaml — add this hook in addition to ruff and check-yaml from Phase A
  - repo: local
    hooks:
      - id: no-negative-shifts-in-features
        name: No negative .shift() in features/
        entry: python scripts/check_negative_shifts.py
        language: python
        pass_filenames: false
        files: ^src/spy_v2/features/.*\.py$
        types: [python]
  ```

  The hook fires only when files under `src/spy_v2/features/` change, keeping commits to other parts of the codebase fast.

- `config/feature_overrides.yaml` — already created in C2 with initial expected-overrides; verifier confirms it exists, is parseable, and contains entries for the expected soft-warn features.
- `docs/leakage_harness.md` (committed) — explains the three layers, the override workflow with example, the rationale for each check, and what to do when a check fails. Readable in 5 minutes. The document a future reviewer reads to understand the methodology.

**Implementation notes.**
- The pre-commit hook means a developer cannot commit a feature with a negative shift without explicit human override (skipping the hook).
- If the project has CI infrastructure (GitHub Actions or similar), add `scripts/check_negative_shifts.py` to the CI workflow as well. Pre-commit is a developer-local check; CI is the safety net.

**Acceptance criteria.**
- [ ] `python scripts/check_negative_shifts.py` exits 0 on the clean Phase C codebase.
- [ ] Introducing a deliberate `shift(-1)` in any feature file causes the script to exit non-zero with file path and line number.
- [ ] Pre-commit hook installed and active.
- [ ] `docs/leakage_harness.md` exists and is committed.
- [ ] Doc covers: three layers (compute-time for `min_lag >= 1`, future-invariance, target-correlation), the override workflow with example, the negative-shift grep, and a "what to do when X fails" troubleshooting section.

**Verification.**
```bash
python scripts/check_negative_shifts.py
python scripts/verify_phase.py --task C8
```


---

## Task C9: Feature panel build pipeline

**Goal.** Orchestrator that builds the full feature panel from the clean panel, runs all leakage audits, and writes the result with sidecar metadata.

**Outputs.**
- `src/spy_v2/pipeline.py` (NEW module):
  - `def build_feature_panel(panel: pd.DataFrame, cfg: Config, regime_spec: dict | None = None) -> pd.DataFrame`:
    1. Validate input: panel must include all required columns from Phase A clean build.
    2. Compute target via `targets.compute_target(panel)`.
    3. Compute all registered non-sentiment features. Each function from technical.py, macro.py, regimes.py, interactions.py is called on the panel.
    4. For regime features, read `config/regimes.yaml` and pass `pre_window_peak` and other regime parameters to `crisis_regime` and other regime functions via `regime_spec`.
    5. Concatenate feature Series into a DataFrame, target as the final column.
    6. Run audit-time checks: future-invariance, target-correlation, negative-shift grep. Any hard failure raises `LeakageError`. Soft warnings reported but pass if matched by an override entry.
    7. Drop rows where target is NaN (last 2 rows).
    8. Drop rows with NaN features (e.g., cold-start rows for rolling features).
    9. Return the feature DataFrame.
  - `def write_feature_panel(feature_panel: pd.DataFrame, audit_report: dict, output_dir: Path, config_hash: str) -> Path`:
    - Writes `data/features/features_<config_hash>.parquet`.
    - Writes `data/features/features_<config_hash>.meta.json` containing: row count, date range, feature count, per-feature correlation report from audit, list of soft-warn overrides applied, sha256 of the parquet, run hash.
  - `def load_feature_panel(output_dir: Path, config_hash: str) -> tuple[pd.DataFrame, dict]`:
    - Loads panel and metadata.
    - Validates sha256 matches the metadata; raises on mismatch.

- `scripts/build_features.py` — CLI orchestrator: loads clean panel, calls `build_feature_panel`, writes output. Logs every step via Phase A's audit log (`feature_build_start`, `feature_build_complete`, `leakage_audit_pass`, etc.).

- `tests/test_pipeline.py`.

**Implementation notes.**
- `build_feature_panel` is the single point at which all features are computed together. Models in Phase E consume `load_feature_panel`, not individual feature functions.
- The audit report is the consolidated leakage findings — it goes into the feature panel's metadata so consumers can inspect it.
- Re-running `build_features.py` with the same config produces a bit-identical parquet (per the Phase A/B determinism standard).
- Computation budget: full feature build over the trainable window should complete in under 30 seconds on a laptop. If slower, profile.

**Acceptance criteria.**
- [ ] `build_feature_panel` returns a DataFrame with rows = trainable_window_dates - 2 (target NaN drop) - cold_start_rows and columns = all_registered_non_sentiment_features + 1 (target).
- [ ] All feature columns have known dtypes (float for continuous, int8 for binary, string for categorical regimes).
- [ ] **No NaN in features after build:** rows with NaN features are dropped. Documented in the metadata.
- [ ] **Determinism:** re-running `build_features.py` with the same config produces a bit-identical parquet (sha256 equality).
- [ ] **Leakage audit pass:** `audit_future_invariance` returns empty dict; `audit_target_correlation` returns no hard failures and any soft warnings have matching overrides; `audit_negative_shifts` returns empty list.
- [ ] **Holdout exclusion:** the output panel contains no rows with index >= `cfg.holdout_start`.
- [ ] **Sentinel call:** attempting to call `build_feature_panel(panel, cfg, regime_spec={"sent_avg": {"type": "sent_avg"}})` raises with a Phase-D message.
- [ ] **Compute budget:** full build completes in under 60 seconds on a typical laptop (acceptance threshold; target 30s).
- [ ] `write_feature_panel` -> `load_feature_panel` round-trips losslessly.
- [ ] Tampering with the parquet causes `load_feature_panel` to raise via sha256 mismatch.
- [ ] `pytest tests/test_pipeline.py` >= 10 cases passing.

**Verification.**
```bash
python scripts/build_features.py
pytest tests/test_pipeline.py -v
python scripts/verify_phase.py --task C9
```

---

## Task C10: Phase C verification script

**Goal.** Single command that ratifies Phase C is complete and produces the gate report.

**Inputs.** Tasks C1–C9 complete.

**Outputs.**
- Updated `scripts/verify_phase.py`:
  - `--phase C` runs all C1–C9 acceptance criteria.
  - Produces `reports/phase_c_report.md` with:
    - Run hash, dependency versions, sklearn version (still pinned from Phase B).
    - Each task's checklist.
    - **Static checks:**
      - `targets.py`, `features/technical.py`, `features/macro.py`, `features/regimes.py`, `features/interactions.py`, `features/sentiment_contracts.py`, `pipeline.py` all exist.
      - `config/regimes.yaml` exists, parses, contains populated `pre_window_peak_lookup.value` (numeric) and `lookup_date` (ISO date).
      - `evaluation._placeholder_regimes` is deleted (or moved to test fixture).
      - `audit_negative_shifts(Path("src/spy_v2/features"))` returns empty list.
      - `config/feature_overrides.yaml` exists, is parseable YAML, contains entries for the expected soft-warn features with substantive justifications and populated `approved_by` / `approved_on`.
      - `tests/fixtures/real_panel_slice.parquet` exists and is committed.
      - `docs/leakage_harness.md` exists.
      - `models.py` still raises `NotImplementedError`.
      - `features/sentiment.py` does NOT exist (Phase D ships this).
    - **Cross-phase contract checks:**
      - `LagContract` registry contains contracts for: all non-sentiment features registered in C3–C6, plus 17 sentiment reservations from C7.
      - The feature panel parquet exists at `data/features/features_<config_hash>.parquet`.
      - The metadata JSON exists and references the parquet's sha256.
      - Phase A and Phase B were NOT modified during Phase C (verifier checks git log for changes to `src/spy_v2/ingest.py`, `src/spy_v2/data.py`, `src/spy_v2/strategy.py`, `src/spy_v2/evaluation.py` outside of the `_placeholder_regimes` deletion).
    - **Quantitative sanity snapshot:**
      - Total feature count (target ~50-65, including pre-target dropouts).
      - Date range of feature panel.
      - Number of features with Pearson correlation > 0.4 with target (target: count matches expected-override list ±2; if more, investigate unexpected entries).
      - Number of features with Pearson correlation > 0.7 with target (target: 0; this is a hard-fail threshold).
      - Crisis regime episode count in trainable window (target: 1) with dates.
      - Number of overrides in `config/feature_overrides.yaml`.
    - **Holdout-untouched check:** `data/results/holdout_access.log` unchanged from Phase B end-state.
    - Manual review questions.

**Manual review questions (Phase C):**

1. **Crisis algorithm validation:** Did the crisis algorithm produce exactly one episode in the trainable window with start at t=0 and end near 2020-08-18? If start is materially later (e.g., the window-start detection failed), the `pre_window_peak` in `config/regimes.yaml` may be set incorrectly or missing.

2. **Target-correlation flags:** Were any features in the 0.4–0.7 correlation soft-warn band beyond the pre-registered expected list (return_1d, return_5d, ema9_above_ma20, bullish_ma_stack, ema9_ma20_x_vix)? If so, list them, review the override justifications, and confirm each justification is genuinely defensible to a thesis committee.

3. **Hard-correlation failures:** Were any features at >0.7 correlation with target? This should be zero. If non-zero, the feature is leaky — fix the construction or remove the feature; do not add an override.

4. **Feature count:** Total non-sentiment feature count should land in the 35–55 range. If significantly outside this range, review whether features were missed or duplicated.

5. **Compute budget:** Did the feature build complete in under 30 seconds? If significantly slower, profile and identify the bottleneck.

6. **Phase A/B integrity:** Confirm no modifications to Phase A or Phase B modules were made during Phase C (other than the `_placeholder_regimes` deletion in `evaluation.py`).

7. **Override justifications:** For every entry in `config/feature_overrides.yaml`, is the `approved_by` and `approved_on` populated by a real human, not a placeholder?

8. **Sentiment reservations:** Confirm all 17 sentiment contract reservations are present in the registry. Phase D will fail to start if any are missing.

9. **Negative-shift grep:** `audit_negative_shifts` returns empty for the entire features/ directory? Confirm.

10. **Determinism:** Did two builds of the feature panel produce a bit-identical parquet? If not, identify the source of non-determinism.

**Acceptance criteria.**
- [ ] `python scripts/verify_phase.py --phase C` completes in under 180 seconds (leakage audits are not free).
- [ ] Exits 0 on a clean Phase C build.
- [ ] Exits non-zero with failing task ID and diagnostic on any failure.
- [ ] `reports/phase_c_report.md` regenerated with timestamp.
- [ ] Verifier never invokes `load_final_holdout_panel()`.

**Verification.**
```bash
python scripts/verify_phase.py --phase C
```

---

## Phase C exit checklist

Before signing off on Phase C and starting Phase D:

- [ ] All 10 tasks' verification commands pass.
- [ ] `reports/phase_c_report.md` reviewed; all 10 manual-review questions answered in writing.
- [ ] `data/features/features_<config_hash>.parquet` exists and is committed-or-regenerable. (The parquet itself is gitignored per Phase A; the metadata sidecar is not — confirm gitignore configuration is consistent.)
- [ ] `config/feature_overrides.yaml` reviewed; every entry has a real human in `approved_by` and a meaningful `justification`.
- [ ] `config/regimes.yaml` reviewed; `pre_window_peak_lookup.value` is populated, `lookup_date` is real, `rationale` is preserved verbatim.
- [ ] `docs/leakage_harness.md` reviewed for clarity by someone who didn't write it (teammate, if possible).
- [ ] `data/results/holdout_access.log` unchanged from Phase B end.
- [ ] No modules dirty in git at the phase-boundary commit.
- [ ] You can describe in writing, without code:
  - The target convention (open-to-open, 1-day, strict positive inequality).
  - Why expanding-window quantiles are mandatory and how they work.
  - The crisis-regime algorithm, why it uses live-mode only, and why the pre-window peak is supplied as a config scalar rather than via Phase A modification.
  - The three layers of the leakage harness, what each catches, and why compute-time is scoped to `min_lag >= 1`.
  - The override workflow and what would make a soft-warn override defensible vs not.

---

## What Phase C explicitly does *not* deliver

- No sentiment features. Phase D ingests, scores, and computes — the reservations from C7 wait.
- No model code. Phase E.
- No threshold tuning. Phase E.
- No calibration analysis exercise. Phase E (utilities built in Phase B).
- No final holdout consumption. Phase F.
- No regime-conditional model evaluation. Phase F (uses Phase C's regime labels via the contract from Phase B B-D10).
- **No modifications to Phase A or Phase B modules.** The pre-window peak is supplied via config, not via data-pipeline changes.

If at the Phase C → D boundary the AI-assisted workflow proposes to "start scoring sentiment with FinBERT since the contracts are ready," refuse. Phase D has its own pre-flight decisions (GDELT API behavior, Reddit data sourcing, FinBERT version pinning) that must be locked first.

---

## Cross-phase notes

**For Phase D (sentiment):**

1. **Reserved contracts are immutable.** The 17 contract reservations in C7 lock the column names, lag, and source_timestamp_rule. Phase D implements the feature functions; it does NOT change the names or the lag rule. If Phase D's sentiment-scoring pipeline produces output that doesn't fit lag=1, the architectural problem is in Phase D, not in the contracts.

2. **The leakage harness audits sentiment automatically.** Phase D's new feature functions go through the same three-layer audit. Compute-time validation is now active (sentiment is the first feature family with `min_lag >= 1`). Phase D's verifier should run all of C2's audit functions on the sentiment-augmented feature panel.

3. **The `source_timestamp_rule` is enforced at compute time.** "news_published_at < market_close_t" means: when aggregating news for date t, only include articles whose `published_at < market_close[t]`. Phase D's sentiment aggregation function must respect this. The compute-time check verifies by perturbing future news rows and confirming sentiment[:t+1] is bit-identical.

4. **The compute-time check is now load-bearing.** Phase C's compute-time machinery is exercised only on synthetic `min_lag=1` test fixtures. Phase D is its first real consumer. Verify Phase C's compute-time tests are genuinely strong before relying on them in Phase D.

**For Phase E (modeling):**

1. **Feature retention reporting per model class** (locked from C-P1 discussion):
   - **Logistic Regression with elastic net:** report non-zero coefficients at optimal λ as the "retained" feature set. Coefficient magnitudes go in the feature importance table.
   - **Random Forest and LightGBM:** report permutation importance per feature. The threshold separating "retained" from "pruned" features is a Phase E design decision. The only Phase B/C contract is that this threshold be pre-registered in the Phase E task doc *before* observing test-fold results. Phase C does not lock the threshold value.

2. **Categorical features in regimes.py.** `vix_tercile` and `spy_trend` return strings. Phase E one-hot encodes them inside training folds only (fit encoder on train fold, transform test fold) to avoid leakage via category set discovery.

3. **The audit report metadata travels with the feature panel.** Phase E loads the panel via `load_feature_panel` and gets the audit report alongside. The report should be surfaced in Phase E's experiment logs so model results carry forward the methodological provenance.

**For Phase F (final report):**

- Regime labels for the final report come from `features/regimes.compute_regimes(panel, regime_spec)`. The Phase B `_placeholder_regimes` is deleted; calls to it after Phase C would fail.
- The crisis regime feature is available as a slicing variable for the regime-conditional metrics table. Reporting should distinguish pre-COVID, during-COVID, post-COVID periods using the algorithmic boundaries, not hand-picked dates.
