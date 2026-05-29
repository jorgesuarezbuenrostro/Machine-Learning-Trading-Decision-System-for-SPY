# Phase B — Claude Code Task Instructions (Final, Consolidated)

**Project:** DAMO-699 Capstone — SPY Trading Decision System V2
**Phase:** B (Evaluation Infrastructure) — Weeks 3–4
**Scope:** Strategy engine, metrics, three-way comparison, null models, block bootstrap, calibration utilities, reporting skeleton, three-null demo report
**Exit gate:** `python scripts/verify_phase.py --phase B` returns 0 and produces `reports/phase_b_report.md`
**Depends on:** Phase A complete and verified.

---

## How to use this document

This is the consolidated, canonical spec for Phase B. All earlier patch sequences (v3, v3.1, v3.2) have been integrated inline. Work tasks in order B1 → B8. Do not skip ahead. Do not write code from later phases (real features, targets, models, sentiment) — Phase B fills in five modules and leaves the rest stubbed.

Each task has Goal, Outputs, Implementation notes, Acceptance criteria, Verification. Run `python scripts/verify_phase.py --task B<n>` after each task; do not advance on failures.

---

## Why Phase B comes before models

Phase B builds the entire evaluation and strategy machinery *before any real model exists*. Defining "success" before having results prevents the definition from being contaminated by what you observe. By the end of Phase B you will have:

- A full backtest of vol-targeted buy-and-hold SPY (the headline benchmark).
- Performance numbers for three nulls (unleveraged BH, vol-targeted BH, persistence).
- Block-bootstrap confidence intervals on each Sharpe and on each Sharpe-difference vs the headline benchmark.
- A `StrategyComparison` artifact pairing every challenger against the headline benchmark.
- Calibration utilities (raw + isotonic recalibration) ready for Phase E predictions.
- A working report skeleton with framed comparison-context.

If the headline ML strategy in Phase E does not visibly beat these nulls, you will know immediately.

---

## 0. Pre-flight decisions (locked, with rationale)

| ID | Decision | Resolution | Rationale |
|---|---|---|---|
| B-D1 | Signal interface | Models emit `p(up) in [0, 1]` daily. Threshold (config-driven) converts to `{0, 1}`. Vol targeting scales to `w in [0, max_leverage]`. | Probabilities preserved for calibration analysis. |
| B-D2 | Return convention | Open-to-open on auto-adjusted opens. Signal at close of t -> position at open of t+1 -> return earned from open of t+1 to open of t+2. | Matches decision-log convention literally. |
| B-D3 | Risk-free rate | Zero. Documented in metrics docstring. | Headline claim is Sharpe *difference* between two vol-targeted strategies; Rf cancels. |
| B-D4 | Cost model | `cost_t = |Delta w_t| * (roundtrip_bps / 2) / 10000`. Per day. Subtracted from gross. | Round-trip bps split half on entry, half on exit. Linear in bps (tested). |
| B-D5 | Vol estimation | 20-day EWMA std of daily returns, annualized by sqrt(252). Computed as `returns.ewm(halflife=20, min_periods=20).std() * sqrt(252)`. **No `.shift()` applied.** The open-to-open return convention already provides the appropriate lag (see B1 docstring worked example). | Adding `.shift(1)` would discard one day of legitimately available data. Leak safety verified by future-invariance test, not by shifting. |
| B-D6 | Leverage clamp | `w_t = signal_t * min(vol_target / realized_vol_t, max_leverage)`. Default max_leverage = 1.5. Cold-start (first 20 days): w = 0. | Decision log central value. |
| B-D7 | Annualization | 252 trading days/year. sqrt(252) for vol. *252 for return. | Standard for daily US equity. |
| B-D8 | Bootstrap | Stationary block bootstrap (Politis-Romano). Expected block length 10 days. 10,000 resamples. 95% percentile CI. | Block length ~ n^(1/3); 10k stable. |
| B-D9 | Hit rate | Per-day. Fraction of days with strategy daily return > 0. | Simpler than per-trade; more samples. |
| B-D10 | Regime labels home | `src/spy_v2/features/regimes.py` (Phase C). Phase B `evaluation.py` consumes regime labels via dependency injection. Phase B ships `_placeholder_regimes()` (sentinel) for verifier smoke-testing. | Avoids inverted dependency: features module owns definitions; evaluation slices on them. |
| B-D10a | Quantile regime labels use expanding window | For any quantile-based regime (e.g., VIX terciles), thresholds at date *t* computed from data in `[window_start, t]`. Full-sample quantiles forbidden. | Leak-safe; same function usable as Phase C feature and Phase B slice. |
| B-D11 | Demo report content | Phase B verifier renders three nulls on the trainable period: unleveraged BH, vol-targeted BH, persistence. Turnover-matched random built+tested in B4; exercised against ML model in Phase E. | Matching turnover against BH is degenerate. |
| B-D12 | Holdout in Phase B | Untouched. Verifier checks `data/results/holdout_access.log` is unchanged. | Holdout is consumed exactly once, in Phase F. |
| B-D13 | Three-way comparison structure | `StrategyComparison` dataclass and `compare_against_benchmark()` function in `evaluation.py`. Canonical interface for headline claim. | Makes the comparison structure explicit and reusable across Phases B and F. |
| B-D14 | Calibration utilities | `reliability_curve()`, `brier_score()`, `expected_calibration_error()`, `isotonic_recalibrate()` in `evaluation.py`. `render_reliability_diagram()` in `reporting.py`. Built and unit-tested in Phase B; consumed against real predictions in Phase E. | Same deferred-exercise pattern as turnover-matched random. Phase E's isotonic-ablation needs no mid-experiment `evaluation.py` changes. |
| B-D15 | Dependency promotions | `matplotlib` and `scikit-learn` move from Phase A's `modeling` extras into core deps. README's "Dependency changes by phase" section records this. | `matplotlib` needed by reporting; `scikit-learn` needed by `isotonic_recalibrate`. |
| B-D16 | Serialization | `BacktestResult` round-trips via `.parquet` + sidecar `.meta.json`. `StrategyComparison` round-trips via single pretty-printed JSON. B7's `null_benchmarks_<run_hash>/` is a structured directory with `manifest.json` listing all artifacts by sha256, validated for set-equality with files on disk. | Parquet+JSON is portable across pandas/numpy upgrades over the project lifetime; pickle is not. |

---

## 1. Module map

```
src/spy_v2/
├── strategy.py        <- B1, B2: weight construction + backtest engine
├── evaluation.py      <- B3: metrics, StrategyComparison, calibration utils, placeholder regimes
├── nulls.py           <- B4: null model implementations (NEW module)
├── bootstrap.py       <- B5: block bootstrap (NEW module)
└── reporting.py       <- B6: report skeleton + plot utilities + reliability diagrams
```

`features.py`, `targets.py`, `models.py` remain stubbed.


---

## Task B1: Strategy module — weight construction

**Goal.** Pure function converting a signal series into a position-weight series, applying thresholding and vol targeting, with no look-ahead.

**Outputs.**
- Extension to `src/spy_v2/config.py`:
  - `class StrategyConfig(BaseModel)`: `signal_threshold: float = 0.5`, `vol_target_annual: float = 0.15`, `max_leverage: float = 1.5`, `vol_halflife_days: int = 20`, `vol_min_days: int = 20`, `cold_start_weight: float = 0.0`.
- `config/strategy.yaml` populated.
- `src/spy_v2/strategy.py`:
  - `def signal_to_weight(signal: pd.Series, panel: pd.DataFrame, cfg: StrategyConfig) -> pd.Series` — pure function.
- `tests/test_strategy_weights.py`.

**Implementation notes.**

Vol estimation:
```python
returns = panel["spy_open"].pct_change()
realized_vol = (returns
                .ewm(halflife=cfg.vol_halflife_days, min_periods=cfg.vol_min_days)
                .std() * np.sqrt(252))
# NO .shift() — see docstring worked example for why.
```

Weight:
```python
binary_signal = (signal >= cfg.signal_threshold).astype(int)
leverage = (cfg.vol_target_annual / realized_vol).clip(upper=cfg.max_leverage)
weight = binary_signal * leverage
weight = weight.where(realized_vol.notna() & (realized_vol > 0), cfg.cold_start_weight)
```

**Docstring requirement (literal text in the docstring):**

```
Timestamp alignment (open-to-open return convention):

- signal[t] represents the signal generated at close of day t.
- The weight at row t represents the position taken at open of day t+1.
- returns = panel["spy_open"].pct_change()
  returns[t] = (open[t] / open[t-1]) - 1
  This is the return from open of t-1 to open of t — information available
  at open of t, and therefore at close of t.
- vol_estimate[t] uses EWMA over returns[0..t] inclusive.
  Because returns[t] is known at open of t < close of t < open of t+1,
  using vol_estimate[t] to size weight[t] is leak-safe by construction.
- NO .shift() is applied to vol_estimate. The lag is provided by the
  return convention, not by an explicit shift.

Worked example (date t = 2023-06-15, halflife = 20):
  - 2023-06-14 close: signal[t-1] generated using features through close of t-1.
  - 2023-06-15 open: returns[t] = open[t]/open[t-1] - 1 known.
                     weight[t-1] executed.
  - 2023-06-15 close: signal[t] generated. vol_estimate[t] computed using
                      returns[0..t]. All inputs known.
  - 2023-06-16 open: weight[t] executed at this price.
  - 2023-06-16 open to 2023-06-17 open: period during which weight[t] earns return.
```

**Acceptance criteria.**
- [ ] `signal_to_weight(pd.Series(1.0, index=...), panel, cfg)` produces vol-targeted buy-and-hold weights.
- [ ] Cold-start period (first `vol_min_days` rows) has `w = 0`.
- [ ] No NaN in output after cold-start.
- [ ] **Future-invariance test (canonical leak test):** for a fixed date `t` in the middle of the test fixture, compute weights with the full panel. Create a perturbed panel where rows at index > t are replaced with NaN (or random values). Recompute weights. Assert `weights[:t+1]` is bit-identical between the two computations.
- [ ] **Panel-shift test:** shifting `panel` forward by 1 day changes output at the boundary where new future data is introduced; shifting backward by 1 day does not change output prior to the shift boundary.
- [ ] **Convention test:** verify the docstring example numerically — given a synthetic panel where `open[t-1] = 100, open[t] = 101`, `returns[t] = 0.01` and is in `vol_estimate[t]`'s EWMA window.
- [ ] Weight always in `[0, max_leverage]`.
- [ ] Weight exactly 0 wherever binary signal is 0.
- [ ] Determinism: bit-identical output across two subprocess calls.
- [ ] `pytest tests/test_strategy_weights.py` >= 12 cases passing.

**Verification.**
```bash
pytest tests/test_strategy_weights.py -v
python scripts/verify_phase.py --task B1
```

---

## Task B2: Strategy module — backtest engine

**Goal.** Apply weights to market returns, charge costs, compute strategy returns. Produce a structured result with parquet+JSON serialization.

**Outputs.**
- Extension to `src/spy_v2/config.py`:
  - `class BacktestConfig(BaseModel)`: `roundtrip_bps: float = 0.0`, `initial_capital: float = 1.0`.
- `src/spy_v2/strategy.py`:
  - `@dataclass(frozen=True) class BacktestResult`:
    - Series attributes: `weights`, `gross_returns`, `costs`, `net_returns`, `equity_curve`, `turnover`.
    - `meta: dict` — label, signal_source, `strat_cfg.model_dump()` (when wrapper used), `bt_cfg.model_dump()`, period_start, period_end, n_days, config_hash, run_hash.
    - Method `to_parquet(self, path: Path) -> None`:
      - Writes `<path>` (the parquet): single DataFrame with columns `[weights, gross_returns, costs, net_returns, equity_curve, turnover]`, indexed by date.
      - Writes `<path>.with_suffix('.meta.json')`: the `meta` dict, JSON-serialized with ISO date strings.
    - Classmethod `from_parquet(cls, path: Path) -> BacktestResult` — reads both, reconstructs the dataclass.
  - `def backtest_from_weights(weights, panel, bt_cfg, label) -> BacktestResult` — pure.
  - `def backtest(signal, panel, strat_cfg, bt_cfg, label) -> BacktestResult` — convenience wrapper.
- `tests/test_strategy_backtest.py`.

**Implementation notes.**
- Period return for weight at row t: `r_period_t = panel["spy_open"].pct_change().shift(-1)[t]`. Aligns the return earned with the weight that earned it.
- Gross: `r_strat_t = w_t * r_period_t`. Turnover: `|Delta w_t|`, first row = `|w_0|`. Cost: `turnover * roundtrip_bps / 2 / 10000`. Equity: `(1 + r_net).cumprod() * initial_capital`.
- All series share the same DatetimeIndex (weights' index minus the last row).

**Acceptance criteria.**
- [ ] `backtest_from_weights` is pure.
- [ ] **Zero-cost identity:** with `roundtrip_bps=0` and constant weights of 1.0, `equity_curve.iloc[-1] / initial_capital == (1 + spy_open.pct_change().dropna()).cumprod().iloc[-1]` within 1e-10.
- [ ] **Cost monotonicity:** increasing `roundtrip_bps` strictly decreases `equity_curve.iloc[-1]` for any non-zero-turnover strategy.
- [ ] **Linear cost scaling:** for a fixed weight series with non-zero turnover, `cost(roundtrip_bps=5).sum() == 0.5 * cost(roundtrip_bps=10).sum()` within 1e-12.
- [ ] **Turnover-zero implies cost-zero:** constant weights produce zero total costs regardless of bps.
- [ ] Index alignment: all output series share the same index.
- [ ] **No look-ahead:** forward-shifting `panel` changes results; backward-shifting does not.
- [ ] Determinism: bit-identical results across two subprocess calls.
- [ ] **Serialization round-trip:** `to_parquet` -> `from_parquet` round-trips losslessly: all series equal within float tolerance; all meta fields equal.
- [ ] Parquet file does not contain `meta` fields (meta lives in the sidecar JSON).
- [ ] Missing sidecar JSON causes `from_parquet` to raise with a clear message identifying the expected path.
- [ ] `pytest tests/test_strategy_backtest.py` >= 16 cases passing.

**Verification.**
```bash
pytest tests/test_strategy_backtest.py -v
python scripts/verify_phase.py --task B2
```


---

## Task B3: Evaluation module — metrics, three-way comparison, calibration

**Goal.** Compute the full metric panel; provide the canonical three-way comparison interface with JSON serialization; provide regime-conditional slicing with externally-provided labels; provide calibration utilities (raw + isotonic recalibration) for Phase E predictions.

**Outputs.**
- `src/spy_v2/evaluation.py`:

  **Metrics:**
  - `@dataclass(frozen=True) class MetricsPanel`: all metrics as scalar attributes plus `label`, `period_start`, `period_end`, `n_days`.
  - `def compute_metrics(result: BacktestResult) -> MetricsPanel`.
  - `def annualized_return(returns: pd.Series) -> float`.
  - `def annualized_vol(returns: pd.Series) -> float`.
  - `def sharpe(returns: pd.Series, rf: float = 0.0) -> float`.
  - `def sortino(returns: pd.Series, rf: float = 0.0) -> float` — uses `n` (not `n_negative`) in the denominator. Document the convention.
  - `def max_drawdown(equity: pd.Series) -> float` — **returns a negative number** (most negative peak-to-trough drawdown). Document explicitly.
  - `def calmar(returns: pd.Series, equity: pd.Series) -> float` — **`annualized_return / abs(max_drawdown)`**. Docstring states: "max_drawdown is returned as a negative number by `max_drawdown()`; Calmar uses `abs()` to ensure a positive ratio for a profitable strategy."
  - `def hit_rate(returns: pd.Series) -> float`.
  - `def exposure(weights: pd.Series, threshold: float = 1e-9) -> float`.
  - `def annualized_turnover(turnover: pd.Series) -> float`.
  - `def information_ratio(strategy: pd.Series, benchmark: pd.Series) -> float`.

  **Three-way comparison:**
  - `@dataclass(frozen=True) class ChallengerResult`:
    - `label: str`
    - `metrics: MetricsPanel`
    - `sharpe_ci: tuple[float, float, float]` — (point, low, high)
    - `sharpe_difference_ci: tuple[float, float, float, float]` — (point_diff, low, high, two-sided p)
    - `information_ratio: float`
    - `daily_return_correlation: float` — Pearson correlation of net daily returns with benchmark
  - `@dataclass(frozen=True) class StrategyComparison`:
    - `benchmark_label: str`
    - `benchmark_metrics: MetricsPanel`
    - `benchmark_sharpe_ci: tuple[float, float, float]`
    - `challengers: list[ChallengerResult]`
    - `bootstrap_meta: dict` — block length, n_resamples, seed
    - Method `to_json(self, path: Path) -> None` — single JSON document with all dataclass fields. Each `ChallengerResult` flattened to scalar metrics + CI tuples. Each `MetricsPanel` serialized to scalar fields only. Pretty-printed with `indent=2`. No `pd.Series` or `BacktestResult` references in the JSON.
    - Classmethod `from_json(cls, path: Path) -> StrategyComparison`.
  - `def compare_against_benchmark(benchmark: BacktestResult, challengers: list[BacktestResult], *, expected_block_length: int = 10, n_resamples: int = 10_000, alpha: float = 0.05, seed: int = 0) -> StrategyComparison`. Internally calls `bootstrap_sharpe_ci` and `bootstrap_sharpe_difference_ci`. Validates index equality across inputs.

  **Regime slicing:**
  - `def metrics_by_regime(result: BacktestResult, regimes: pd.DataFrame, regime_col: str, min_days: int = 60) -> dict[str, MetricsPanel]` — externally-provided labels.
  - `def _placeholder_regimes(panel: pd.DataFrame) -> pd.DataFrame` — sentinel single-bucket. Docstring contains literal "Phase B placeholder" and references `features/regimes.py`.

  **Calibration utilities:**
  - `def reliability_curve(y_true: pd.Series, y_prob: pd.Series, n_bins: int = 10, strategy: Literal["uniform", "quantile"] = "uniform") -> pd.DataFrame` — columns `bin_lower`, `bin_upper`, `n_samples`, `mean_predicted`, `fraction_positive`. Empty bins dropped.
  - `def brier_score(y_true: pd.Series, y_prob: pd.Series) -> float`.
  - `def expected_calibration_error(y_true: pd.Series, y_prob: pd.Series, n_bins: int = 10, strategy: Literal["uniform", "quantile"] = "uniform") -> float`.
  - `def isotonic_recalibrate(y_prob_train: pd.Series, y_true_train: pd.Series, y_prob_test: pd.Series) -> pd.Series`:
    - Fits a monotonic mapping `P(y_true=1 | y_prob_train)` using PAV via `sklearn.isotonic.IsotonicRegression` with `out_of_bounds='clip'`, `y_min=0.0`, `y_max=1.0`.
    - Applies to `y_prob_test`. Output indexed identically to `y_prob_test`.

- `tests/test_evaluation.py`.

**Implementation notes.**
- Metrics with degenerate inputs return `nan` rather than raising. Document per function.
- `max_drawdown`: `running_max = equity.cummax(); dd = equity / running_max - 1; return dd.min()`. Negative number.
- `compare_against_benchmark` does not compute regime labels.
- Calibration utilities accept `pd.Series` indexed by date or by integer. They drop NaN pairs. They raise on `y_prob` outside `[0, 1]` and on `y_true` outside `{0, 1}`.

**Acceptance criteria.**

*Metrics:*
- [ ] `compute_metrics` returns `MetricsPanel` for any non-trivial `BacktestResult`.
- [ ] **Sanity:** constant-positive-return -> large positive Sharpe, zero max_drawdown.
- [ ] **Sanity:** constant-negative-return -> large negative Sharpe, large negative max_drawdown.
- [ ] **Sortino:** finite; positively correlated with Sharpe across a battery of 10+ random return series (Spearman correlation > 0.8); Sortino ~= Sharpe within 5% tolerance for symmetric Gaussian returns (zero skew); Sortino > Sharpe for positively skewed returns; Sortino < Sharpe for negatively skewed returns.
- [ ] **Calmar sign:** for a profitable strategy with non-zero drawdown, `calmar > 0`. For a losing strategy with non-zero drawdown, `calmar < 0`. Docstring contains the literal phrase "max_drawdown is returned as a negative number".
- [ ] **Sanity:** `hit_rate(constant_positive) == 1.0`; `hit_rate(constant_negative) == 0.0`.

*Three-way comparison:*
- [ ] `compare_against_benchmark` returns a `StrategyComparison` with one `ChallengerResult` per input challenger.
- [ ] Benchmark Sharpe CI matches independent call to `bootstrap_sharpe_ci`.
- [ ] Challenger Sharpe-difference CI matches independent call to `bootstrap_sharpe_difference_ci`.
- [ ] **Index mismatch raises:** challenger with different date index produces `ValueError` with the offending label in the message.
- [ ] **Same-strategy-as-challenger sanity:** passing the benchmark as its own challenger produces `sharpe_difference_ci ~= (0, <=0, >=0, ~1)`, `daily_return_correlation ~= 1.0`.
- [ ] Daily-return correlation is computed on net returns and is finite.
- [ ] `StrategyComparison.to_json` -> `from_json` round-trips losslessly.
- [ ] Output JSON is human-readable (pretty-printed, indent=2).
- [ ] No `pd.Series` or `BacktestResult` references in the JSON.

*Regime slicing:*
- [ ] `metrics_by_regime` correctly slices a synthetic regime DataFrame with multiple buckets.
- [ ] `metrics_by_regime` skips buckets with < `min_days` and logs a warning.
- [ ] `metrics_by_regime` raises `KeyError` (clear message) if `regime_col` is absent.
- [ ] `metrics_by_regime` raises on index mismatch.
- [ ] `_placeholder_regimes(panel)` returns a DataFrame with single column `regime_all`, values all `"all"`.
- [ ] `metrics_by_regime(result, _placeholder_regimes(panel), "regime_all")` returns `{"all": MetricsPanel(...)}` equal to `compute_metrics(result)` within tolerance.
- [ ] `_placeholder_regimes` docstring contains "Phase B placeholder" and references `features/regimes.py`.

*Calibration:*
- [ ] `reliability_curve` returns a DataFrame with the specified columns.
- [ ] **Perfectly calibrated input:** when `y_prob` matches the empirical positive rate per bin, `mean_predicted ~= fraction_positive` per bin.
- [ ] `brier_score` for all-correct predictions returns 0.
- [ ] `brier_score` for all-wrong predictions returns 1.
- [ ] `expected_calibration_error` for perfectly calibrated input is near zero (< 0.05 on 1000 synthetic samples).
- [ ] All calibration utilities raise `ValueError` on out-of-range inputs.
- [ ] `isotonic_recalibrate`: output indexed identically to `y_prob_test`.
- [ ] `isotonic_recalibrate`: output values in `[0, 1]`.
- [ ] `isotonic_recalibrate`: output is monotonic in input (sorting input ascending -> non-decreasing output).
- [ ] `isotonic_recalibrate`: Brier score on the training fold satisfies `brier_after <= brier_before + 1e-6`. Non-strict inequality with tolerance; equality is a valid outcome on already-well-calibrated inputs.
- [ ] `isotonic_recalibrate`: raises `ValueError` on out-of-range inputs.
- [ ] `isotonic_recalibrate`: drops NaN pairs in train data before fitting; raises if train data is empty after NaN drop.

- [ ] `pytest tests/test_evaluation.py` >= 30 cases passing.

**Verification.**
```bash
pytest tests/test_evaluation.py -v
python scripts/verify_phase.py --task B3
```


---

## Task B4: Null models

**Goal.** Three operational null-model signal generators (used in B7) plus the turnover-matched random capability (built and unit-tested here, exercised in Phase E).

**Outputs.**
- `src/spy_v2/nulls.py`:
  - `def null_buy_and_hold(panel: pd.DataFrame) -> pd.Series` — `pd.Series(1.0, index=panel.index)`.
  - `def null_vol_targeted_buy_and_hold(panel: pd.DataFrame, strat_cfg: StrategyConfig) -> pd.Series` — `pd.Series(1.0, index=panel.index)`.
  - `def null_persistence(panel: pd.DataFrame, *, lookback_days: int = 5) -> pd.Series` — `signal_t = 1 if panel["spy_close"].pct_change(lookback_days).shift(1) > 0 else 0`.
  - `def null_turnover_matched_random(weights_to_match: pd.Series, n_paths: int = 1000, seed: int = 0) -> list[pd.Series]` — empirical 2x2 transition matrix simulation. Built and unit-tested in Phase B; exercised against the ML model in Phase E.
- `tests/test_nulls.py`.

**Implementation notes.**
- `null_persistence` uses adjusted close trailing returns with `.shift(1)`.
- `null_turnover_matched_random`:
  - Binarize input to `{0, 1}` (treat > 0.01 as 1).
  - Compute empirical 2x2 transition matrix.
  - Simulate `n_paths` paths from a random initial state drawn from the marginal.
  - Use `np.random.default_rng(seed + path_index)` for reproducibility.
- Docstring of `null_turnover_matched_random` contains the literal phrase "Phase E consumes it".

**Acceptance criteria.**
- [ ] `null_buy_and_hold` returns an all-1.0 series aligned to panel index.
- [ ] `null_persistence` has no NaN after the first `lookback_days + 1` rows.
- [ ] `null_persistence` future-invariance: perturbing panel rows at index > t leaves `signal[:t+1]` unchanged.
- [ ] `null_turnover_matched_random` with `n_paths=100` returns 100 series of the requested length.
- [ ] **Turnover-match property:** average daily transition rate across 100 paths is within +/- 10% of the input's empirical transition rate.
- [ ] **Seed determinism:** same seed -> bit-identical path lists.
- [ ] No path produces all-zero or all-one signals unless the input was degenerate.
- [ ] `null_turnover_matched_random` docstring contains the literal phrase "Phase E consumes it".
- [ ] `pytest tests/test_nulls.py` >= 10 cases passing.

**Verification.**
```bash
pytest tests/test_nulls.py -v
python scripts/verify_phase.py --task B4
```

---

## Task B5: Block bootstrap

**Goal.** Stationary block bootstrap for CIs on Sharpe and Sharpe differences.

**Outputs.**
- `src/spy_v2/bootstrap.py`:
  - `def stationary_block_resample(series: pd.Series, expected_block_length: int, n_resamples: int, seed: int = 0) -> np.ndarray` — shape `(n_resamples, len(series))`.
  - `def bootstrap_sharpe_ci(returns, alpha=0.05, expected_block_length=10, n_resamples=10_000, seed=0) -> tuple[float, float, float]`.
  - `def bootstrap_sharpe_difference_ci(strategy_returns, benchmark_returns, alpha=0.05, expected_block_length=10, n_resamples=10_000, seed=0) -> tuple[float, float, float, float]` — **jointly resampled** (same block indices) to preserve contemporaneous correlation.
- `tests/test_bootstrap.py`.

**Implementation notes.**
- Stationary block bootstrap (Politis & Romano 1994): block lengths drawn from a geometric distribution with mean `expected_block_length`. Starting positions uniform with wraparound.
- Vectorized indexing: pre-compute `(n_resamples, n_obs)` index matrix; index in one shot. No Python loops over resamples.
- Two-sided p-value: `2 * min(P(diff <= 0), P(diff >= 0))`.
- For difference CI: align via `pd.concat` + `dropna`, then resample with shared indices.
- Performance: target < 5 seconds on a typical laptop. Test acceptance threshold of < 10 seconds allows headroom for CI runner variance.

**Acceptance criteria.**
- [ ] `stationary_block_resample` returns the requested shape.
- [ ] Resampled mean converges to original mean (`n_resamples=100_000`, within 1%).
- [ ] **Determinism:** same seed -> bit-identical resample matrix.
- [ ] **CI coverage:** for i.i.d. normal returns with known Sharpe, 95% CI contains true value >= 90% of the time across 200 simulated draws.
- [ ] **Symmetric CI:** for a fixture of 1000 i.i.d. N(0.0005, 0.01) returns over 10,000 resamples, `|CI_midpoint - Sharpe_point_estimate| < 0.05`. N(0.0005, 0.01) gives annualized Sharpe ~= 0.79; the non-zero mean makes the symmetry test well-defined.
- [ ] `bootstrap_sharpe_difference_ci` for identical series returns `(0.0, ci_low <= 0, ci_high >= 0, p ~= 1)`.
- [ ] **Joint resampling correctness:** for perfectly anti-correlated series, the difference CI is much wider than the independent-resampling difference CI; for independent series, the two are similar.
- [ ] Performance: 10k resamples on 1250 obs < 10 seconds.
- [ ] `pytest tests/test_bootstrap.py` >= 11 cases passing.

**Verification.**
```bash
pytest tests/test_bootstrap.py -v
python scripts/verify_phase.py --task B5
```

---

## Task B6: Reporting skeleton

**Goal.** Render a `BacktestResult` (or list) into a markdown report with plots. Includes reliability-diagram rendering and comparison-context callout for Phase E consumption.

**Outputs.**
- Dependencies: `matplotlib` and `scikit-learn` are now core dependencies in `pyproject.toml` (promoted from Phase A's `modeling` extras). README's "Dependency changes by phase" section records the promotion:
  ```
  Phase B -> core deps gain: matplotlib, scikit-learn.
  Phase B -> modeling extras unchanged: lightgbm, transformers, praw, ...
  ```
  Pin `scikit-learn>=1.4,<1.5` for isotonic-regression determinism across re-runs.

- `src/spy_v2/reporting.py`:
  - `def render_equity_curves(results, output_path, title="Equity curves") -> Path` — log-scale y-axis.
  - `def render_drawdown_curves(results, output_path) -> Path`.
  - `def render_rolling_sharpe(results, output_path, window=252) -> Path`.
  - `def render_metrics_table(metrics: list[MetricsPanel]) -> str` — markdown.
  - `def render_comparison_table(comparison: StrategyComparison) -> str` — markdown table of challengers with Sharpe diff, CI, p-value, IR, correlation.
  - `def render_regime_table(by_regime: dict[str, dict[str, MetricsPanel]]) -> str` — handles sentinel regimes with explicit annotation.
  - `def render_cost_sensitivity_table(cost_sweep_results) -> str` — markdown.
  - `def render_reliability_diagram(predictions: dict[str, tuple[pd.Series, pd.Series]], output_path: Path, n_bins: int = 10) -> Path` — figsize (8, 8), square. Diagonal dashed gray reference. One line per model with markers at bin centers.
  - `def render_report(report_inputs: ReportInputs, output_dir: Path, report_name: str) -> Path`.
  - `@dataclass class ReportInputs`:
    - `title: str`
    - `period: tuple[date, date]`
    - `results: list[BacktestResult]`
    - `metrics: list[MetricsPanel]`
    - `comparison: StrategyComparison | None`
    - `comparison_note: str | None = None` — rendered as a markdown blockquote immediately above the comparison table.
    - `by_regime: dict[str, dict[str, MetricsPanel]] | None`
    - `cost_sweep: list[BacktestResult] | None`
    - `calibration: dict[str, tuple[pd.Series, pd.Series]] | None`
    - `notes: str | None`
- `tests/test_reporting.py`.

**Implementation notes.**
- `matplotlib` directly. Sober styling. PNG < 200KB, DPI 100, figsize (10, 5) for time series, (8, 8) for reliability.
- Markdown report sections in order:
  1. Title + period + run hash.
  2. Headline result block. Phase B: "Headline ML strategy not yet built; this section will be populated in Phase F." Vol-targeted BH Sharpe with CI still reported in section 5.
  3. Equity curves (figure).
  4. Drawdown curves (figure).
  5. Metrics table.
  6. **Comparison block.** If `comparison_note` provided, render it first as a markdown blockquote (`> ...`). Then render `render_comparison_table(comparison)`.
  7. Cost sensitivity (table, if provided).
  8. Regime-conditional metrics (table, if provided). Sentinel regimes render with annotation.
  9. Rolling Sharpe (figure).
  10. Calibration diagrams (if `calibration` provided). Phase B: omitted with one-line note "Calibration diagrams require model predictions; populated in Phase E."
  11. Notes (free text).
- All figures referenced via relative paths.
- Report must not reference the holdout.

**Acceptance criteria.**
- [ ] `render_report` produces a markdown file plus 3 PNGs (equity, drawdown, rolling Sharpe) at minimum.
- [ ] When `calibration` provided: also produces a reliability-diagram PNG.
- [ ] All 11 sections present (skip cleanly when inputs are None).
- [ ] Section 6 (comparison block) renders correctly given a `StrategyComparison` with two challengers.
- [ ] **Comparison-note rendering:** when `comparison_note` provided, rendered markdown contains the note verbatim as a blockquote immediately above the comparison table. When `None`, no blockquote appears.
- [ ] Section 10 (calibration) renders correctly when given synthetic perfectly-calibrated predictions for two synthetic "models".
- [ ] All referenced plot files exist on disk.
- [ ] All PNGs < 200KB.
- [ ] Markdown is valid (parseable by `markdown` library).
- [ ] Sentinel regime rendering: when `by_regime` contains only the sentinel "all" bucket, the table renders with placeholder annotation.
- [ ] **No holdout access:** access log unchanged before/after rendering.
- [ ] `pytest tests/test_reporting.py` >= 11 cases passing.

**Verification.**
```bash
pytest tests/test_reporting.py -v
python scripts/verify_phase.py --task B6
```


---

## Task B7: End-to-end integration — three-null benchmarks report

**Goal.** Run the full Phase B pipeline end-to-end on the trainable period using `StrategyComparison` as the comparison anchor. Produce a real, framed Phase B artifact with structured serialization.

**Inputs.** Tasks B1–B6 complete.

**Outputs.**
- `scripts/run_null_benchmarks.py` — CLI.
- `reports/null_benchmarks_<run_hash>.md` + PNGs.
- Structured artifact directory `data/results/null_benchmarks_<run_hash>/`:

```
data/results/null_benchmarks_<run_hash>/
├── manifest.json                     # lists every artifact + its sha256
├── results/
│   ├── buy_and_hold.parquet
│   ├── buy_and_hold.meta.json
│   ├── vol_target_BH.parquet
│   ├── vol_target_BH.meta.json
│   ├── persistence_5d.parquet
│   └── persistence_5d.meta.json
├── comparison.json                   # StrategyComparison.to_json output
├── cost_sweep/
│   ├── vol_target_BH_bps0.parquet
│   ├── vol_target_BH_bps0.meta.json
│   ├── vol_target_BH_bps5.parquet
│   ├── vol_target_BH_bps5.meta.json
│   ├── vol_target_BH_bps10.parquet
│   ├── vol_target_BH_bps10.meta.json
│   ├── vol_target_BH_bps25.parquet
│   └── vol_target_BH_bps25.meta.json
└── regime_metrics.json               # dict[regime_label, MetricsPanel scalar fields]
```

**Pipeline.**
1. Load clean panel (trainable window only).
2. Generate three signals: `null_buy_and_hold`, `null_vol_targeted_buy_and_hold`, `null_persistence`.
3. Backtest each:
   - Unleveraged BH: `backtest_from_weights(null_buy_and_hold(panel), panel, BacktestConfig(roundtrip_bps=0), label="buy_and_hold")`.
   - Vol-targeted BH: `backtest(null_vol_targeted_buy_and_hold(panel, strat_cfg), panel, strat_cfg, bt_cfg, label="vol_target_BH")`.
   - Persistence: `backtest(null_persistence(panel), panel, strat_cfg, bt_cfg, label="persistence_5d")`.
4. Build `StrategyComparison` via `compare_against_benchmark(benchmark=vol_target_BH_result, challengers=[buy_and_hold_result, persistence_result])`.
5. Cost sweep on vol-targeted BH at `bps in {0, 5, 10, 25}`.
6. Regime analysis on vol-targeted BH via `_placeholder_regimes(panel)` (single-bucket sentinel).
7. **Calibration: omitted** (no predictions yet). Report shows the "populated in Phase E" note.
8. Build `ReportInputs` with `comparison_note` populated (text below).
9. Render report.
10. Write artifacts to `data/results/null_benchmarks_<run_hash>/` per the directory layout. Generate `manifest.json` last, listing every file with its sha256.
11. Notes section explicitly defers turnover-matched random and calibration to Phase E.

**`comparison_note` text (locked, included verbatim in the report):**

> **Comparison context.** The benchmark slot in this table is vol-targeted buy-and-hold SPY, which is the eventual headline benchmark for the project. In Phase B (this report), no ML strategy exists yet, so the challengers are simpler nulls. A negative Sharpe-difference for unleveraged buy-and-hold versus vol-targeted buy-and-hold is the expected pattern — it indicates that vol targeting improves risk-adjusted performance over raw buy-and-hold over the trainable period. In the Phase F final report, the ML strategy will appear as a challenger to vol-targeted BH; the comparison structure (benchmark slot + challengers list) is identical.

**Acceptance criteria.**
- [ ] `run_null_benchmarks.py` completes in < 5 minutes.
- [ ] Report file exists at `reports/null_benchmarks_<run_hash>.md`.
- [ ] Report period ends <= `holdout_start - 1 day`.
- [ ] All three nulls appear in the equity curve plot.
- [ ] Comparison table contains two challengers (unleveraged BH, persistence) with Sharpe diff, CI, p-value, IR, correlation.
- [ ] **Comparison-note rendered:** section 6 contains the locked `comparison_note` verbatim, as a blockquote, immediately above the comparison table.
- [ ] Vol-targeted BH appears in the cost sensitivity table at 4 cost levels.
- [ ] Regime-conditional table renders the single sentinel bucket with annotation.
- [ ] Bootstrap CIs reported for each null's Sharpe.
- [ ] Section 10 (calibration) shows the "populated in Phase E" note.
- [ ] Report's Notes section contains:
  - Literal sentence deferring turnover-matched random to Phase E.
  - Literal sentence deferring calibration to Phase E.
- [ ] `data/results/holdout_access.log` unchanged.
- [ ] **Sanity 1:** vol-targeted BH Sharpe finite and in `[-2, 4]`.
- [ ] **Sanity 2:** vol-targeted BH realized annual vol in `[0.10, 0.20]`.
- [ ] **Sanity 3:** vol-targeted BH realized vol is meaningfully lower than unleveraged BH realized vol.
- [ ] **Sanity 4:** persistence vs vol-targeted BH Sharpe-difference CI overlaps zero.
- [ ] Output directory structure matches the layout above exactly.
- [ ] `manifest.json` lists every artifact with sha256 hash; verifier confirms hashes match files on disk.
- [ ] **Manifest completeness:** verifier walks `data/results/null_benchmarks_<run_hash>/` recursively, builds the set of all files present (excluding `manifest.json`), and confirms it equals exactly the set listed in `manifest.json`. Any file on disk not in the manifest, or any manifest entry pointing to a non-existent file, fails the check with a diagnostic listing offending paths in both directions.
- [ ] All `.parquet` files load via `BacktestResult.from_parquet` without error.
- [ ] `comparison.json` loads via `StrategyComparison.from_json` without error.
- [ ] `regime_metrics.json` is valid JSON and contains the sentinel "all" key in Phase B.

**Verification.**
```bash
python scripts/run_null_benchmarks.py
python scripts/verify_phase.py --task B7
```

---

## Task B8: Phase B verification script

**Goal.** `--phase B` runs all B1–B7 criteria and produces `reports/phase_b_report.md`.

**Outputs.**
- Updated `scripts/verify_phase.py`:
  - Runs all B1–B7 acceptance criteria.
  - Produces `reports/phase_b_report.md` with:
    - Run hash, dependency versions, matplotlib version, scikit-learn version explicitly recorded.
    - Each task's checklist.
    - Static checks: `matplotlib` and `scikit-learn` in core deps, `bootstrap.py` and `nulls.py` exist, `models.py`/`features.py`/`targets.py` still raise `NotImplementedError`, `evaluation.py` does not define quantile-based regime label functions.
    - **Cross-phase contract checks:**
      - `evaluation._placeholder_regimes` docstring contains "Phase B placeholder" and references `features/regimes.py`.
      - `nulls.null_turnover_matched_random` docstring contains "Phase E consumes it".
      - `StrategyComparison` and `compare_against_benchmark` exist in `evaluation.py`.
      - Calibration utilities (`reliability_curve`, `brier_score`, `expected_calibration_error`, `isotonic_recalibrate`) exist in `evaluation.py`.
      - `render_reliability_diagram` exists in `reporting.py`.
      - `ReportInputs` has a `comparison_note` field.
      - `BacktestResult.to_parquet` and `from_parquet` methods exist.
      - `StrategyComparison.to_json` and `from_json` methods exist.
      - Null benchmarks report contains the locked `comparison_note` text verbatim.
      - Null benchmarks report's Notes section contains deferral statements for turnover-matched random and calibration.
    - Quantitative sanity snapshot from B7: Sharpe of all three nulls, realized vol of vol-targeted BH, max DD of unleveraged BH, annualized turnover of each, Sharpe-difference CIs for persistence and unleveraged BH vs vol-targeted BH.
    - Confirmation that `data/results/holdout_access.log` is unchanged.
    - Manual review questions.

**Manual review questions (Phase B):**
1. Does vol-targeted BH realized vol land near 0.15?
2. Does vol-targeted BH have meaningfully lower realized vol than unleveraged BH?
3. Does vol-targeted BH beat unleveraged BH on Sharpe over the trainable period? If the answer is no, write 2–3 sentences explaining the most likely cause (cold-start drag, exposure profile, period composition, or genuine non-improvement). If the Sharpe-difference is positive but trivially small (e.g., `|diff| < 0.05` with the 95% CI firmly containing zero), soften the `comparison_note` framing in the report before circulating.
4. Is the Sharpe-difference CI for persistence vs vol-targeted BH wide enough to overlap zero?
5. Is the cost sensitivity for vol-targeted BH modest at 25 bps?
6. Confirm: turnover-matched random was not exercised in Phase B and the report says so.
7. Confirm: calibration diagram was not exercised in Phase B and the report says so.
8. Confirm: regime breakdown is the sentinel placeholder and the report annotates it.
9. Confirm: `comparison_note` is rendered in section 6 of the null benchmarks report.
10. Any modules dirty in git?

**Acceptance criteria.**
- [ ] `python scripts/verify_phase.py --phase B` completes in < 90 seconds.
- [ ] Exits 0 on a clean build.
- [ ] Exits non-zero with failing task ID and reason on any failure.
- [ ] `reports/phase_b_report.md` regenerated with timestamp.
- [ ] Verifier never invokes `load_final_holdout_panel()`.

**Verification.**
```bash
python scripts/verify_phase.py --phase B
```

---

## Phase B exit checklist

- [ ] All 8 tasks' verification commands pass.
- [ ] `reports/phase_b_report.md` reviewed; manual-review questions answered in writing.
- [ ] `reports/null_benchmarks_<run_hash>.md` reviewed and committed.
- [ ] You can describe in writing, without code:
  - How vol targeting works (including why no `.shift()` on the EWMA).
  - How costs are charged.
  - What the three exercised nulls are.
  - Why turnover-matched random and calibration are deferred to Phase E.
  - What the `StrategyComparison` represents and what the `comparison_note` is communicating.
  - What the headline metric is.
- [ ] No modules dirty in git at phase-boundary commit.
- [ ] `data/results/holdout_access.log` still has zero records.
- [ ] `state/audit.jsonl` contains a `run_start` / `run_end` pair for the null benchmarks run.

---

## What Phase B explicitly does *not* deliver

- No real model. Phase E.
- No model features. Phase C.
- No model targets. Phase C.
- No leakage harness content (skeleton already in Phase A). Phase C.
- No real regime label definitions (placeholder only). Phase C.
- No turnover-matched random benchmark *exercise* (capability built, unit-tested only). Phase E.
- No calibration analysis *exercise* (utilities built, unit-tested only). Phase E.
- No sentiment. Phase D.
- No threshold tuning. Phase E.
- No final holdout consumption. Phase F.
- No sensitivity sweep over (vol_target, max_leverage, halflife). Phase F.

---

## Cross-phase notes

**For Phase C (features + regimes):**

1. `src/spy_v2/features/regimes.py` must export:
   ```python
   def compute_regimes(panel: pd.DataFrame, regime_spec: dict) -> pd.DataFrame
   ```
   Returns a DataFrame indexed identically to `panel` with one column per regime in `regime_spec`. Phase B's `metrics_by_regime` consumes this directly.

2. **Expanding-window quantiles are mandatory.** For VIX terciles specifically, the threshold at date *t* is computed from VIX values in `[window_start, t]`. Full-sample quantiles forbidden. Apply Phase B's future-invariance test pattern to every regime-label function.

3. Phase B's `_placeholder_regimes` is replaced, not extended. Delete it or move it to a `tests/` fixture.

**For Phase E (modeling):**

1. **Strategy interface:** models produce `pd.Series` of `p(up) in [0, 1]`; `signal_to_weight` converts to weights; `backtest` runs the full pipeline. Threshold tuning sets `strat_cfg.signal_threshold` inside training folds using Phase B's `backtest` as the cost-aware objective.

2. **Turnover-matched random as percentile, not just median:** when running the ML model's weights through `null_turnover_matched_random`, the headline metric for the random null is the model's Sharpe **percentile** within the random-path Sharpe distribution (e.g., "model's Sharpe is at the 87th percentile of random paths"). Compute the empirical CDF of random-path Sharpes and place the model's Sharpe on it.

3. **Calibration diagram:** call `render_reliability_diagram` with `{model_label: (y_true, y_prob)}`. Report Brier score and ECE alongside.

4. `StrategyComparison`: use `compare_against_benchmark(benchmark=vol_target_BH, challengers=[ml_strategy, persistence, turnover_matched_random_median_path])` for the headline Phase E result.

5. **`comparison_note` in Phase E and F:** update the note text to reflect that the ML strategy now occupies the headline challenger position. Lock the Phase F text in the Phase F task doc.

6. **Raw-vs-isotonic-recalibrated ablation.** Phase E uses `isotonic_recalibrate` (built in Phase B) for the raw-vs-recalibrated ablation cell. Downstream wiring — how calibrated probabilities flow through threshold tuning and into `StrategyComparison` — is Phase E's call and gets locked in the Phase E task doc, not pre-committed here.

**For Phase F (final report):**

- Plug Phase E's `StrategyComparison` into Phase B's report skeleton.
- Run one additional pass on the final holdout (look-once enforced).
- Wire in Phase C's real regime labels (replacing `_placeholder_regimes`).
- Exercise turnover-matched random against the ML model and report the percentile.
- Render reliability diagram for the ML model.
- Update `comparison_note` to the Phase F framing.
- Write the narrative.
