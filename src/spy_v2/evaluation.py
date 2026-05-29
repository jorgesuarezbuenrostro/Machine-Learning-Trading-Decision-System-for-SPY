"""B3: evaluation module — metrics, StrategyComparison, calibration utilities.

Real regime label functions live in src/spy_v2/features/regimes.py (Phase C).
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from spy_v2.strategy import BacktestResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Scalar metric helpers
# ---------------------------------------------------------------------------

_TRADING_DAYS = 252


def annualized_return(returns: pd.Series) -> float:
    """Geometric annualized return. Returns nan for empty input."""
    if returns.empty:
        return float("nan")
    return float((1 + returns).prod() ** (_TRADING_DAYS / len(returns)) - 1)


def annualized_vol(returns: pd.Series) -> float:
    """Annualized std of daily returns. Returns nan for empty or single-element input."""
    if len(returns) < 2:
        return float("nan")
    return float(returns.std() * math.sqrt(_TRADING_DAYS))


def sharpe(returns: pd.Series, rf: float = 0.0) -> float:
    """Annualized Sharpe ratio with risk-free rate rf (default 0). Returns nan if vol = 0."""
    excess = returns - rf / _TRADING_DAYS
    vol = annualized_vol(excess)
    if vol == 0.0 or math.isnan(vol):
        return float("nan")
    return float(annualized_return(excess) / vol)


def sortino(returns: pd.Series, rf: float = 0.0) -> float:
    """Annualized Sortino ratio.

    Denominator uses n (all days) rather than n_negative, so the ratio is on the
    same scale as Sharpe and approaches Sharpe for symmetric Gaussian returns.
    Returns nan if downside vol is 0.
    """
    excess = returns - rf / _TRADING_DAYS
    downside = excess.clip(upper=0.0)
    downside_vol = float(np.sqrt((downside**2).mean()) * math.sqrt(_TRADING_DAYS))
    if downside_vol == 0.0:
        return float("nan")
    return float(annualized_return(excess) / downside_vol)


def max_drawdown(equity: pd.Series) -> float:
    """Peak-to-trough drawdown as a negative number.

    Returns 0 for a monotonically non-decreasing equity curve.
    """
    running_max = equity.cummax()
    dd = equity / running_max - 1
    return float(dd.min())


def calmar(returns: pd.Series, equity: pd.Series) -> float:
    """Annualized return divided by absolute max drawdown.

    max_drawdown is returned as a negative number by `max_drawdown()`; Calmar uses
    `abs()` to ensure a positive ratio for a profitable strategy.
    """
    dd = max_drawdown(equity)
    if dd == 0.0:
        return float("nan")
    return float(annualized_return(returns) / abs(dd))


def hit_rate(returns: pd.Series) -> float:
    """Fraction of days with return > 0."""
    if returns.empty:
        return float("nan")
    return float((returns > 0).mean())


def exposure(weights: pd.Series, threshold: float = 1e-9) -> float:
    """Fraction of days with |weight| > threshold."""
    if weights.empty:
        return float("nan")
    return float((weights.abs() > threshold).mean())


def annualized_turnover(turnover: pd.Series) -> float:
    """Mean daily turnover × 252."""
    if turnover.empty:
        return float("nan")
    return float(turnover.mean() * _TRADING_DAYS)


def information_ratio(strategy: pd.Series, benchmark: pd.Series) -> float:
    """Annualized IR: annualized mean of (strategy - benchmark) / tracking error."""
    diff = strategy - benchmark
    te = annualized_vol(diff)
    if te == 0.0 or math.isnan(te):
        return float("nan")
    return float(annualized_return(diff) / te)


# ---------------------------------------------------------------------------
# MetricsPanel
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MetricsPanel:
    """All scalar performance metrics for a single backtest."""

    label: str
    period_start: str
    period_end: str
    n_days: int
    ann_return: float
    ann_vol: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    hit_rate: float
    exposure: float
    ann_turnover: float


def compute_metrics(result: BacktestResult) -> MetricsPanel:
    """Compute the full metric panel from a BacktestResult."""
    r = result.net_returns
    eq = result.equity_curve
    to = result.turnover
    w = result.weights
    return MetricsPanel(
        label=result.meta.get("label", ""),
        period_start=result.meta.get("period_start", ""),
        period_end=result.meta.get("period_end", ""),
        n_days=len(r),
        ann_return=annualized_return(r),
        ann_vol=annualized_vol(r),
        sharpe=sharpe(r),
        sortino=sortino(r),
        max_drawdown=max_drawdown(eq),
        calmar=calmar(r, eq),
        hit_rate=hit_rate(r),
        exposure=exposure(w),
        ann_turnover=annualized_turnover(to),
    )


# ---------------------------------------------------------------------------
# Three-way comparison
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChallengerResult:
    """Metrics and CIs for one challenger vs a benchmark."""

    label: str
    metrics: MetricsPanel
    sharpe_ci: tuple[float, float, float]
    sharpe_difference_ci: tuple[float, float, float, float]
    information_ratio: float
    daily_return_correlation: float


@dataclass(frozen=True)
class StrategyComparison:
    """Three-way comparison: one benchmark vs N challengers."""

    benchmark_label: str
    benchmark_metrics: MetricsPanel
    benchmark_sharpe_ci: tuple[float, float, float]
    challengers: list[ChallengerResult]
    bootstrap_meta: dict[str, Any]

    def to_json(self, path: Path) -> None:
        """Serialize to a single pretty-printed JSON document."""
        path = Path(path)

        def _mp(m: MetricsPanel) -> dict:
            return asdict(m)

        def _cr(c: ChallengerResult) -> dict:
            return {
                "label": c.label,
                "metrics": _mp(c.metrics),
                "sharpe_ci": list(c.sharpe_ci),
                "sharpe_difference_ci": list(c.sharpe_difference_ci),
                "information_ratio": c.information_ratio,
                "daily_return_correlation": c.daily_return_correlation,
            }

        doc = {
            "benchmark_label": self.benchmark_label,
            "benchmark_metrics": _mp(self.benchmark_metrics),
            "benchmark_sharpe_ci": list(self.benchmark_sharpe_ci),
            "challengers": [_cr(c) for c in self.challengers],
            "bootstrap_meta": self.bootstrap_meta,
        }
        path.write_text(json.dumps(doc, indent=2, default=str), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> StrategyComparison:
        """Load from JSON document produced by ``to_json``."""
        doc = json.loads(Path(path).read_text(encoding="utf-8"))

        def _mp(d: dict) -> MetricsPanel:
            return MetricsPanel(**d)

        def _cr(d: dict) -> ChallengerResult:
            return ChallengerResult(
                label=d["label"],
                metrics=_mp(d["metrics"]),
                sharpe_ci=tuple(d["sharpe_ci"]),
                sharpe_difference_ci=tuple(d["sharpe_difference_ci"]),
                information_ratio=d["information_ratio"],
                daily_return_correlation=d["daily_return_correlation"],
            )

        return cls(
            benchmark_label=doc["benchmark_label"],
            benchmark_metrics=_mp(doc["benchmark_metrics"]),
            benchmark_sharpe_ci=tuple(doc["benchmark_sharpe_ci"]),
            challengers=[_cr(c) for c in doc["challengers"]],
            bootstrap_meta=doc["bootstrap_meta"],
        )


def compare_against_benchmark(
    benchmark: BacktestResult,
    challengers: list[BacktestResult],
    *,
    expected_block_length: int = 10,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> StrategyComparison:
    """Build a StrategyComparison for one benchmark vs N challengers.

    Parameters
    ----------
    benchmark:
        The reference strategy (vol-targeted BH in Phase B).
    challengers:
        List of strategies to compare against the benchmark.
    expected_block_length:
        Politis-Romano expected block length.
    n_resamples:
        Bootstrap resamples.
    alpha:
        Two-sided significance level.
    seed:
        Bootstrap seed.

    Raises
    ------
    ValueError
        If any challenger has a different date index than the benchmark.
    """
    from spy_v2.bootstrap import bootstrap_sharpe_ci, bootstrap_sharpe_difference_ci

    bm_r = benchmark.net_returns
    for ch in challengers:
        if not bm_r.index.equals(ch.net_returns.index):
            raise ValueError(
                f"Index mismatch for challenger '{ch.meta.get('label', '?')}': "
                "challenger index does not match benchmark index."
            )

    bm_sharpe_ci = bootstrap_sharpe_ci(
        bm_r,
        alpha=alpha,
        expected_block_length=expected_block_length,
        n_resamples=n_resamples,
        seed=seed,
    )
    bm_metrics = compute_metrics(benchmark)

    challenger_results = []
    for ch in challengers:
        ch_r = ch.net_returns
        ch_sharpe_ci = bootstrap_sharpe_ci(
            ch_r,
            alpha=alpha,
            expected_block_length=expected_block_length,
            n_resamples=n_resamples,
            seed=seed,
        )
        diff_ci = bootstrap_sharpe_difference_ci(
            ch_r,
            bm_r,
            alpha=alpha,
            expected_block_length=expected_block_length,
            n_resamples=n_resamples,
            seed=seed,
        )
        ir = information_ratio(ch_r, bm_r)
        corr = float(ch_r.corr(bm_r))
        challenger_results.append(
            ChallengerResult(
                label=ch.meta.get("label", "?"),
                metrics=compute_metrics(ch),
                sharpe_ci=ch_sharpe_ci,
                sharpe_difference_ci=diff_ci,
                information_ratio=ir,
                daily_return_correlation=corr,
            )
        )

    return StrategyComparison(
        benchmark_label=benchmark.meta.get("label", "benchmark"),
        benchmark_metrics=bm_metrics,
        benchmark_sharpe_ci=bm_sharpe_ci,
        challengers=challenger_results,
        bootstrap_meta={
            "expected_block_length": expected_block_length,
            "n_resamples": n_resamples,
            "seed": seed,
            "alpha": alpha,
        },
    )


# ---------------------------------------------------------------------------
# Regime slicing
# ---------------------------------------------------------------------------


def metrics_by_regime(
    result: BacktestResult,
    regimes: pd.DataFrame,
    regime_col: str,
    min_days: int = 60,
) -> dict[str, MetricsPanel]:
    """Compute metrics for each regime bucket.

    Parameters
    ----------
    result:
        The backtest result to slice.
    regimes:
        DataFrame indexed like ``result.net_returns``, with at least ``regime_col``.
    regime_col:
        Column in ``regimes`` containing bucket labels.
    min_days:
        Buckets with fewer rows are skipped with a warning.

    Raises
    ------
    KeyError
        If ``regime_col`` is absent from ``regimes``.
    ValueError
        If ``regimes.index`` does not align with the result index.
    """
    if regime_col not in regimes.columns:
        raise KeyError(
            f"Column '{regime_col}' not found in regimes DataFrame. "
            f"Available: {list(regimes.columns)}"
        )
    result_idx = result.net_returns.index
    regime_aligned = regimes.reindex(result_idx)
    out: dict[str, MetricsPanel] = {}
    for bucket in regime_aligned[regime_col].dropna().unique():
        mask = regime_aligned[regime_col] == bucket
        if mask.sum() < min_days:
            logger.warning(
                "Regime bucket '%s' has only %d days (< min_days=%d); skipping.",
                bucket,
                mask.sum(),
                min_days,
            )
            continue
        sub_result = _slice_result(result, mask)
        out[bucket] = compute_metrics(sub_result)
    return out


def _slice_result(result: BacktestResult, mask: pd.Series) -> BacktestResult:
    """Return a new BacktestResult containing only the rows where mask is True."""
    idx = mask[mask].index
    net = result.net_returns.reindex(idx)
    eq = (1 + net).cumprod() * result.meta.get("initial_capital", 1.0)
    meta = dict(result.meta)
    meta["period_start"] = str(idx[0].date()) if len(idx) > 0 else ""
    meta["period_end"] = str(idx[-1].date()) if len(idx) > 0 else ""
    meta["n_days"] = len(idx)
    return BacktestResult(
        weights=result.weights.reindex(idx),
        gross_returns=result.gross_returns.reindex(idx),
        costs=result.costs.reindex(idx),
        net_returns=net,
        equity_curve=eq,
        turnover=result.turnover.reindex(idx),
        meta=meta,
    )


# ---------------------------------------------------------------------------
# Calibration utilities
# ---------------------------------------------------------------------------


def _validate_prob(y_prob: pd.Series, name: str = "y_prob") -> None:
    if (y_prob < 0).any() or (y_prob > 1).any():
        lo, hi = y_prob.min(), y_prob.max()
        raise ValueError(f"{name} values must be in [0, 1]; got range [{lo:.4f}, {hi:.4f}]")


def _validate_binary(y_true: pd.Series, name: str = "y_true") -> None:
    bad = y_true[~y_true.isin([0.0, 1.0]) & y_true.notna()]
    if not bad.empty:
        raise ValueError(f"{name} values must be in {{0, 1}}; got {bad.values[:5]}")


def reliability_curve(
    y_true: pd.Series,
    y_prob: pd.Series,
    n_bins: int = 10,
    strategy: Literal["uniform", "quantile"] = "uniform",
) -> pd.DataFrame:
    """Compute reliability (calibration) curve.

    Returns a DataFrame with columns: bin_lower, bin_upper, n_samples,
    mean_predicted, fraction_positive.  Empty bins are dropped.
    """
    _validate_prob(y_prob)
    _validate_binary(y_true)
    valid = y_prob.notna() & y_true.notna()
    y_prob = y_prob[valid]
    y_true = y_true[valid]

    if strategy == "uniform":
        bins = np.linspace(0.0, 1.0, n_bins + 1)
    else:
        bins = np.quantile(y_prob.values, np.linspace(0.0, 1.0, n_bins + 1))
        bins[0] -= 1e-9
        bins[-1] += 1e-9

    records = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi)
        if strategy == "uniform" and hi == 1.0:
            mask = (y_prob >= lo) & (y_prob <= hi)
        n = int(mask.sum())
        if n == 0:
            continue
        records.append(
            {
                "bin_lower": float(lo),
                "bin_upper": float(hi),
                "n_samples": n,
                "mean_predicted": float(y_prob[mask].mean()),
                "fraction_positive": float(y_true[mask].mean()),
            }
        )
    return pd.DataFrame(records)


def brier_score(y_true: pd.Series, y_prob: pd.Series) -> float:
    """Mean squared error between y_prob and y_true (Brier score)."""
    _validate_prob(y_prob)
    _validate_binary(y_true)
    valid = y_prob.notna() & y_true.notna()
    return float(((y_prob[valid] - y_true[valid]) ** 2).mean())


def expected_calibration_error(
    y_true: pd.Series,
    y_prob: pd.Series,
    n_bins: int = 10,
    strategy: Literal["uniform", "quantile"] = "uniform",
) -> float:
    """Weighted mean absolute calibration error across bins."""
    _validate_prob(y_prob)
    _validate_binary(y_true)
    rc = reliability_curve(y_true, y_prob, n_bins=n_bins, strategy=strategy)
    if rc.empty:
        return float("nan")
    n_total = rc["n_samples"].sum()
    ece = float(
        (rc["n_samples"] * (rc["mean_predicted"] - rc["fraction_positive"]).abs()).sum() / n_total
    )
    return ece


def isotonic_recalibrate(
    y_prob_train: pd.Series,
    y_true_train: pd.Series,
    y_prob_test: pd.Series,
) -> pd.Series:
    """Fit isotonic recalibration on training data, apply to test.

    Uses PAV via ``sklearn.isotonic.IsotonicRegression`` with
    ``out_of_bounds='clip'``, ``y_min=0.0``, ``y_max=1.0``.

    Drops NaN pairs in train data before fitting; raises ValueError if train
    is empty after NaN removal.  Raises ValueError on out-of-range inputs.
    """
    _validate_prob(y_prob_train, "y_prob_train")
    _validate_binary(y_true_train, "y_true_train")
    _validate_prob(y_prob_test, "y_prob_test")

    valid = y_prob_train.notna() & y_true_train.notna()
    x_train = y_prob_train[valid].values
    y_train = y_true_train[valid].values
    if len(x_train) == 0:
        raise ValueError("No training samples remain after dropping NaN pairs.")

    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(x_train, y_train)
    calibrated = iso.predict(y_prob_test.values)
    return pd.Series(calibrated, index=y_prob_test.index, dtype=float)
