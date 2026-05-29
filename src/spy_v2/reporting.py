"""B6: reporting skeleton — equity curves, drawdowns, rolling Sharpe, metrics tables,
comparison table, regime table, cost sensitivity table, reliability diagrams, and
the full report renderer.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from spy_v2.evaluation import (  # noqa: E402
    MetricsPanel,
    StrategyComparison,
    reliability_curve,
)
from spy_v2.strategy import BacktestResult  # noqa: E402


@dataclass
class ReportInputs:
    """All inputs needed to render a full Phase B report."""

    title: str
    period: tuple[date, date]
    results: list[BacktestResult]
    metrics: list[MetricsPanel]
    comparison: StrategyComparison | None = None
    comparison_note: str | None = None
    by_regime: dict[str, dict[str, MetricsPanel]] | None = None
    cost_sweep: list[BacktestResult] | None = None
    calibration: dict[str, tuple[pd.Series, pd.Series]] | None = None
    notes: str | None = None


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

_FIG_TS = (10, 5)
_FIG_SQ = (8, 8)
_DPI = 100


def render_equity_curves(
    results: list[BacktestResult],
    output_path: Path,
    title: str = "Equity curves",
) -> Path:
    fig, ax = plt.subplots(figsize=_FIG_TS)
    for r in results:
        ax.semilogy(r.equity_curve.index, r.equity_curve.values, label=r.meta.get("label", ""))
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Equity (log scale)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=_DPI)
    plt.close(fig)
    return Path(output_path)


def render_drawdown_curves(
    results: list[BacktestResult],
    output_path: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=_FIG_TS)
    for r in results:
        equity = r.equity_curve
        dd = equity / equity.cummax() - 1
        ax.fill_between(dd.index, dd.values, 0, alpha=0.3, label=r.meta.get("label", ""))
    ax.set_title("Drawdown curves")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=_DPI)
    plt.close(fig)
    return Path(output_path)


def render_rolling_sharpe(
    results: list[BacktestResult],
    output_path: Path,
    window: int = 252,
) -> Path:
    import math

    fig, ax = plt.subplots(figsize=_FIG_TS)
    for r in results:
        nr = r.net_returns
        roll = nr.rolling(window).apply(
            lambda x: x.mean() / x.std(ddof=1) * math.sqrt(252)
            if x.std(ddof=1) > 0
            else float("nan"),
            raw=True,
        )
        ax.plot(roll.index, roll.values, label=r.meta.get("label", ""))
    ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
    ax.set_title(f"Rolling Sharpe (window={window}d)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sharpe")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=_DPI)
    plt.close(fig)
    return Path(output_path)


def render_reliability_diagram(
    predictions: dict[str, tuple[pd.Series, pd.Series]],
    output_path: Path,
    n_bins: int = 10,
) -> Path:
    fig, ax = plt.subplots(figsize=_FIG_SQ)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Perfect calibration")
    for label, (y_true, y_prob) in predictions.items():
        rc = reliability_curve(y_true, y_prob, n_bins=n_bins)
        ax.plot(
            rc["mean_predicted"],
            rc["fraction_positive"],
            marker="o",
            label=label,
        )
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Reliability diagram")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=_DPI)
    plt.close(fig)
    return Path(output_path)


# ---------------------------------------------------------------------------
# Table helpers
# ---------------------------------------------------------------------------

_METRIC_COLS = [
    ("Sharpe", "sharpe", ".3f"),
    ("Sortino", "sortino", ".3f"),
    ("Calmar", "calmar", ".3f"),
    ("Ann. Return", "ann_return", ".2%"),
    ("Ann. Vol", "ann_vol", ".2%"),
    ("Max DD", "max_drawdown", ".2%"),
    ("Hit Rate", "hit_rate", ".2%"),
    ("Exposure", "exposure", ".2%"),
    ("Ann. Turnover", "ann_turnover", ".2f"),
]


def _fmt(val: Any, fmt: str) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "n/a"
    try:
        return format(val, fmt)
    except (TypeError, ValueError):
        return str(val)


def render_metrics_table(metrics: list[MetricsPanel]) -> str:
    headers = ["Strategy"] + [c[0] for c in _METRIC_COLS]
    sep = ["-" * max(len(h), 5) for h in headers]
    rows = [headers, sep]
    for mp in metrics:
        row = [mp.label]
        for _, attr, fmt in _METRIC_COLS:
            row.append(_fmt(getattr(mp, attr, None), fmt))
        rows.append(row)
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def render_comparison_table(comparison: StrategyComparison) -> str:
    headers = ["Challenger", "Sharpe Diff", "CI Low", "CI High", "p-value", "IR", "Corr"]
    sep = ["-" * max(len(h), 5) for h in headers]
    rows = [headers, sep]
    for ch in comparison.challengers:
        pd_val, lo, hi, p = ch.sharpe_difference_ci
        rows.append(
            [
                ch.label,
                f"{pd_val:.3f}",
                f"{lo:.3f}",
                f"{hi:.3f}",
                f"{p:.3f}",
                f"{ch.information_ratio:.3f}",
                f"{ch.daily_return_correlation:.3f}",
            ]
        )
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def render_regime_table(
    by_regime: dict[str, dict[str, MetricsPanel]],
) -> str:
    lines = []
    for strategy_label, regime_metrics in by_regime.items():
        lines.append(f"\n**{strategy_label}**\n")
        is_sentinel = list(regime_metrics.keys()) == ["all"]
        if is_sentinel:
            lines.append("*Note: Regime breakdown uses the Phase B sentinel placeholder.*\n")
        headers = ["Regime"] + [c[0] for c in _METRIC_COLS]
        sep = ["-" * max(len(h), 5) for h in headers]
        rows = [headers, sep]
        for regime_label, mp in regime_metrics.items():
            row = [regime_label]
            for _, attr, fmt in _METRIC_COLS:
                row.append(_fmt(getattr(mp, attr, None), fmt))
            rows.append(row)
        lines.append("\n".join("| " + " | ".join(r) + " |" for r in rows))
    return "\n".join(lines)


def render_cost_sensitivity_table(
    cost_sweep_results: list[BacktestResult],
) -> str:
    from spy_v2.evaluation import compute_metrics

    headers = ["Cost (bps)", "Sharpe", "Ann. Return", "Ann. Vol", "Max DD", "Ann. Turnover"]
    sep = ["-" * max(len(h), 5) for h in headers]
    rows = [headers, sep]
    for r in cost_sweep_results:
        mp = compute_metrics(r)
        bps = r.meta.get("roundtrip_bps", "?")
        rows.append(
            [
                str(bps),
                _fmt(mp.sharpe, ".3f"),
                _fmt(mp.ann_return, ".2%"),
                _fmt(mp.ann_vol, ".2%"),
                _fmt(mp.max_drawdown, ".2%"),
                _fmt(mp.ann_turnover, ".2f"),
            ]
        )
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


# ---------------------------------------------------------------------------
# Full report
# ---------------------------------------------------------------------------


def render_report(
    report_inputs: ReportInputs,
    output_dir: Path,
    report_name: str,
) -> Path:
    """Render a full markdown report plus associated PNGs.

    Sections (in order):
      1. Title + period
      2. Headline result block (placeholder in Phase B)
      3. Equity curves (figure)
      4. Drawdown curves (figure)
      5. Metrics table
      6. Comparison block (note as blockquote + table)
      7. Cost sensitivity (if provided)
      8. Regime-conditional metrics (if provided)
      9. Rolling Sharpe (figure)
      10. Calibration diagrams (if provided)
      11. Notes

    Parameters
    ----------
    report_inputs:
        Structured inputs for the report.
    output_dir:
        Directory where the report and PNGs are written.
    report_name:
        Base name for the report file (without extension).

    Returns
    -------
    Path
        Path to the generated ``.md`` file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sections: list[str] = []

    # --- 1. Title + period ---
    p_start, p_end = report_inputs.period
    sections.append(f"# {report_inputs.title}\n\n" f"**Period:** {p_start} to {p_end}\n")

    # --- 2. Headline result block ---
    sections.append(
        "## 2. Headline Result\n\n"
        "Headline ML strategy not yet built; this section will be populated in Phase F."
    )

    # --- 3. Equity curves ---
    eq_path = output_dir / "equity_curves.png"
    render_equity_curves(report_inputs.results, eq_path)
    sections.append("## 3. Equity Curves\n\n" "![Equity curves](equity_curves.png)")

    # --- 4. Drawdown curves ---
    dd_path = output_dir / "drawdown_curves.png"
    render_drawdown_curves(report_inputs.results, dd_path)
    sections.append("## 4. Drawdown Curves\n\n" "![Drawdown curves](drawdown_curves.png)")

    # --- 5. Metrics table ---
    sections.append("## 5. Metrics\n\n" + render_metrics_table(report_inputs.metrics))

    # --- 6. Comparison block ---
    if report_inputs.comparison is not None:
        comp_block = "## 6. Comparison\n\n"
        if report_inputs.comparison_note is not None:
            comp_block += f"> {report_inputs.comparison_note}\n\n"
        comp_block += render_comparison_table(report_inputs.comparison)
        sections.append(comp_block)

    # --- 7. Cost sensitivity ---
    if report_inputs.cost_sweep is not None:
        sections.append(
            "## 7. Cost Sensitivity\n\n" + render_cost_sensitivity_table(report_inputs.cost_sweep)
        )

    # --- 8. Regime-conditional metrics ---
    if report_inputs.by_regime is not None:
        sections.append(
            "## 8. Regime-Conditional Metrics\n\n" + render_regime_table(report_inputs.by_regime)
        )

    # --- 9. Rolling Sharpe ---
    rs_path = output_dir / "rolling_sharpe.png"
    render_rolling_sharpe(report_inputs.results, rs_path)
    sections.append("## 9. Rolling Sharpe\n\n" "![Rolling Sharpe](rolling_sharpe.png)")

    # --- 10. Calibration ---
    if report_inputs.calibration is not None:
        rel_path = output_dir / "reliability_diagram.png"
        render_reliability_diagram(report_inputs.calibration, rel_path)
        sections.append("## 10. Calibration\n\n" "![Reliability diagram](reliability_diagram.png)")
    else:
        sections.append(
            "## 10. Calibration\n\n"
            "Calibration diagrams require model predictions; populated in Phase E."
        )

    # --- 11. Notes ---
    if report_inputs.notes is not None:
        sections.append(f"## 11. Notes\n\n{report_inputs.notes}")
    else:
        sections.append("## 11. Notes\n\n*(none)*")

    content = "\n\n".join(sections) + "\n"
    report_path = output_dir / f"{report_name}.md"
    report_path.write_text(content, encoding="utf-8")
    return report_path
