"""Tests for B6: reporting skeleton."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.config import BacktestConfig  # noqa: E402
from spy_v2.evaluation import (  # noqa: E402
    StrategyComparison,
    compare_against_benchmark,
    compute_metrics,
    metrics_by_regime,
)
from spy_v2.reporting import (  # noqa: E402
    ReportInputs,
    render_comparison_table,
    render_cost_sensitivity_table,
    render_metrics_table,
    render_regime_table,
    render_reliability_diagram,
    render_report,
)
from spy_v2.strategy import BacktestResult, backtest_from_weights  # noqa: E402


def _placeholder_regimes(panel: pd.DataFrame) -> pd.DataFrame:
    """Local test fixture replacing the deleted Phase B placeholder."""
    return pd.DataFrame({"regime_all": "all"}, index=panel.index)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_N = 252
_DATES = pd.date_range("2021-01-04", periods=_N, freq="B")


def _make_panel() -> pd.DataFrame:
    rng = np.random.default_rng(17)
    opens = 400.0 * np.cumprod(1 + rng.normal(0, 0.01, _N))
    return pd.DataFrame({"spy_open": opens, "spy_close": opens * 0.999}, index=_DATES)


def _make_result(label: str = "test", bps: float = 0.0) -> BacktestResult:
    panel = _make_panel()
    weights = pd.Series(1.0, index=_DATES)
    cfg = BacktestConfig(roundtrip_bps=bps, initial_capital=1.0)
    return backtest_from_weights(weights, panel, cfg, label=label)


def _make_comparison() -> StrategyComparison:
    bench = _make_result("benchmark")
    c1 = _make_result("challenger_1", bps=5.0)
    c2 = _make_result("challenger_2", bps=10.0)
    return compare_against_benchmark(bench, [c1, c2], n_resamples=500, seed=0)


# ---------------------------------------------------------------------------
# AC: render_report produces markdown + PNGs
# ---------------------------------------------------------------------------


def test_render_report_creates_files(tmp_path):
    result = _make_result("test")
    mp = compute_metrics(result)
    comparison = _make_comparison()
    inputs = ReportInputs(
        title="Phase B Test Report",
        period=(date(2021, 1, 4), date(2021, 12, 31)),
        results=[result],
        metrics=[mp],
        comparison=comparison,
        comparison_note=None,
        by_regime=None,
        cost_sweep=None,
        calibration=None,
        notes=None,
    )
    report_path = render_report(inputs, tmp_path, "test_report")
    assert report_path.exists(), "report file must exist"
    assert report_path.suffix == ".md"
    # Equity, drawdown, rolling Sharpe PNGs
    pngs = list(tmp_path.glob("*.png"))
    assert len(pngs) >= 3, f"expected >= 3 PNGs, found {len(pngs)}: {pngs}"


# ---------------------------------------------------------------------------
# AC: reliability diagram PNG produced when calibration data provided
# ---------------------------------------------------------------------------


def test_render_report_reliability_diagram(tmp_path):
    result = _make_result()
    mp = compute_metrics(result)
    rng = np.random.default_rng(5)
    n = 200
    y_true = pd.Series(rng.integers(0, 2, n).astype(float))
    y_prob = pd.Series(rng.uniform(0, 1, n))
    inputs = ReportInputs(
        title="Test",
        period=(date(2021, 1, 4), date(2021, 12, 31)),
        results=[result],
        metrics=[mp],
        comparison=None,
        comparison_note=None,
        by_regime=None,
        cost_sweep=None,
        calibration={"model_a": (y_true, y_prob)},
        notes=None,
    )
    render_report(inputs, tmp_path, "rel_test")
    pngs = list(tmp_path.glob("*.png"))
    names = [p.name for p in pngs]
    assert any(
        "reliability" in n or "calibration" in n for n in names
    ), f"no reliability diagram PNG found among: {names}"


# ---------------------------------------------------------------------------
# AC: all 11 sections present (skip cleanly when None)
# ---------------------------------------------------------------------------


def test_render_report_all_sections_present(tmp_path):
    result = _make_result()
    mp = compute_metrics(result)
    comparison = _make_comparison()
    panel = _make_panel()
    regimes = _placeholder_regimes(panel)
    by_regime = metrics_by_regime(result, regimes, "regime_all")
    cost_sweep = [
        _make_result("bps0", 0),
        _make_result("bps5", 5),
        _make_result("bps10", 10),
        _make_result("bps25", 25),
    ]
    rng = np.random.default_rng(3)
    n = 200
    y_true = pd.Series(rng.integers(0, 2, n).astype(float))
    y_prob = pd.Series(rng.uniform(0, 1, n))
    inputs = ReportInputs(
        title="Full Test",
        period=(date(2021, 1, 4), date(2021, 12, 31)),
        results=[result],
        metrics=[mp],
        comparison=comparison,
        comparison_note="Test note for comparison context.",
        by_regime={"test_strategy": by_regime},
        cost_sweep=cost_sweep,
        calibration={"model": (y_true, y_prob)},
        notes="Test notes.",
    )
    report_path = render_report(inputs, tmp_path, "full_report")
    content = report_path.read_text(encoding="utf-8")
    # All major section headers must be present
    for keyword in ["Equity", "Drawdown", "Metrics", "Comparison", "Cost", "Regime", "Notes"]:
        assert keyword.lower() in content.lower(), f"section '{keyword}' missing from report"


# ---------------------------------------------------------------------------
# AC: comparison-note rendered as blockquote above comparison table
# ---------------------------------------------------------------------------


def test_comparison_note_blockquote(tmp_path):
    result = _make_result()
    mp = compute_metrics(result)
    comparison = _make_comparison()
    note = "This is the locked comparison context note."
    inputs = ReportInputs(
        title="Test",
        period=(date(2021, 1, 4), date(2021, 12, 31)),
        results=[result],
        metrics=[mp],
        comparison=comparison,
        comparison_note=note,
        by_regime=None,
        cost_sweep=None,
        calibration=None,
        notes=None,
    )
    report_path = render_report(inputs, tmp_path, "note_test")
    content = report_path.read_text(encoding="utf-8")
    assert note in content, "comparison_note text must appear verbatim in report"
    assert (
        f"> {note}" in content or f">{note}" in content
    ), "comparison_note must be rendered as a markdown blockquote"


def test_comparison_note_absent_when_none(tmp_path):
    result = _make_result()
    mp = compute_metrics(result)
    comparison = _make_comparison()
    inputs = ReportInputs(
        title="Test",
        period=(date(2021, 1, 4), date(2021, 12, 31)),
        results=[result],
        metrics=[mp],
        comparison=comparison,
        comparison_note=None,
        by_regime=None,
        cost_sweep=None,
        calibration=None,
        notes=None,
    )
    report_path = render_report(inputs, tmp_path, "no_note_test")
    content = report_path.read_text(encoding="utf-8")
    # No blockquote lines should appear (> is only meaningful for blockquotes at line start)
    blockquote_lines = [line for line in content.splitlines() if line.strip().startswith(">")]
    assert len(blockquote_lines) == 0, "no blockquote should appear when comparison_note is None"


# ---------------------------------------------------------------------------
# AC: render_comparison_table with two challengers
# ---------------------------------------------------------------------------


def test_render_comparison_table_two_challengers():
    comparison = _make_comparison()
    table = render_comparison_table(comparison)
    assert isinstance(table, str)
    assert "challenger_1" in table
    assert "challenger_2" in table
    # Should have header row and at least two data rows
    rows = [r for r in table.splitlines() if "|" in r]
    assert len(rows) >= 3, f"expected >= 3 table rows, got {len(rows)}"


# ---------------------------------------------------------------------------
# AC: render_metrics_table returns valid markdown
# ---------------------------------------------------------------------------


def test_render_metrics_table_valid_markdown():
    mp = compute_metrics(_make_result())
    table = render_metrics_table([mp])
    assert isinstance(table, str)
    assert "|" in table, "metrics table must be a markdown table"


# ---------------------------------------------------------------------------
# AC: all referenced plot files exist on disk
# ---------------------------------------------------------------------------


def test_render_report_plot_files_exist(tmp_path):
    result = _make_result()
    mp = compute_metrics(result)
    inputs = ReportInputs(
        title="Plot test",
        period=(date(2021, 1, 4), date(2021, 12, 31)),
        results=[result],
        metrics=[mp],
        comparison=None,
        comparison_note=None,
        by_regime=None,
        cost_sweep=None,
        calibration=None,
        notes=None,
    )
    report_path = render_report(inputs, tmp_path, "plot_test")
    content = report_path.read_text(encoding="utf-8")
    # Extract image references ![...](path)
    import re

    refs = re.findall(r"!\[.*?\]\(([^)]+\.png)\)", content)
    assert len(refs) > 0, "report should contain at least one PNG image reference"
    for ref in refs:
        img_path = tmp_path / ref
        assert img_path.exists(), f"referenced plot file {ref} does not exist"


# ---------------------------------------------------------------------------
# AC: all PNGs < 200KB
# ---------------------------------------------------------------------------


def test_render_report_png_size(tmp_path):
    result = _make_result()
    mp = compute_metrics(result)
    inputs = ReportInputs(
        title="Size test",
        period=(date(2021, 1, 4), date(2021, 12, 31)),
        results=[result],
        metrics=[mp],
        comparison=None,
        comparison_note=None,
        by_regime=None,
        cost_sweep=None,
        calibration=None,
        notes=None,
    )
    render_report(inputs, tmp_path, "size_test")
    for png in tmp_path.glob("*.png"):
        size_kb = png.stat().st_size / 1024
        assert size_kb < 200, f"{png.name} is {size_kb:.1f}KB, exceeds 200KB limit"


# ---------------------------------------------------------------------------
# AC: sentinel regime rendering with annotation
# ---------------------------------------------------------------------------


def test_render_regime_table_sentinel_annotation():
    result = _make_result()
    panel = _make_panel()
    regimes = _placeholder_regimes(panel)
    by_regime = metrics_by_regime(result, regimes, "regime_all")
    table = render_regime_table({"all_data": by_regime})
    assert isinstance(table, str)
    assert "all" in table.lower()


# ---------------------------------------------------------------------------
# AC: render_reliability_diagram produces PNG
# ---------------------------------------------------------------------------


def test_render_reliability_diagram(tmp_path):
    rng = np.random.default_rng(9)
    n = 300
    y_true = pd.Series(rng.integers(0, 2, n).astype(float))
    y_prob = pd.Series(rng.uniform(0, 1, n))
    out = render_reliability_diagram({"model_x": (y_true, y_prob)}, tmp_path / "rel.png")
    assert out.exists(), "reliability diagram PNG must be created"
    assert out.stat().st_size > 0


# ---------------------------------------------------------------------------
# AC: render_cost_sensitivity_table returns markdown string
# ---------------------------------------------------------------------------


def test_render_cost_sensitivity_table():
    results = [_make_result(f"bps{b}", b) for b in [0, 5, 10, 25]]
    table = render_cost_sensitivity_table(results)
    assert isinstance(table, str)
    assert "|" in table
