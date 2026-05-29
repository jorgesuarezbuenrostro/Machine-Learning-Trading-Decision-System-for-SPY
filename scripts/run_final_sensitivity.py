#!/usr/bin/env python
"""F4: Final sensitivity analysis — frozen predictions only.

Grid (108 cells):
  cost_bps:     [0, 5, 10, 25]
  vol_target:   [0.10, 0.15, 0.20]
  max_leverage: [1.0, 1.5, 2.0]
  ewma_halflife:[10, 20, 40]

No retraining. Uses frozen F2 predictions (or BH-only for benchmark_only_audit).

Writes:
  data/results/final_holdout/sensitivity_summary.csv
  reports/final_sensitivity.md
"""

from __future__ import annotations

import itertools
import logging
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.config import BacktestConfig, StrategyConfig  # noqa: E402
from spy_v2.evaluation import sharpe  # noqa: E402
from spy_v2.strategy import backtest_from_weights, signal_to_weight  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

_COST_GRID = [0, 5, 10, 25]
_VOL_TARGET_GRID = [0.10, 0.15, 0.20]
_MAX_LEVERAGE_GRID = [1.0, 1.5, 2.0]
_EWMA_HALFLIFE_GRID = [10, 20, 40]

_HEADLINE_VOL_TARGET = 0.15
_HEADLINE_COST = 10


def _load_price_panel() -> pd.DataFrame:
    """Load holdout SPY prices from backtest artifacts."""
    fh_dir = REPO_ROOT / "data" / "results" / "final_holdout"
    bt = pd.read_parquet(fh_dir / "final_holdout_backtest.parquet")
    if "date" in bt.columns:
        bt = bt.set_index("date")
    bt.index = pd.to_datetime(bt.index)

    # Reconstruct open prices from the spy_open column if present, else from raw
    spy_dir = REPO_ROOT / "data" / "clean"
    parquets = sorted(spy_dir.glob("panel_*.parquet"))
    clean = pd.read_parquet(parquets[-1]) if parquets else None
    if clean is not None:
        if "date" in clean.columns:
            clean = clean.set_index("date")
        clean.index = pd.to_datetime(clean.index)

    # Get raw SPY for holdout
    import sys as _sys  # noqa: PLC0415

    _sys.path.insert(0, str(REPO_ROOT / "src"))
    from spy_v2.ingest import load_raw  # noqa: PLC0415

    spy_raw = load_raw("spy")
    spy_raw.index = pd.to_datetime(spy_raw.index).normalize()

    # Get holdout dates from backtest
    holdout_idx = bt.index
    panel = pd.DataFrame(index=holdout_idx)
    panel["spy_open"] = spy_raw["Open"].reindex(holdout_idx).astype("float64")
    panel["spy_close"] = spy_raw["Close"].reindex(holdout_idx).astype("float64")
    return panel


def _load_signal() -> pd.Series | None:
    """Load frozen ML signal from predictions. Returns None for benchmark_only_audit."""
    fh_dir = REPO_ROOT / "data" / "results" / "final_holdout"
    pred_path = fh_dir / "final_holdout_predictions.parquet"
    if not pred_path.exists():
        return None
    preds = pd.read_parquet(pred_path)
    if "date" in preds.columns:
        preds = preds.set_index("date")
    preds.index = pd.to_datetime(preds.index)
    threshold = float(preds["threshold"].iloc[0])
    return (preds["p_up"] >= threshold).astype(float)


def main() -> None:
    fh_dir = REPO_ROOT / "data" / "results" / "final_holdout"
    if not fh_dir.exists() or not (fh_dir / "final_holdout_backtest.parquet").exists():
        logger.error("Holdout artifacts not found — run run_final_holdout.py first")
        sys.exit(1)

    t0 = time.time()
    panel = _load_price_panel()
    signal = _load_signal()
    bh_signal = pd.Series(1.0, index=panel.index)

    # Full grid
    grid = list(itertools.product(_COST_GRID, _VOL_TARGET_GRID, _MAX_LEVERAGE_GRID, _EWMA_HALFLIFE_GRID))
    assert len(grid) == 108, f"Expected 108 grid cells, got {len(grid)}"

    rows = []
    for cost_bps, vol_target, max_leverage, ewma_halflife in grid:
        strat_cfg = StrategyConfig(
            vol_target=vol_target,
            max_leverage=max_leverage,
            ewma_halflife=ewma_halflife,
        )
        bt_cfg = BacktestConfig(roundtrip_bps=float(cost_bps))

        # BH baseline at this strategy config
        bh_w = signal_to_weight(bh_signal, panel, strat_cfg)
        bh_bt = backtest_from_weights(bh_w, panel, BacktestConfig(roundtrip_bps=0.0), label="bh")
        bh_sr = sharpe(bh_bt.net_returns)

        row: dict = {
            "cost_bps": cost_bps,
            "vol_target": vol_target,
            "max_leverage": max_leverage,
            "ewma_halflife": ewma_halflife,
            "bh_sharpe": bh_sr,
        }

        if signal is not None:
            sig_aligned = signal.reindex(panel.index).fillna(0.0)
            ml_w = signal_to_weight(sig_aligned, panel, strat_cfg)
            ml_bt = backtest_from_weights(ml_w, panel.reindex(ml_w.index), bt_cfg, label="ml")
            ml_sr = sharpe(ml_bt.net_returns)
            row["ml_sharpe"] = ml_sr
            row["delta_sharpe"] = ml_sr - bh_sr
        else:
            row["ml_sharpe"] = float("nan")
            row["delta_sharpe"] = float("nan")

        rows.append(row)

    summary = pd.DataFrame(rows)
    elapsed = time.time() - t0
    if elapsed > 1800:
        logger.warning("Sensitivity grid took %.1f s (budget ~1800 s)", elapsed)
    else:
        logger.info("Sensitivity grid: 108 cells in %.1f s", elapsed)

    out_path = fh_dir / "sensitivity_summary.csv"
    summary.to_csv(out_path, index=False)
    logger.info("Wrote sensitivity_summary.csv (%d rows)", len(summary))

    # Compute break-even cost (headline vol_target=0.15)
    headline = summary[summary["vol_target"] == _HEADLINE_VOL_TARGET].copy()
    break_even = _compute_break_even(headline)

    _write_report(summary, headline, break_even, elapsed)
    logger.info("Wrote reports/final_sensitivity.md")


def _compute_break_even(headline: pd.DataFrame) -> str:
    """Interpolated cost_bps where delta_sharpe first crosses zero."""
    if headline.empty or "delta_sharpe" not in headline.columns:
        return "N/A"
    h_agg = headline.groupby("cost_bps")["delta_sharpe"].mean().reset_index()
    h_agg = h_agg.sort_values("cost_bps")
    vals = h_agg["delta_sharpe"].values
    costs = h_agg["cost_bps"].values

    if all(v > 0 for v in vals):
        return ">25 bps"
    if all(v <= 0 for v in vals):
        return "<0 bps (negative before costs)"

    # Linear interpolation
    for i in range(len(costs) - 1):
        if vals[i] > 0 and vals[i + 1] <= 0:
            slope = (vals[i + 1] - vals[i]) / (costs[i + 1] - costs[i])
            be = costs[i] - vals[i] / slope
            return f"~{be:.1f} bps"
    return "N/A"


def _write_report(
    summary: pd.DataFrame,
    headline: pd.DataFrame,
    break_even: str,
    elapsed: float,
) -> None:
    n_cells = len(summary)
    ml_exists = not summary["ml_sharpe"].isna().all()

    # Headline table: vol_target=0.15, all cost levels, mean over leverage/halflife
    hl_table = ""
    if ml_exists and not headline.empty:
        hl_agg = headline.groupby("cost_bps")[["bh_sharpe", "ml_sharpe", "delta_sharpe"]].mean()
        hl_agg = hl_agg.reset_index()
        hl_table = "| Cost (bps) | BH Sharpe | ML Sharpe | ΔSharpe |\n"
        hl_table += "|-----------|-----------|-----------|--------|\n"
        for _, r in hl_agg.iterrows():
            hl_table += (
                f"| {int(r['cost_bps'])} | {r['bh_sharpe']:.3f} | {r['ml_sharpe']:.3f} | {r['delta_sharpe']:.3f} |\n"
            )

    report = f"""# Final Sensitivity Analysis

**Grid:** {n_cells} cells | vol_target × max_leverage × ewma_halflife × cost_bps
**Runtime:** {elapsed:.1f} s | **Headline vol target:** {_HEADLINE_VOL_TARGET * 100:.0f}%

## Headline Results (vol_target = {_HEADLINE_VOL_TARGET * 100:.0f}%, averaged over leverage/halflife)

{hl_table if hl_table else "(benchmark-only audit — no ML predictions)"}

## Break-even Cost

Interpolated cost where ΔSharpe first crosses zero: **{break_even}**

## Design

- No retraining, no threshold retuning.
- Uses frozen F2 predictions only.
- Grid: 4 cost × 3 vol_target × 3 max_leverage × 3 ewma_halflife = 108 cells.
- Benchmark: vol-targeted buy-and-hold at 0 bps (same signal grid, no ML cost).

## Full Grid Summary

See `data/results/final_holdout/sensitivity_summary.csv` for all 108 cells.
"""
    (REPO_ROOT / "reports" / "final_sensitivity.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
