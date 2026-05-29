#!/usr/bin/env python
"""F3-4: V3 final sensitivity analysis.

Grid (108 cells): cost_bps × vol_target × max_leverage × ewma_halflife
Benchmark_only_audit mode: BH sensitivity only (no ML signal).

Reads:  data/results/v3/final_holdout/final_holdout_v3_bh_backtest.parquet

Writes: data/results/v3/final_holdout/sensitivity_summary_v3.csv
        reports/final_sensitivity_v3.md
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
from spy_v2.ingest import load_raw  # noqa: E402
from spy_v2.strategy import backtest_from_weights, signal_to_weight  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)

_COST_GRID = [0, 5, 10, 25]
_VOL_TARGET_GRID = [0.10, 0.15, 0.20]
_MAX_LEVERAGE_GRID = [1.0, 1.5, 2.0]
_EWMA_HALFLIFE_GRID = [10, 20, 40]
_HEADLINE_VOL_TARGET = 0.15


def _load_v3_holdout_price_panel() -> pd.DataFrame:
    fh_dir = REPO_ROOT / "data" / "results" / "v3" / "final_holdout"
    bt = pd.read_parquet(fh_dir / "final_holdout_v3_bh_backtest.parquet")
    if "date" in bt.columns:
        bt = bt.set_index("date")
    bt.index = pd.to_datetime(bt.index)
    holdout_idx = bt.index

    spy_raw = load_raw("spy")
    spy_raw.index = pd.to_datetime(spy_raw.index).normalize()
    if spy_raw.index.tz is not None:
        spy_raw.index = spy_raw.index.tz_localize(None)

    panel = pd.DataFrame(index=holdout_idx)
    panel["spy_open"] = spy_raw["Open"].reindex(holdout_idx).astype("float64")
    panel["spy_close"] = spy_raw["Close"].reindex(holdout_idx).astype("float64")
    return panel


def main() -> None:
    fh_dir = REPO_ROOT / "data" / "results" / "v3" / "final_holdout"
    if not fh_dir.exists() or not (fh_dir / "final_holdout_v3_bh_backtest.parquet").exists():
        logger.error("V3 holdout artifacts not found — run run_final_holdout_v3.py first")
        sys.exit(1)

    t0 = time.time()
    panel = _load_v3_holdout_price_panel()
    bh_signal = pd.Series(1.0, index=panel.index)

    grid = list(itertools.product(_COST_GRID, _VOL_TARGET_GRID, _MAX_LEVERAGE_GRID, _EWMA_HALFLIFE_GRID))
    assert len(grid) == 108

    rows = []
    for cost_bps, vol_target, max_leverage, ewma_halflife in grid:
        strat_cfg = StrategyConfig(
            vol_target_annual=vol_target, max_leverage=max_leverage, vol_halflife_days=ewma_halflife
        )
        bh_w = signal_to_weight(bh_signal, panel, strat_cfg)
        bh_bt = backtest_from_weights(bh_w, panel, BacktestConfig(roundtrip_bps=0.0), label="bh")
        rows.append(
            {
                "cost_bps": cost_bps,
                "vol_target": vol_target,
                "max_leverage": max_leverage,
                "ewma_halflife": ewma_halflife,
                "bh_sharpe": sharpe(bh_bt.net_returns),
                "ml_sharpe": float("nan"),
                "delta_sharpe": float("nan"),
            }
        )

    elapsed = time.time() - t0
    if elapsed > 1800:
        logger.warning("Sensitivity grid took %.1f s (budget ~1800 s)", elapsed)
    else:
        logger.info("V3 sensitivity grid: 108 cells in %.1f s", elapsed)

    summary = pd.DataFrame(rows)
    csv_path = fh_dir / "sensitivity_summary_v3.csv"
    summary.to_csv(csv_path, index=False)
    logger.info("Wrote sensitivity_summary_v3.csv (%d rows)", len(summary))

    headline = summary[summary["vol_target"] == _HEADLINE_VOL_TARGET]
    hl_agg = headline.groupby("cost_bps")[["bh_sharpe"]].mean().reset_index()

    hl_table = "| Cost (bps) | BH Sharpe |\n|-----------|----------|\n"
    for _, r in hl_agg.iterrows():
        hl_table += f"| {int(r['cost_bps'])} | {r['bh_sharpe']:.3f} |\n"

    report = f"""# V3 Final Sensitivity Analysis

**Grid:** 108 cells | vol_target × max_leverage × ewma_halflife × cost_bps
**Runtime:** {elapsed:.1f} s | **Headline vol target:** 15%

> **Benchmark-only audit** — no ML predictions exist; sensitivity grid shows BH only.

## Headline Results (vol_target = 15%, averaged over leverage/halflife)

{hl_table}

## Design

- No ML predictions. V3 is `no_ml_deployment`.
- 4 cost × 3 vol_target × 3 max_leverage × 3 ewma_halflife = 108 cells.
- Benchmark: vol-targeted buy-and-hold.

## Full Grid

See `data/results/v3/final_holdout/sensitivity_summary_v3.csv` for all 108 cells.
"""
    (REPO_ROOT / "reports" / "final_sensitivity_v3.md").write_text(report, encoding="utf-8")
    logger.info("Wrote reports/final_sensitivity_v3.md")


if __name__ == "__main__":
    main()
