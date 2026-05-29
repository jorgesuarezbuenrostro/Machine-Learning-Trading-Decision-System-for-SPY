#!/usr/bin/env python
"""F3-3: V3 final benchmark and comparison.

Benchmark_only_audit mode: compares vol-targeted BH vs persistence null.
No ML strategy, no bootstrap CI, no random null.

Reads:  data/results/v3/final_holdout/final_holdout_v3.meta.json
        data/results/v3/final_holdout/final_holdout_v3_bh_backtest.parquet
        data/results/v3/final_holdout/final_holdout_v3_persistence_backtest.parquet

Writes: data/results/v3/final_holdout/final_comparison_v3.json
        reports/final_comparison_v3_summary.md
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.evaluation import sharpe  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)


def _ann_return(returns: pd.Series) -> float:
    r = returns.dropna()
    return float((1 + r).prod() ** (252 / len(r)) - 1) if len(r) > 0 else float("nan")


def _max_dd(returns: pd.Series) -> float:
    r = returns.dropna()
    if len(r) == 0:
        return float("nan")
    cum = (1 + r).cumprod()
    return float(((cum - cum.cummax()) / cum.cummax()).min())


def _get_returns(df: pd.DataFrame) -> pd.Series:
    for col in ("net_returns", "returns", "net_return"):
        if col in df.columns:
            return df[col].dropna()
    return pd.Series(dtype=float)


def main() -> None:
    fh_dir = REPO_ROOT / "data" / "results" / "v3" / "final_holdout"
    if not fh_dir.exists() or not (fh_dir / "final_holdout_v3.meta.json").exists():
        logger.error("V3 holdout artifacts not found — run run_final_holdout_v3.py first")
        sys.exit(1)

    meta = json.loads((fh_dir / "final_holdout_v3.meta.json").read_text(encoding="utf-8"))
    holdout_mode = meta["holdout_mode"]
    cost_bps = meta.get("cost_bps", 10)

    bh_df = pd.read_parquet(fh_dir / "final_holdout_v3_bh_backtest.parquet")
    pers_df = pd.read_parquet(fh_dir / "final_holdout_v3_persistence_backtest.parquet")
    bh_r = _get_returns(bh_df)
    pers_r = _get_returns(pers_df)

    comparison: dict = {
        "holdout_mode": holdout_mode,
        "deployment_claim_allowed": False,
        "cost_bps": cost_bps,
        "n_holdout_days": len(bh_r),
        "vol_bh": {
            "sharpe": sharpe(bh_r),
            "annualized_return": _ann_return(bh_r),
            "max_drawdown": _max_dd(bh_r),
        },
        "persistence_null": {
            "sharpe": sharpe(pers_r),
            "annualized_return": _ann_return(pers_r),
            "max_drawdown": _max_dd(pers_r),
        },
        "benchmark_only_note": (
            "benchmark_only_audit mode: no ML model was evaluated on the V3 holdout. "
            "Comparing vol-targeted buy-and-hold vs persistence null only."
        ),
    }

    cmp_path = fh_dir / "final_comparison_v3.json"
    cmp_path.write_text(json.dumps(comparison, indent=2, default=str), encoding="utf-8")
    logger.info("Wrote final_comparison_v3.json")

    def _fmt(v) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "N/A"
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v)

    bh = comparison["vol_bh"]
    pers = comparison["persistence_null"]
    report = f"""# V3 Final Comparison Summary

**Holdout mode:** `{holdout_mode}` | **Cost:** {cost_bps} bps | **N days:** {len(bh_r)}

> **Benchmark-only audit.** No ML model was evaluated on the V3 holdout.
> This is consistent with Phase E3's `deployment_status = no_ml_deployment`.

## Performance Table

| Strategy | Sharpe | Ann. Return | Max Drawdown |
|----------|--------|-------------|--------------|
| Vol-targeted buy-and-hold (0 bps) | {_fmt(bh.get('sharpe'))} | {_fmt(bh.get('annualized_return'))} | {_fmt(bh.get('max_drawdown'))} |
| Persistence null ({cost_bps} bps) | {_fmt(pers.get('sharpe'))} | {_fmt(pers.get('annualized_return'))} | {_fmt(pers.get('max_drawdown'))} |

## Conclusion

**Benchmark-only audit. No ML model was evaluated. Headline result: null.**

V3's extended 14-year training window (2002-11-13 → 2016-12-31) with 7 new macro features and
MA100 stack did not produce a deployable ML signal under the pre-committed criteria.
This confirms and extends V2's null result under different regime coverage and holdout period.
"""
    (REPO_ROOT / "reports" / "final_comparison_v3_summary.md").write_text(report, encoding="utf-8")
    logger.info("Wrote reports/final_comparison_v3_summary.md")

    logger.info("BH Sharpe: %.4f | Persistence Sharpe: %.4f | Mode: %s", sharpe(bh_r), sharpe(pers_r), holdout_mode)


if __name__ == "__main__":
    main()
