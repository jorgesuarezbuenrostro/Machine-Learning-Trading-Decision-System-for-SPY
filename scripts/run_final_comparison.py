#!/usr/bin/env python
"""F3: Final benchmark and significance comparison.

Reads:
    data/results/final_holdout/final_holdout.meta.json
    data/results/final_holdout/final_holdout_backtest.parquet
    data/results/final_holdout/final_holdout_bh_backtest.parquet
    data/results/final_holdout/final_holdout_persistence_backtest.parquet

Writes:
    data/results/final_holdout/final_comparison.json
    reports/final_comparison_summary.md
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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def _annualized_return(returns: pd.Series) -> float:
    r = returns.dropna()
    return float((1 + r).prod() ** (252 / len(r)) - 1) if len(r) > 0 else float("nan")


def _max_drawdown(returns: pd.Series) -> float:
    r = returns.dropna()
    if len(r) == 0:
        return float("nan")
    cum = (1 + r).cumprod()
    peak = cum.cummax()
    dd = (cum - peak) / peak
    return float(dd.min())


def main() -> None:
    fh_dir = REPO_ROOT / "data" / "results" / "final_holdout"
    if not fh_dir.exists():
        logger.error("final_holdout directory not found — run run_final_holdout.py first")
        sys.exit(1)

    meta_path = fh_dir / "final_holdout.meta.json"
    if not meta_path.exists():
        logger.error("final_holdout.meta.json not found — run run_final_holdout.py first")
        sys.exit(1)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    holdout_mode = meta["holdout_mode"]
    ml_predictions_exist = meta.get("ml_predictions_exist", False)
    deployment_claim_allowed = meta.get("deployment_claim_allowed", False)
    cost_bps = meta.get("cost_bps", 10)

    # Load backtest returns
    bt_path = fh_dir / "final_holdout_backtest.parquet"
    bh_path = fh_dir / "final_holdout_bh_backtest.parquet"
    pers_path = fh_dir / "final_holdout_persistence_backtest.parquet"

    bt_df = pd.read_parquet(bt_path) if bt_path.exists() else None
    bh_df = pd.read_parquet(bh_path) if bh_path.exists() else None
    pers_df = pd.read_parquet(pers_path) if pers_path.exists() else None

    def _returns(df: pd.DataFrame | None) -> pd.Series:
        if df is None:
            return pd.Series(dtype=float)
        for col in ("net_returns", "returns", "net_return", "return"):
            if col in df.columns:
                return df[col].dropna()
        return pd.Series(dtype=float)

    ml_returns = _returns(bt_df) if ml_predictions_exist else pd.Series(dtype=float)
    bh_returns = _returns(bh_df)
    pers_returns = _returns(pers_df)

    comparison: dict = {
        "holdout_mode": holdout_mode,
        "deployment_claim_allowed": deployment_claim_allowed,
        "cost_bps": cost_bps,
        "n_holdout_days": len(bh_returns),
    }

    # Buy-and-hold (vol-targeted) metrics
    bh_sharpe_val = sharpe(bh_returns)
    comparison["vol_bh"] = {
        "sharpe": bh_sharpe_val,
        "annualized_return": _annualized_return(bh_returns),
        "max_drawdown": _max_drawdown(bh_returns),
    }

    # Persistence null metrics
    pers_sharpe_val = sharpe(pers_returns)
    comparison["persistence_null"] = {
        "sharpe": pers_sharpe_val,
        "annualized_return": _annualized_return(pers_returns),
        "max_drawdown": _max_drawdown(pers_returns),
    }

    if ml_predictions_exist:
        ml_sharpe_val = sharpe(ml_returns)
        delta_sharpe = ml_sharpe_val - bh_sharpe_val
        comparison["ml_strategy"] = {
            "sharpe": ml_sharpe_val,
            "annualized_return": _annualized_return(ml_returns),
            "max_drawdown": _max_drawdown(ml_returns),
        }
        comparison["delta_sharpe_vs_vol_bh"] = delta_sharpe

        # Bootstrap from meta (already computed in F2)
        bs = meta.get("bootstrap", {})
        comparison["bootstrap"] = bs

        # Random null from meta
        rn = meta.get("random_null", {})
        comparison["random_null"] = rn

        # Significant improvement criteria
        ci_lower = bs.get("bootstrap_ci_lower_95", float("nan"))
        rand_pct = rn.get("ml_sharpe_percentile_in_random", float("nan"))
        ci_lower_f = float(ci_lower) if ci_lower is not None else float("nan")
        rand_pct_f = float(rand_pct) if rand_pct is not None else float("nan")

        significant_improvement = (
            not np.isnan(ci_lower_f) and ci_lower_f > 0 and not np.isnan(rand_pct_f) and rand_pct_f > 95
        )
        comparison["significant_improvement"] = significant_improvement

        logger.info(
            "ML Sharpe: %.4f | BH Sharpe: %.4f | ΔSharpe: %.4f",
            ml_sharpe_val,
            bh_sharpe_val,
            delta_sharpe,
        )
        logger.info("Bootstrap CI lower: %s | Random null pct: %s", ci_lower_f, rand_pct_f)
        logger.info("Significant improvement: %s", significant_improvement)

        if not deployment_claim_allowed:
            comparison["audit_only_note"] = "Audit-only — not a deployment claim."
    else:
        logger.info("No ML predictions (benchmark_only_audit). Comparing BH vs persistence null.")
        comparison["benchmark_only_note"] = (
            "benchmark_only_audit mode: no ML model. " "Comparing vol-targeted buy-and-hold vs persistence null only."
        )

    # Write comparison JSON
    cmp_path = fh_dir / "final_comparison.json"
    cmp_path.write_text(json.dumps(comparison, indent=2, default=str), encoding="utf-8")
    logger.info("Final comparison results saved to final_comparison.json")

    # Write summary report
    _write_report(comparison, ml_predictions_exist)
    logger.info("Final comparison summary report generated successfully")


def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "N/A"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def _write_report(comparison: dict, ml_predictions_exist: bool) -> None:
    holdout_mode = comparison["holdout_mode"]
    cost_bps = comparison.get("cost_bps", 10)
    n_days = comparison.get("n_holdout_days", "N/A")
    deployment_claim_allowed = comparison.get("deployment_claim_allowed", False)

    bh = comparison.get("vol_bh", {})
    pers = comparison.get("persistence_null", {})
    ml = comparison.get("ml_strategy", {})

    audit_note = ""
    if not deployment_claim_allowed and ml_predictions_exist:
        audit_note = "\n> **Audit-only, not a deployment claim.** The model did not meet all five deployment criteria in Phase E.\n"

    ml_rows = ""
    bootstrap_section = ""
    conclusion_text = ""

    if ml_predictions_exist:
        delta = comparison.get("delta_sharpe_vs_vol_bh", float("nan"))
        sig = comparison.get("significant_improvement", False)
        bs = comparison.get("bootstrap", {})
        rn = comparison.get("random_null", {})

        ml_rows = f"| ML strategy ({cost_bps} bps) | {_fmt(ml.get('sharpe'))} | {_fmt(ml.get('annualized_return'))} | {_fmt(ml.get('max_drawdown'))} |\n"

        ci_lo = _fmt(bs.get("bootstrap_ci_lower_95"))
        ci_hi = _fmt(bs.get("bootstrap_ci_upper_95"))
        p_val = _fmt(bs.get("two_sided_p_value"))
        rand_pct = _fmt(rn.get("ml_sharpe_percentile_in_random"))

        bootstrap_section = f"""
## Statistical Tests

| Test | Result |
|------|--------|
| ΔSharpe vs vol-BH | {_fmt(delta)} |
| Bootstrap 95% CI lower | {ci_lo} |
| Bootstrap 95% CI upper | {ci_hi} |
| Bootstrap two-sided p-value | {p_val} |
| Random null percentile | {rand_pct}% |
| Significant improvement | {"YES" if sig else "NO"} |

Significant improvement requires: CI lower > 0 AND random null pct > 95.
"""
        if sig and deployment_claim_allowed:
            conclusion_text = "**ML strategy shows statistically significant improvement** over vol-targeted buy-and-hold on the final holdout."
        elif sig:
            conclusion_text = "ML strategy shows statistically significant improvement on the holdout, but this is an **audit-only** result — not a deployment claim."
        elif _fmt(delta) != "N/A" and delta > 0:
            conclusion_text = f"ML strategy achieves positive ΔSharpe ({_fmt(delta)}) but does not meet the full significance criteria. Null result is confirmed."
        else:
            conclusion_text = "ML strategy does not outperform vol-targeted buy-and-hold on the final holdout. **Null result confirmed.**"
    else:
        conclusion_text = "Benchmark-only audit. No ML model was evaluated. Headline result: null."

    report = f"""# Final Comparison Summary

**Holdout mode:** `{holdout_mode}` | **Cost:** {cost_bps} bps | **N days:** {n_days}
{audit_note}
## Performance Table

| Strategy | Sharpe | Ann. Return | Max Drawdown |
|----------|--------|-------------|--------------|
| Vol-targeted buy-and-hold (0 bps) | {_fmt(bh.get('sharpe'))} | {_fmt(bh.get('annualized_return'))} | {_fmt(bh.get('max_drawdown'))} |
{ml_rows}| Persistence null ({cost_bps} bps) | {_fmt(pers.get('sharpe'))} | {_fmt(pers.get('annualized_return'))} | {_fmt(pers.get('max_drawdown'))} |

{bootstrap_section}
## Conclusion

{conclusion_text}
"""
    (REPO_ROOT / "reports" / "final_comparison_summary.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
