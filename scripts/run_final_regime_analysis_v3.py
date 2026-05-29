#!/usr/bin/env python
"""F3-5: V3 regime-conditional final holdout evaluation.

Uses V3 feature pipeline (pipeline_v3._compute_features_v3) to build regime
labels for the holdout period. V3 holdout covers:
  - 2018 vol spike (Feb-Mar 2018)
  - 2019 melt-up
  - COVID crash onset (Feb-Mar 2020)

Bucket rules:
  n >= 30: full metrics (Sharpe, hit_rate, mean_return, max_drawdown)
  15 <= n < 30: descriptive only (low confidence)
  n < 15: suppressed

Writes:
  data/results/v3/final_holdout/regime_metrics_v3.json
  reports/final_regime_analysis_v3.md
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.evaluation import sharpe  # noqa: E402
from spy_v2.ingest import load_raw  # noqa: E402
from spy_v2.pipeline_v3 import _compute_features_v3, _load_pre_window_peak_v3  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)

_FULL_METRICS_MIN = 30
_DESCRIPTIVE_MIN = 15


def _load_v3_bh_backtest() -> pd.DataFrame:
    fh_dir = REPO_ROOT / "data" / "results" / "v3" / "final_holdout"
    bt = pd.read_parquet(fh_dir / "final_holdout_v3_bh_backtest.parquet")
    if "date" in bt.columns:
        bt = bt.set_index("date")
    bt.index = pd.to_datetime(bt.index)
    return bt


def _get_returns(bt: pd.DataFrame) -> pd.Series:
    for col in ("net_returns", "returns", "net_return"):
        if col in bt.columns:
            return bt[col]
    return bt.iloc[:, 0]


def _build_v3_regime_labels(holdout_idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Build V3 regime labels for holdout dates using the V3 feature pipeline.

    Loads raw SPY and builds a panel with V3 required columns (non-SPY set to 0.0).
    Only crisis_regime and spy_trend are extracted from the result.
    """
    config_dir = REPO_ROOT / "config" / "v3"
    pre_window_peak = _load_pre_window_peak_v3(config_dir)

    spy_raw = load_raw("spy")
    spy_raw.index = pd.to_datetime(spy_raw.index).normalize()
    if spy_raw.index.tz is not None:
        spy_raw.index = spy_raw.index.tz_localize(None)

    panel = pd.DataFrame(
        {
            "spy_open": spy_raw["Open"],
            "spy_close": spy_raw["Close"],
            "spy_volume": spy_raw["Volume"],
            "spy_high": spy_raw.get("High", spy_raw["Close"]),
            "spy_low": spy_raw.get("Low", spy_raw["Close"]),
            "vix_close": 0.0,
            "qqq_close": 0.0,
            "oil_close": 0.0,
            "move_close": 0.0,
            "tlt_close": 0.0,
        }
    )
    panel = panel[~panel.index.duplicated(keep="last")]

    feat_df = _compute_features_v3(panel, pre_window_peak)
    regime_cols = ["spy_trend", "crisis_regime"]
    available = [c for c in regime_cols if c in feat_df.columns]
    return feat_df[available].reindex(holdout_idx)


def _bucket_metrics(returns: pd.Series) -> dict:
    r = returns.dropna()
    n = len(r)
    if n < _DESCRIPTIVE_MIN:
        return {"n": n, "suppressed": True, "reason": f"n={n} < {_DESCRIPTIVE_MIN}"}
    if n < _FULL_METRICS_MIN:
        return {"n": n, "low_confidence": True, "mean_return": float(r.mean()), "hit_rate": float((r > 0).mean())}
    cum = (1 + r).cumprod()
    mdd = float(((cum - cum.cummax()) / cum.cummax()).min())
    return {
        "n": n,
        "sharpe": float(sharpe(r)),
        "mean_return": float(r.mean()),
        "hit_rate": float((r > 0).mean()),
        "max_drawdown": mdd,
    }


def main() -> None:
    fh_dir = REPO_ROOT / "data" / "results" / "v3" / "final_holdout"
    if not fh_dir.exists() or not (fh_dir / "final_holdout_v3_bh_backtest.parquet").exists():
        logger.error("V3 holdout artifacts not found — run run_final_holdout_v3.py first")
        sys.exit(1)

    meta = json.loads((fh_dir / "final_holdout_v3.meta.json").read_text(encoding="utf-8"))
    bt_bh = _load_v3_bh_backtest()
    bh_returns = _get_returns(bt_bh)
    holdout_idx = bt_bh.index

    logger.info("Building V3 regime labels for %d holdout days ...", len(holdout_idx))
    regimes = _build_v3_regime_labels(holdout_idx)

    all_metrics: dict = {
        "holdout_mode": meta["holdout_mode"],
        "ml_predictions_exist": False,
        "n_total_holdout_days": len(holdout_idx),
        "regimes": {},
    }

    if "crisis_regime" in regimes.columns:
        crisis_flag = regimes["crisis_regime"].astype(float)
        crisis_days = crisis_flag[crisis_flag == 1].index
        non_crisis_days = crisis_flag[crisis_flag == 0].index

        for bucket_name, idx in [("crisis", crisis_days), ("non_crisis", non_crisis_days)]:
            bh_bucket = bh_returns.reindex(idx).dropna()
            entry: dict = {"bh": _bucket_metrics(bh_bucket)}
            if bucket_name == "crisis" and len(crisis_days) < _FULL_METRICS_MIN:
                entry["note"] = "Holdout crisis-regime sample was insufficient for reliable estimation."
            all_metrics["regimes"][bucket_name] = entry
        logger.info("Crisis days: %d | Non-crisis days: %d", len(crisis_days), len(non_crisis_days))

    if "spy_trend" in regimes.columns:
        trend = regimes["spy_trend"]
        for val in ["bull", "bear", "unknown"]:
            idx = trend[trend == val].index if val != "unknown" else trend[~trend.isin(["bull", "bear"])].index
            bh_bucket = bh_returns.reindex(idx).dropna()
            all_metrics["regimes"][f"trend_{val}"] = {"bh": _bucket_metrics(bh_bucket)}

    out_path = fh_dir / "regime_metrics_v3.json"
    out_path.write_text(json.dumps(all_metrics, indent=2, default=str), encoding="utf-8")
    logger.info("Wrote regime_metrics_v3.json")

    # Report
    def _fmt_bucket(entry: dict) -> str:
        bh = entry.get("bh", {})
        if bh.get("suppressed"):
            return f"n={bh['n']}: suppressed (insufficient data)"
        if bh.get("low_confidence"):
            return (
                f"n={bh['n']}: BH mean_return={bh['mean_return']:.4f}, hit_rate={bh['hit_rate']:.3f} (low confidence)"
            )
        return (
            f"n={bh['n']}: BH Sharpe={bh.get('sharpe', 'N/A')}, "
            f"mean_return={bh['mean_return']:.4f}, max_drawdown={bh.get('max_drawdown', 'N/A')}"
        )

    bucket_lines = "\n".join(
        f"**{k}**: {_fmt_bucket(v)}" + (f"\n> {v['note']}" if "note" in v else "")
        for k, v in all_metrics["regimes"].items()
    )

    report = f"""# V3 Final Regime Analysis

**Holdout:** {meta['holdout_start']} to {meta['holdout_end']} | N days: {len(holdout_idx)}
**Mode:** benchmark_only_audit — no ML predictions

> V3 holdout covers three distinct regimes:
> 2018 vol spike (Feb-Mar 2018), 2019 melt-up, COVID crash onset (Feb-Mar 2020).

## Regime Breakdown

Bucket rules: n >= 30: full metrics | 15 <= n < 30: descriptive | n < 15: suppressed.

{bucket_lines}

## Notes

- Regime labels computed using V3 feature pipeline (same algorithm as training period).
- Crisis regime uses dot-com peak from `config/v3/regimes.yaml` for the peak-to-trough-to-recovery algorithm.
- Phase E3 validation-period regime results are not included here (no ML predictions in F3).
"""
    (REPO_ROOT / "reports" / "final_regime_analysis_v3.md").write_text(report, encoding="utf-8")
    logger.info("Wrote reports/final_regime_analysis_v3.md")


if __name__ == "__main__":
    main()
