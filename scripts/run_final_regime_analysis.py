#!/usr/bin/env python
"""F5: Regime-conditional final holdout evaluation.

Bucket rules:
  n >= 30: full metrics (Sharpe, hit rate, mean return)
  15 <= n < 30: descriptive only, low confidence
  n < 15: suppress metrics

Phase E validation regime results appear in a clearly separated subsection.

Writes:
  data/results/final_holdout/regime_metrics.json
  reports/final_regime_analysis.md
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
from spy_v2.ingest import load_raw  # noqa: E402
from spy_v2.pipeline import _compute_features, _load_pre_window_peak  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

_FULL_METRICS_MIN = 30
_DESCRIPTIVE_MIN = 15


def _load_holdout_backtest() -> pd.DataFrame:
    fh_dir = REPO_ROOT / "data" / "results" / "final_holdout"
    bt = pd.read_parquet(fh_dir / "final_holdout_backtest.parquet")
    if "date" in bt.columns:
        bt = bt.set_index("date")
    bt.index = pd.to_datetime(bt.index)
    return bt


def _load_bh_backtest() -> pd.DataFrame:
    fh_dir = REPO_ROOT / "data" / "results" / "final_holdout"
    path = fh_dir / "final_holdout_bh_backtest.parquet"
    if not path.exists():
        return _load_holdout_backtest()
    bt = pd.read_parquet(path)
    if "date" in bt.columns:
        bt = bt.set_index("date")
    bt.index = pd.to_datetime(bt.index)
    return bt


def _build_regime_labels(holdout_idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Build regime labels for holdout dates using Phase C feature functions."""
    config_dir = REPO_ROOT / "config"
    pre_window_peak = _load_pre_window_peak(config_dir)

    # Load training + holdout SPY data
    spy_raw = load_raw("spy")
    spy_raw.index = pd.to_datetime(spy_raw.index).normalize()

    combined_panel = pd.DataFrame(
        {
            "spy_open": spy_raw["Open"],
            "spy_close": spy_raw["Close"],
            "spy_volume": spy_raw["Volume"],
            "spy_high": spy_raw["High"],
            "spy_low": spy_raw["Low"],
            "vix_close": 0.0,
            "uso_close": 0.0,
            "move_close": 0.0,
            "tlt_close": 0.0,
        }
    )
    combined_panel = combined_panel[~combined_panel.index.duplicated(keep="last")]

    feat_df = _compute_features(combined_panel, pre_window_peak)

    # Extract regime columns
    regime_cols = ["spy_trend", "crisis_regime"]
    available = [c for c in regime_cols if c in feat_df.columns]
    return feat_df[available].reindex(holdout_idx)


def _bucket_metrics(returns: pd.Series, label: str) -> dict:
    r = returns.dropna()
    n = len(r)
    if n < _DESCRIPTIVE_MIN:
        return {"n": n, "suppressed": True, "reason": f"n={n} < {_DESCRIPTIVE_MIN}"}
    if n < _FULL_METRICS_MIN:
        return {
            "n": n,
            "low_confidence": True,
            "mean_return": float(r.mean()),
            "hit_rate": float((r > 0).mean()),
        }
    return {
        "n": n,
        "sharpe": float(sharpe(r)),
        "mean_return": float(r.mean()),
        "hit_rate": float((r > 0).mean()),
        "max_drawdown": float(_max_dd(r)),
    }


def _max_dd(r: pd.Series) -> float:
    cum = (1 + r).cumprod()
    peak = cum.cummax()
    return float(((cum - peak) / peak).min())


def _get_returns(bt: pd.DataFrame) -> pd.Series:
    for col in ("net_returns", "returns", "net_return"):
        if col in bt.columns:
            return bt[col]
    return bt.iloc[:, 0]


def main() -> None:
    fh_dir = REPO_ROOT / "data" / "results" / "final_holdout"
    if not fh_dir.exists() or not (fh_dir / "final_holdout_backtest.parquet").exists():
        logger.error("Holdout artifacts not found — run run_final_holdout.py first")
        sys.exit(1)

    meta = json.loads((fh_dir / "final_holdout.meta.json").read_text(encoding="utf-8"))
    ml_exists = meta.get("ml_predictions_exist", False)

    bt_ml = _load_holdout_backtest()
    bt_bh = _load_bh_backtest()
    ml_returns = _get_returns(bt_ml)
    bh_returns = _get_returns(bt_bh)
    holdout_idx = bt_bh.index

    logger.info("Building regime labels for %d holdout days ...", len(holdout_idx))
    regimes = _build_regime_labels(holdout_idx)

    all_metrics: dict = {
        "holdout_mode": meta["holdout_mode"],
        "ml_predictions_exist": ml_exists,
        "n_total_holdout_days": len(holdout_idx),
        "regimes": {},
    }

    # ---- Crisis regime bucket ----
    if "crisis_regime" in regimes.columns:
        crisis_flag = regimes["crisis_regime"].astype(float)
        crisis_days = crisis_flag[crisis_flag == 1].index
        non_crisis_days = crisis_flag[crisis_flag == 0].index

        for bucket_name, idx in [("crisis", crisis_days), ("non_crisis", non_crisis_days)]:
            bh_bucket = bh_returns.reindex(idx).dropna()
            ml_bucket = ml_returns.reindex(idx).dropna() if ml_exists else pd.Series(dtype=float)

            bucket_entry: dict = {"bh": _bucket_metrics(bh_bucket, bucket_name)}
            if ml_exists:
                bucket_entry["ml"] = _bucket_metrics(ml_bucket, bucket_name)

            if bucket_name == "crisis" and len(crisis_days) < _FULL_METRICS_MIN:
                bucket_entry["note"] = "Holdout crisis-regime sample was insufficient for reliable estimation."

            all_metrics["regimes"][bucket_name] = bucket_entry
        logger.info("Crisis days: %d | Non-crisis days: %d", len(crisis_days), len(non_crisis_days))

    # ---- SPY trend bucket ----
    if "spy_trend" in regimes.columns:
        trend = regimes["spy_trend"]
        for regime_val in ["bull", "bear", "unknown"]:
            idx = trend[trend == regime_val].index
            if len(idx) == 0:
                continue
            bh_bucket = bh_returns.reindex(idx).dropna()
            ml_bucket = ml_returns.reindex(idx).dropna() if ml_exists else pd.Series(dtype=float)
            bucket_entry = {"bh": _bucket_metrics(bh_bucket, regime_val)}
            if ml_exists:
                bucket_entry["ml"] = _bucket_metrics(ml_bucket, regime_val)
            all_metrics["regimes"][f"trend_{regime_val}"] = bucket_entry
            logger.info("Trend '%s': %d days", regime_val, len(idx))

    # Write JSON
    out_path = fh_dir / "regime_metrics.json"
    out_path.write_text(json.dumps(all_metrics, indent=2, default=str), encoding="utf-8")
    logger.info("Wrote regime_metrics.json")

    _write_report(all_metrics, meta)
    logger.info("Wrote reports/final_regime_analysis.md")


def _fmt(v) -> str:
    if v is None:
        return "N/A"
    try:
        f = float(v)
        if np.isnan(f):
            return "N/A"
        return f"{f:.4f}"
    except (TypeError, ValueError):
        return str(v)


def _write_report(metrics: dict, meta: dict) -> None:
    holdout_mode = metrics["holdout_mode"]
    ml_exists = metrics["ml_predictions_exist"]
    n_total = metrics["n_total_holdout_days"]
    regimes = metrics["regimes"]

    rows_md = ""
    for bucket, data in regimes.items():
        bh_m = data.get("bh", {})
        ml_m = data.get("ml", {}) if ml_exists else {}
        n = bh_m.get("n", 0)
        note = data.get("note", "")
        suppressed = bh_m.get("suppressed", False)
        low_conf = bh_m.get("low_confidence", False)

        conf_tag = " *(suppressed)*" if suppressed else (" *(low confidence)*" if low_conf else "")
        if suppressed:
            rows_md += f"| {bucket} | {n} | — | — | — | — | — |{conf_tag}\n"
        else:
            bh_sr = _fmt(bh_m.get("sharpe")) if not low_conf else "—"
            ml_sr = (
                _fmt(ml_m.get("sharpe"))
                if (ml_exists and not ml_m.get("low_confidence") and not ml_m.get("suppressed"))
                else "—"
            )
            bh_hr = _fmt(bh_m.get("hit_rate"))
            ml_hr = _fmt(ml_m.get("hit_rate")) if ml_exists else "—"
            rows_md += f"| {bucket} | {n} | {bh_sr} | {ml_sr} | {bh_hr} | {ml_hr} | {note} |\n"

    crisis_note = ""
    if "crisis" in regimes:
        crisis_n = regimes["crisis"].get("bh", {}).get("n", 0)
        if crisis_n < _FULL_METRICS_MIN:
            crisis_note = f"\n> **Note:** Holdout crisis-regime sample was insufficient for reliable estimation (n={crisis_n} < {_FULL_METRICS_MIN}).\n"

    report = f"""# Final Regime Analysis

**Holdout mode:** `{holdout_mode}` | **N holdout days:** {n_total}

## Final Holdout Regime Results

Bucket thresholds: n ≥ {_FULL_METRICS_MIN} → full metrics; {_DESCRIPTIVE_MIN} ≤ n < {_FULL_METRICS_MIN} → descriptive only; n < {_DESCRIPTIVE_MIN} → suppressed.
{crisis_note}
| Regime | N | BH Sharpe | ML Sharpe | BH Hit Rate | ML Hit Rate | Notes |
|--------|---|-----------|-----------|-------------|-------------|-------|
{rows_md}
## Supplementary Validation-Period Regime Evidence

The following regime evidence is from the **Phase E validation period** (2020-03-27 to 2025-09-30),
not the final holdout. It is presented separately to avoid mixing in-sample evidence with holdout results.

Phase E walk-forward OOS predictions span ~13 folds covering the trainable window. Regime-conditional
performance during this period is available in `data/results/phase_e/comparisons/` and the
Phase E validation report (`reports/phase_e_validation_report.md`).

Key Phase E finding: H1 (technical × logistic regression) showed positive ΔSharpe (1.16)
vs vol-targeted buy-and-hold at 10 bps, with random null percentile 99.9%.
Bootstrap CI lower was wide negative (−5.83), indicating limited statistical power over
the 745 OOS days available. This is consistent with requiring ~0.4–0.5 ΔSharpe to clear
a strict 95% CI under normal market Sharpe levels.

## Methodology Notes

- Regime labels computed using Phase C feature functions (crisis_regime, spy_trend).
- No holdout regime EDA was conducted before Phase F2 execution.
- Phase E and holdout regime results are reported in separate sections.
"""
    (REPO_ROOT / "reports" / "final_regime_analysis.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
