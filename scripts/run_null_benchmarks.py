#!/usr/bin/env python
"""B7: End-to-end null benchmarks pipeline.

Runs three null models on the trainable period, builds a StrategyComparison,
renders a full report, and writes structured artifacts with manifest.json.

Usage:
    python scripts/run_null_benchmarks.py

Outputs:
    reports/null_benchmarks_<run_hash>.md  (+ PNGs)
    data/results/null_benchmarks_<run_hash>/
        manifest.json
        results/buy_and_hold.parquet + .meta.json
        results/vol_target_BH.parquet + .meta.json
        results/persistence_5d.parquet + .meta.json
        comparison.json
        cost_sweep/vol_target_BH_bps{0,5,10,25}.parquet + .meta.json
        regime_metrics.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import uuid
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd  # noqa: E402

from spy_v2.config import BacktestConfig, StrategyConfig  # noqa: E402
from spy_v2.data import load_clean_panel  # noqa: E402
from spy_v2.evaluation import (  # noqa: E402
    compare_against_benchmark,
    compute_metrics,
    metrics_by_regime,
)
from spy_v2.features.regimes import compute_regimes  # noqa: E402
from spy_v2.nulls import (  # noqa: E402
    null_buy_and_hold,
    null_persistence,
    null_vol_targeted_buy_and_hold,
)
from spy_v2.reporting import ReportInputs, render_report  # noqa: E402
from spy_v2.strategy import backtest, backtest_from_weights  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_COMPARISON_NOTE = (
    "**Comparison context.** The benchmark slot in this table is vol-targeted "
    "buy-and-hold SPY, which is the eventual headline benchmark for the project. "
    "In Phase B (this report), no ML strategy exists yet, so the challengers are "
    "simpler nulls. A negative Sharpe-difference for unleveraged buy-and-hold "
    "versus vol-targeted buy-and-hold is the expected pattern — it indicates that "
    "vol targeting improves risk-adjusted performance over raw buy-and-hold over "
    "the trainable period. In the Phase F final report, the ML strategy will appear "
    "as a challenger to vol-targeted BH; the comparison structure (benchmark slot + "
    "challengers list) is identical."
)

_NOTES = (
    "Turnover-matched random null was not exercised in this Phase B report; "
    "Phase E consumes it to evaluate the ML strategy's Sharpe percentile within "
    "the random-path Sharpe distribution.\n\n"
    "Calibration diagrams were not produced in this Phase B report; "
    "Phase E populates them when real model predictions are available."
)

_HOLDOUT_LOG = REPO_ROOT / "data" / "results" / "holdout_access.log"
_V3_HOLDOUT_LOG = REPO_ROOT / "data" / "results" / "holdout_access_v3.log"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_manifest(artifact_dir: Path) -> dict:
    files = {}
    for p in sorted(artifact_dir.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            rel = p.relative_to(artifact_dir).as_posix()
            files[rel] = _sha256_file(p)
    return files


def _load_panel() -> pd.DataFrame:
    clean_dir = REPO_ROOT / "data" / "clean"
    jsons = sorted(clean_dir.glob("panel_*.json"))
    if not jsons:
        raise FileNotFoundError("No clean panel found. Run `python scripts/build_clean.py` first.")
    # Take most recently modified
    sidecar = json.loads(max(jsons, key=lambda p: p.stat().st_mtime).read_text())
    config_hash = sidecar["config_hash"]
    return load_clean_panel(clean_dir, config_hash)


def _load_panel_v3() -> pd.DataFrame:
    """Load the V3 clean panel from data/clean/v3/."""
    from spy_v2.data_v3 import load_clean_panel_v3  # noqa: PLC0415

    clean_dir = REPO_ROOT / "data" / "clean" / "v3"
    jsons = sorted(clean_dir.glob("panel_*.json"))
    if not jsons:
        raise FileNotFoundError("No V3 clean panel found. Run `python scripts/build_clean.py --config v3` first.")
    sidecar = json.loads(max(jsons, key=lambda p: p.stat().st_mtime).read_text())
    config_hash = sidecar["config_hash"]
    return load_clean_panel_v3(clean_dir, config_hash)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="",
        help="Config subdirectory (e.g. 'v3'). Default: V2.",
    )
    args = parser.parse_args()
    is_v3 = args.config == "v3"

    run_hash = hashlib.sha256(str(uuid.uuid4()).encode()).hexdigest()[:12]
    print(f"[run_null_benchmarks] run_hash={run_hash}  config={'v3' if is_v3 else 'v2'}")

    # --- Guard: holdout logs must not change ---
    holdout_log_before = _HOLDOUT_LOG.read_text() if _HOLDOUT_LOG.exists() else ""
    v3_holdout_log_before = _V3_HOLDOUT_LOG.read_text() if _V3_HOLDOUT_LOG.exists() else ""

    # --- 1. Load clean panel (training window only, holdout excluded by build_clean) ---
    print("[1/10] Loading clean panel...")
    if is_v3:
        panel = _load_panel_v3()
        holdout_start = date(2017, 1, 1)
        artifact_base = REPO_ROOT / "data" / "results" / "v3"
    else:
        panel = _load_panel()
        holdout_start = date(2025, 10, 1)
        artifact_base = REPO_ROOT / "data" / "results"
    print(f"       Panel: {panel.index[0].date()} to {panel.index[-1].date()}, {len(panel)} rows")

    if panel.index[-1].date() >= holdout_start:
        raise RuntimeError(f"Panel extends into holdout! Last row: {panel.index[-1].date()}")

    # --- 2. Build strategy config and signals ---
    print("[2/10] Generating null signals...")
    strat_cfg = StrategyConfig()
    bt_cfg_0 = BacktestConfig(roundtrip_bps=0.0, initial_capital=1.0)
    bt_cfg_5 = BacktestConfig(roundtrip_bps=5.0, initial_capital=1.0)

    sig_bh = null_buy_and_hold(panel)
    sig_vtbh = null_vol_targeted_buy_and_hold(panel, strat_cfg)
    sig_pers = null_persistence(panel, lookback_days=5)

    # --- 3. Backtest each null ---
    print("[3/10] Backtesting nulls...")
    r_bh = backtest_from_weights(sig_bh, panel, bt_cfg_0, label="buy_and_hold")
    r_vtbh = backtest(sig_vtbh, panel, strat_cfg, bt_cfg_5, label="vol_target_BH")
    r_pers = backtest(sig_pers, panel, strat_cfg, bt_cfg_5, label="persistence_5d")

    # --- 4. StrategyComparison (vol-targeted BH as benchmark) ---
    print("[4/10] Building StrategyComparison...")
    comparison = compare_against_benchmark(
        r_vtbh,
        [r_bh, r_pers],
        expected_block_length=10,
        n_resamples=10_000,
        alpha=0.05,
        seed=2026,
    )

    # --- 5. Cost sweep on vol-targeted BH ---
    print("[5/10] Running cost sweep...")
    cost_sweep_results = []
    for bps in [0, 5, 10, 25]:
        r = backtest(
            sig_vtbh,
            panel,
            strat_cfg,
            BacktestConfig(roundtrip_bps=float(bps), initial_capital=1.0),
            label=f"vol_target_BH_bps{bps}",
        )
        cost_sweep_results.append(r)

    # --- 6. Regime analysis ---
    print("[6/10] Computing regime metrics...")
    regimes = compute_regimes(panel, {"regime_all": {"type": "vix_tercile"}})
    vtbh_regime_metrics = metrics_by_regime(r_vtbh, regimes, "regime_all")

    # --- 7. Calibration omitted ---

    # --- 8. Build ReportInputs ---
    print("[8/10] Building report inputs...")
    mp_bh = compute_metrics(r_bh)
    mp_vtbh = compute_metrics(r_vtbh)
    mp_pers = compute_metrics(r_pers)
    period_start = panel.index[0].date()
    period_end = panel.index[-1].date()

    title = "Phase B3 V3 Null Benchmarks Report" if is_v3 else "Phase B Null Benchmarks Report"
    report_inputs = ReportInputs(
        title=title,
        period=(period_start, period_end),
        results=[r_bh, r_vtbh, r_pers],
        metrics=[mp_bh, mp_vtbh, mp_pers],
        comparison=comparison,
        comparison_note=_COMPARISON_NOTE,
        by_regime={"vol_target_BH": vtbh_regime_metrics},
        cost_sweep=cost_sweep_results,
        calibration=None,
        notes=_NOTES,
    )

    # --- 9. Render report ---
    print("[9/10] Rendering report...")
    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)
    prefix = "null_benchmarks_v3" if is_v3 else "null_benchmarks"
    report_path = render_report(report_inputs, reports_dir, f"{prefix}_{run_hash}")
    print(f"       Report: {report_path}")

    # --- 10. Write structured artifacts ---
    print("[10/10] Writing artifacts...")
    artifact_dir = artifact_base / f"null_benchmarks_{run_hash}"
    results_dir = artifact_dir / "results"
    cost_sweep_dir = artifact_dir / "cost_sweep"
    results_dir.mkdir(parents=True, exist_ok=True)
    cost_sweep_dir.mkdir(parents=True, exist_ok=True)

    r_bh.to_parquet(results_dir / "buy_and_hold.parquet")
    r_vtbh.to_parquet(results_dir / "vol_target_BH.parquet")
    r_pers.to_parquet(results_dir / "persistence_5d.parquet")

    comparison.to_json(artifact_dir / "comparison.json")

    for r in cost_sweep_results:
        bps = r.meta.get("roundtrip_bps", 0)
        bps_int = int(bps)
        r.to_parquet(cost_sweep_dir / f"vol_target_BH_bps{bps_int}.parquet")

    regime_out = {
        regime: {
            "label": mp.label,
            "sharpe": mp.sharpe,
            "ann_return": mp.ann_return,
            "ann_vol": mp.ann_vol,
            "max_drawdown": mp.max_drawdown,
            "n_days": mp.n_days,
        }
        for regime, mp in vtbh_regime_metrics.items()
    }
    (artifact_dir / "regime_metrics.json").write_text(json.dumps(regime_out, indent=2), encoding="utf-8")

    manifest = _build_manifest(artifact_dir)
    (artifact_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"       Artifact dir: {artifact_dir}")
    print(f"       Manifest: {len(manifest)} files")

    # --- Guard: holdout logs must not have changed ---
    holdout_log_after = _HOLDOUT_LOG.read_text() if _HOLDOUT_LOG.exists() else ""
    assert (
        holdout_log_before == holdout_log_after
    ), "CRITICAL: holdout_access.log (V2) changed during run_null_benchmarks!"

    v3_holdout_log_after = _V3_HOLDOUT_LOG.read_text() if _V3_HOLDOUT_LOG.exists() else ""
    assert (
        v3_holdout_log_before == v3_holdout_log_after
    ), "CRITICAL: holdout_access_v3.log changed during run_null_benchmarks!"

    # --- Sanity checks ---
    print("\n[Sanity checks]")
    mp = mp_vtbh
    sharpe_min = -3.0 if is_v3 else -2.0
    assert sharpe_min < mp.sharpe < 4, f"vol_target_BH Sharpe {mp.sharpe:.3f} out of range [{sharpe_min}, 4]"
    assert 0.05 < mp.ann_vol < 0.20, f"vol_target_BH ann_vol {mp.ann_vol:.3f} out of range [0.05, 0.20]"
    print(f"  vol_target_BH Sharpe:   {mp.sharpe:.3f}")
    print(f"  vol_target_BH Ann. Vol: {mp.ann_vol:.3f}")
    print(f"  buy_and_hold Sharpe:    {mp_bh.sharpe:.3f}")
    print(f"  buy_and_hold Ann. Vol:  {mp_bh.ann_vol:.3f}")
    print(f"  persistence Sharpe:     {mp_pers.sharpe:.3f}")

    print(f"\n[DONE] run_hash={run_hash}")
    print(f"       Report: {report_path}")
    print(f"       Artifacts: {artifact_dir}")


if __name__ == "__main__":
    main()
