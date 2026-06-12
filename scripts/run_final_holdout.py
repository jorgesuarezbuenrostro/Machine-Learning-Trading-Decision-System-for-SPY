#!/usr/bin/env python
"""
Phase F: Run the final holdout evaluation exactly once.

This script performs the final out-of-sample validation
using the locked holdout dataset.

The objective is to evaluate whether model performance
observed during development remains robust on unseen data.

Outputs:
    reports/final_holdout_report.md
    data/results/phase_f/

Reads:
    state/final_model_freeze.json   (must exist)
    config/bootstrap.yaml
    config/thresholds.yaml
    config/validation.yaml

Writes:
    data/results/final_holdout/final_holdout_predictions.parquet
    data/results/final_holdout/final_holdout_backtest.parquet
    data/results/final_holdout/final_holdout.meta.json
    state/holdout_access.lock

Refuses to run:
  - without state/final_model_freeze.json
  - a second time (state/holdout_access.lock already exists)
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.config import load_config  # noqa: E402
from spy_v2.final_holdout import execute_final_holdout  # noqa: E402
from spy_v2.integrity import HoldoutAlreadyTouchedError  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    # Guard 1: freeze must exist
    freeze_path = REPO_ROOT / "state" / "final_model_freeze.json"
    if not freeze_path.exists():
        logger.error("state/final_model_freeze.json not found — run run_phase_f_freeze.py first")
        sys.exit(1)
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    logger.info("Loaded freeze: status=%s mode=%s", freeze["deployment_status"], freeze["holdout_mode"])

    # Guard 2: lock file must not exist
    lock_path = REPO_ROOT / "state" / "holdout_access.lock"
    if lock_path.exists():
        logger.error(
            "state/holdout_access.lock exists — final holdout already executed. "
            "This script may not be run a second time."
        )
        sys.exit(1)

    cfg = load_config(REPO_ROOT / "config")
    bs_cfg = yaml.safe_load((REPO_ROOT / "config" / "bootstrap.yaml").read_text(encoding="utf-8"))
    thr_cfg = yaml.safe_load((REPO_ROOT / "config" / "thresholds.yaml").read_text(encoding="utf-8"))
    val_cfg = yaml.safe_load((REPO_ROOT / "config" / "validation.yaml").read_text(encoding="utf-8"))

    out_dir = REPO_ROOT / "data" / "results" / "final_holdout"
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Executing final holdout (look_once protected) ...")
    try:
        result = execute_final_holdout(freeze, cfg, bs_cfg, thr_cfg, val_cfg)
    except HoldoutAlreadyTouchedError as exc:
        logger.error("Holdout already accessed: %s", exc)
        sys.exit(1)

    # Write predictions (may be None for benchmark_only_audit)
    if result.predictions is not None:
        pred_path = out_dir / "final_holdout_predictions.parquet"
        result.predictions.to_parquet(pred_path, index=False)
        logger.info("Wrote %s (%d rows)", pred_path.name, len(result.predictions))
    else:
        logger.info("No ML predictions (benchmark_only_audit mode)")

    # Write backtest
    bt_path = out_dir / "final_holdout_backtest.parquet"
    result.backtest.to_parquet(bt_path)
    logger.info("Wrote %s", bt_path.name)

    # Write vol-BH backtest
    if result.bh_backtest is not None:
        bh_path = out_dir / "final_holdout_bh_backtest.parquet"
        result.bh_backtest.to_parquet(bh_path)
        logger.info("Wrote %s", bh_path.name)

    # Write persistence null backtest
    if result.persistence_backtest is not None:
        pers_path = out_dir / "final_holdout_persistence_backtest.parquet"
        result.persistence_backtest.to_parquet(pers_path)
        logger.info("Wrote %s", pers_path.name)

    # Write meta
    meta_path = out_dir / "final_holdout.meta.json"
    meta_path.write_text(json.dumps(result.meta, indent=2, default=str), encoding="utf-8")
    logger.info("Wrote %s", meta_path.name)

    # Summary
    logger.info("=== Final Holdout Complete ===")
    logger.info(
        "Mode: %s | audit_only: %s | ML predictions: %s",
        result.holdout_mode,
        result.audit_only,
        result.ml_predictions_exist,
    )
    if result.ml_predictions_exist:
        logger.info(
            "ML Sharpe: %.4f | BH Sharpe: %.4f | ΔSharpe: %.4f",
            result.meta.get("ml_sharpe", float("nan")),
            result.meta.get("bh_sharpe", float("nan")),
            result.meta.get("delta_sharpe_vs_vol_bh", float("nan")),
        )
    if result.audit_only:
        logger.info("AUDIT ONLY — not a deployment claim")


if __name__ == "__main__":
    main()
