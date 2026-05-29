#!/usr/bin/env python
"""F3-2: Run the V3 final holdout evaluation exactly once.

Reads:  state/final_model_freeze_v3.json   (must exist)
        config/v3/bootstrap.yaml
        config/v3/strategy.yaml

Writes: data/results/v3/final_holdout/final_holdout_v3.meta.json
        data/results/v3/final_holdout/final_holdout_v3_bh_backtest.parquet
        data/results/v3/final_holdout/final_holdout_v3_persistence_backtest.parquet
        state/holdout_access_v3.lock

Refuses to run:
  - without state/final_model_freeze_v3.json
  - a second time (state/holdout_access_v3.lock already exists)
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
from spy_v2.final_holdout_v3 import execute_final_holdout_v3  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)

_V3_HOLDOUT_START = "2017-01-01"
_V3_HOLDOUT_END = "2020-03-26"


def main() -> None:
    freeze_path = REPO_ROOT / "state" / "final_model_freeze_v3.json"
    if not freeze_path.exists():
        logger.error("state/final_model_freeze_v3.json not found — run run_phase_f3_freeze.py first")
        sys.exit(1)
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    logger.info("Loaded V3 freeze: status=%s mode=%s", freeze["deployment_status"], freeze["holdout_mode"])

    lock_path = REPO_ROOT / "state" / "holdout_access_v3.lock"
    if lock_path.exists():
        logger.error(
            "state/holdout_access_v3.lock exists — V3 final holdout already executed. "
            "This script may not be run a second time."
        )
        sys.exit(1)

    cfg = load_config(REPO_ROOT / "config" / "v3")
    bs_cfg = yaml.safe_load((REPO_ROOT / "config" / "v3" / "bootstrap.yaml").read_text(encoding="utf-8"))

    out_dir = REPO_ROOT / "data" / "results" / "v3" / "final_holdout"
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Executing V3 final holdout (benchmark_only_audit) ...")
    try:
        result = execute_final_holdout_v3(
            freeze=freeze,
            strat_cfg=cfg.strategy,
            bs_cfg=bs_cfg,
            holdout_start=_V3_HOLDOUT_START,
            holdout_end=_V3_HOLDOUT_END,
        )
    except RuntimeError as exc:
        logger.error("V3 holdout execution failed: %s", exc)
        sys.exit(1)

    bh_path = out_dir / "final_holdout_v3_bh_backtest.parquet"
    result.bh_backtest.to_parquet(bh_path)
    logger.info("Wrote %s", bh_path.name)

    pers_path = out_dir / "final_holdout_v3_persistence_backtest.parquet"
    result.persistence_backtest.to_parquet(pers_path)
    logger.info("Wrote %s", pers_path.name)

    meta_path = out_dir / "final_holdout_v3.meta.json"
    meta_path.write_text(json.dumps(result.meta, indent=2, default=str), encoding="utf-8")
    logger.info("Wrote %s", meta_path.name)

    logger.info("=== V3 Final Holdout Complete ===")
    logger.info(
        "Mode: %s | BH Sharpe: %.4f | Persistence Sharpe: %.4f",
        result.holdout_mode,
        result.meta.get("bh_sharpe", float("nan")),
        result.meta.get("persistence_null_sharpe", float("nan")),
    )
    logger.info("V3 BENCHMARK ONLY AUDIT — no ML deployment claim")


if __name__ == "__main__":
    main()
