#!/usr/bin/env python
"""E7: Run the full pre-registered experiment matrix.

Usage:
    python scripts/run_experiment_matrix.py [--skip-predictions] [--skip-backtests]

Iterates over all cells in config/experiment_matrix.yaml.
For each active headline cell:
  - Generates OOS predictions (calls run_walk_forward_predictions logic)
  - Runs backtests and null comparisons
  - Records status: completed / skipped_sentiment_not_approved / skipped_runtime_error

Writes:
    data/results/phase_e/matrix_<run_hash>/manifest.json
    data/results/phase_e/matrix_<run_hash>/summary.csv
"""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def _run_hash() -> str:
    now = datetime.now(UTC).isoformat(timespec="seconds")
    return hashlib.sha256(now.encode()).hexdigest()[:12]


def _run_predictions_for_cell(cell: dict, output_dir: Path) -> str:
    """Run predictions for one cell. Returns status string."""
    if cell["status"] != "active":
        return cell["status"]

    model = cell["model"]
    feature_set = cell["feature_set"]

    if model in ("persistence_null", "turnover_matched_random_null"):
        return "completed_null"

    # Check if predictions already exist
    pred_file = output_dir.parent / f"predictions_{feature_set}__{model}.parquet"
    if pred_file.exists():
        logger.info("Predictions already exist for %s × %s — skipping", feature_set, model)
        return "completed"

    try:
        result = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "run_walk_forward_predictions.py"),
                "--feature-set",
                feature_set,
                "--model",
                model,
            ],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
            timeout=3600,
        )
        if result.returncode == 0:
            return "completed"
        else:
            logger.error("Predictions FAILED for %s × %s:\n%s", feature_set, model, result.stderr[-500:])
            return "skipped_runtime_error"
    except Exception as exc:
        logger.error("Predictions ERROR for %s × %s: %s", feature_set, model, exc)
        return "skipped_runtime_error"


def _run_backtests_for_cell(cell: dict, output_dir: Path) -> str:
    """Run backtests for one completed cell."""
    model = cell["model"]
    feature_set = cell["feature_set"]

    if model in ("persistence_null", "turnover_matched_random_null"):
        return "completed_null"

    cmp_file = output_dir.parent / "comparisons" / f"{feature_set}__{model}.json"
    if cmp_file.exists():
        return "completed"

    try:
        result = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "run_phase_e_backtests.py")],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
            timeout=3600,
        )
        if result.returncode == 0:
            return "completed"
        else:
            logger.warning("Backtests failed for %s × %s", feature_set, model)
            return "skipped_runtime_error"
    except Exception as exc:
        logger.warning("Backtests error for %s × %s: %s", feature_set, model, exc)
        return "skipped_runtime_error"


def main() -> None:
    import argparse  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-predictions", action="store_true")
    parser.add_argument("--skip-backtests", action="store_true")
    args = parser.parse_args()

    em = yaml.safe_load((REPO_ROOT / "config" / "experiment_matrix.yaml").read_text(encoding="utf-8"))

    run_id = _run_hash()
    phase_e_dir = REPO_ROOT / "data" / "results" / "phase_e"
    matrix_dir = phase_e_dir / f"matrix_{run_id}"
    matrix_dir.mkdir(parents=True, exist_ok=True)
    bt_dir = phase_e_dir / "backtests"
    bt_dir.mkdir(parents=True, exist_ok=True)

    manifest_entries = []
    summary_rows = []

    # ---- Headline cells ----
    for cell in em["cells"]:
        cell_id = cell["cell_id"]
        cell_status = cell["status"]
        model = cell["model"]
        feature_set = cell["feature_set"]

        logger.info("=== Cell %s: %s × %s [%s] ===", cell_id, feature_set, model, cell_status)

        if cell_status != "active":
            manifest_entries.append(
                {
                    "cell_id": cell_id,
                    "feature_set": feature_set,
                    "model": model,
                    "run_status": cell_status,
                }
            )
            summary_rows.append(
                {
                    "cell_id": cell_id,
                    "feature_set": feature_set,
                    "model": model,
                    "status": cell_status,
                    "sharpe_10bps": None,
                    "sharpe_delta_10bps": None,
                }
            )
            continue

        # Run predictions
        pred_status = "skipped_by_flag"
        if not args.skip_predictions:
            pred_status = _run_predictions_for_cell(cell, matrix_dir)

        # Run backtests
        bt_status = "skipped_by_flag"
        if not args.skip_backtests and pred_status in ("completed", "completed_null"):
            bt_status = _run_backtests_for_cell(cell, matrix_dir)

        # Read comparison if available
        sharpe_10bps = None
        sharpe_delta = None
        cmp_path = phase_e_dir / "comparisons" / f"{feature_set}__{model}.json"
        if cmp_path.exists():
            try:
                cmp = json.loads(cmp_path.read_text(encoding="utf-8"))
                sharpe_10bps = cmp.get("ml_sharpe_by_cost", {}).get("10bps")
                sharpe_delta = cmp.get("sharpe_delta_10bps_vs_vol_bh")
            except Exception:
                pass

        final_status = "completed" if pred_status in ("completed", "completed_null") else pred_status

        manifest_entries.append(
            {
                "cell_id": cell_id,
                "feature_set": feature_set,
                "model": model,
                "run_status": final_status,
                "prediction_status": pred_status,
                "backtest_status": bt_status,
            }
        )
        summary_rows.append(
            {
                "cell_id": cell_id,
                "feature_set": feature_set,
                "model": model,
                "status": final_status,
                "sharpe_10bps": sharpe_10bps,
                "sharpe_delta_10bps": sharpe_delta,
            }
        )

    # ---- Ablation cells ----
    for abl in em.get("ablations", []):
        abl_id = abl["cell_id"]
        abl_status = abl["status"]
        manifest_entries.append(
            {
                "cell_id": abl_id,
                "ablation_type": abl["ablation_type"],
                "run_status": abl_status if abl_status != "active" else "pending_ablation",
            }
        )

    # ---- Write manifest ----
    manifest = {
        "run_id": run_id,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sentiment_approved": em.get("_sentiment_approved", False),
        "cells": manifest_entries,
    }

    # Verify no Reddit in active headline cells
    reddit_active = [
        e
        for e in manifest_entries
        if "reddit" in e.get("feature_set", "").lower() and e.get("run_status") == "completed"
    ]
    if reddit_active:
        logger.error("VIOLATION: Reddit found in active headline cells!")

    manifest_path = matrix_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    logger.info("Wrote manifest → %s", manifest_path)

    # ---- Write summary CSV ----
    summary_df = pd.DataFrame(summary_rows)
    summary_path = matrix_dir / "summary.csv"
    summary_df.to_csv(summary_path, index=False)
    logger.info("Wrote summary → %s", summary_path)

    completed = sum(1 for e in manifest_entries if e.get("run_status") == "completed")
    skipped = sum(1 for e in manifest_entries if "skipped" in e.get("run_status", ""))
    logger.info("Matrix complete: %d completed, %d skipped/pending", completed, skipped)


if __name__ == "__main__":
    main()
