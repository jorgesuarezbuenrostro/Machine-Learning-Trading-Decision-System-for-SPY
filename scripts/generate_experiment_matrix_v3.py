#!/usr/bin/env python
"""E3-0: Auto-generate config/v3/experiment_matrix_v3.yaml for V3 (no sentiment).

Usage:
    python scripts/generate_experiment_matrix_v3.py

V3 drops sentiment entirely. The matrix always has 8 active headline cells:
  H1: technical_v3 × logistic_regression
  H2: technical_v3 × random_forest
  H3: technical_v3 × lightgbm
  H4: technical_macro_regime_v3 × logistic_regression
  H5: technical_macro_regime_v3 × random_forest
  H6: technical_macro_regime_v3 × lightgbm
  H7: persistence_null
  H8: turnover_matched_random_null

Ablations (A3, A4) are included as pending — they run only if a winner is selected.
"""

from __future__ import annotations

import hashlib
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = REPO_ROOT / "config" / "v3" / "experiment_matrix_v3.yaml"


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def build_matrix_v3() -> dict:
    now = datetime.now(UTC).isoformat(timespec="seconds")
    git_sha = _git_sha()

    cells = []
    models = ["logistic_regression", "random_forest", "lightgbm"]

    # H1-H3: technical_v3
    for i, model in enumerate(models):
        cells.append(
            {
                "cell_id": f"H{i + 1}",
                "cell_type": "headline",
                "feature_set": "technical_v3",
                "model": model,
                "status": "active",
            }
        )

    # H4-H6: technical_macro_regime_v3
    for i, model in enumerate(models):
        cells.append(
            {
                "cell_id": f"H{i + 4}",
                "cell_type": "headline",
                "feature_set": "technical_macro_regime_v3",
                "model": model,
                "status": "active",
            }
        )

    # H7: persistence null
    cells.append(
        {
            "cell_id": "H7",
            "cell_type": "headline",
            "feature_set": "n/a",
            "model": "persistence_null",
            "status": "active",
        }
    )

    # H8: turnover-matched random null
    cells.append(
        {
            "cell_id": "H8",
            "cell_type": "headline",
            "feature_set": "n/a",
            "model": "turnover_matched_random_null",
            "status": "active",
        }
    )

    ablations = [
        {
            "cell_id": "A3",
            "ablation_type": "fixed_vs_cost_aware_threshold",
            "description": "Fixed 0.5 threshold vs cost-aware threshold tuned at 10 bps",
            "depends_on": "best_headline_cell",
            "status": "pending_winner_selection",
        },
        {
            "cell_id": "A4",
            "ablation_type": "raw_vs_isotonic_calibration",
            "description": "Raw probabilities vs cross-fitted isotonic recalibration",
            "depends_on": "best_headline_cell",
            "status": "pending_winner_selection",
        },
    ]

    active_headline = sum(1 for c in cells if c["status"] == "active")
    matrix_hash = hashlib.sha256(f"{now}{git_sha}".encode()).hexdigest()[:16]

    return {
        "_generated_at": now,
        "_generated_by": "scripts/generate_experiment_matrix_v3.py",
        "_do_not_edit_manually": True,
        "_sentiment_approved": False,
        "_version": "v3",
        "_git_sha": git_sha,
        "_matrix_hash": matrix_hash,
        "_active_headline_cells": active_headline,
        "cells": cells,
        "ablations": ablations,
    }


def main() -> None:
    matrix = build_matrix_v3()
    OUTPUT_PATH.write_text(
        yaml.dump(matrix, sort_keys=False, allow_unicode=True, default_flow_style=False),
        encoding="utf-8",
    )
    n_active = matrix["_active_headline_cells"]
    print(f"Wrote {OUTPUT_PATH.relative_to(REPO_ROOT)}")
    print(f"  Active headline cells: {n_active}")
    print("  Feature sets: technical_v3, technical_macro_regime_v3")
    print("  Sentiment: not included (dropped in V3)")


if __name__ == "__main__":
    main()
