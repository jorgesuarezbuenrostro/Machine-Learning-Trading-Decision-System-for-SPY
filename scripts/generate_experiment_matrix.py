#!/usr/bin/env python
"""E0: Auto-generate config/experiment_matrix.yaml from sentiment approval status.

Usage:
    python scripts/generate_experiment_matrix.py

Reads data/results/phase_d/sentiment_approval.json.
If sentiment_approved=true  → 15-cell full matrix (H1-H11, A1-A4).
If sentiment_approved=false → 8-cell reduced matrix (H1-H6, H10-H11, A2a, A3, A4).

The output is written to config/experiment_matrix.yaml.
Manual editing after E0 is prohibited — the file carries a _generated_by marker
and a SHA256 hash of the sentiment_approval.json that was used.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

APPROVAL_PATH = REPO_ROOT / "data" / "results" / "phase_d" / "sentiment_approval.json"
OUTPUT_PATH = REPO_ROOT / "config" / "experiment_matrix.yaml"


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


def _approval_hash(approval_path: Path) -> str:
    return hashlib.sha256(approval_path.read_bytes()).hexdigest()[:16]


def build_matrix(sentiment_approved: bool) -> dict:
    now = datetime.now(UTC).isoformat(timespec="seconds")
    git_sha = _git_sha()

    cells = []

    # ------------------------------------------------------------------
    # Headline cells H1-H6 (always active)
    # ------------------------------------------------------------------
    for model in ["logistic_regression", "random_forest", "lightgbm"]:
        cells.append(
            {
                "cell_id": f"H{1 + ['logistic_regression', 'random_forest', 'lightgbm'].index(model)}",
                "cell_type": "headline",
                "feature_set": "technical",
                "model": model,
                "status": "active",
            }
        )
    for model in ["logistic_regression", "random_forest", "lightgbm"]:
        cells.append(
            {
                "cell_id": f"H{4 + ['logistic_regression', 'random_forest', 'lightgbm'].index(model)}",
                "cell_type": "headline",
                "feature_set": "technical_macro_regime",
                "model": model,
                "status": "active",
            }
        )

    # ------------------------------------------------------------------
    # Headline cells H7-H9 (sentiment — conditional)
    # ------------------------------------------------------------------
    sentiment_status = "active" if sentiment_approved else "skipped_sentiment_not_approved"
    for i, model in enumerate(["logistic_regression", "random_forest", "lightgbm"]):
        cells.append(
            {
                "cell_id": f"H{7 + i}",
                "cell_type": "headline",
                "feature_set": "technical_macro_regime_sentiment",
                "model": model,
                "status": sentiment_status,
            }
        )

    # ------------------------------------------------------------------
    # Null baselines H10-H11 (always active)
    # ------------------------------------------------------------------
    cells.append(
        {
            "cell_id": "H10",
            "cell_type": "headline",
            "feature_set": "n/a",
            "model": "persistence_null",
            "status": "active",
        }
    )
    cells.append(
        {
            "cell_id": "H11",
            "cell_type": "headline",
            "feature_set": "n/a",
            "model": "turnover_matched_random_null",
            "status": "active",
        }
    )

    # ------------------------------------------------------------------
    # Ablations
    # ------------------------------------------------------------------
    ablations = [
        {
            "cell_id": "A1",
            "ablation_type": "finbert_vs_lm",
            "description": "GDELT-FinBERT vs GDELT-Loughran-McDonald on best sentiment headline cell",
            "depends_on": "best_sentiment_headline_cell",
            "status": sentiment_status,
        },
        {
            "cell_id": "A2a",
            "ablation_type": "covid_include_exclude",
            "description": "COVID include/exclude on best non-sentiment headline cell",
            "depends_on": "best_non_sentiment_headline_cell",
            "status": "active",
        },
        {
            "cell_id": "A2b",
            "ablation_type": "covid_include_exclude",
            "description": "COVID include/exclude on best sentiment headline cell",
            "depends_on": "best_sentiment_headline_cell",
            "status": sentiment_status,
        },
        {
            "cell_id": "A3",
            "ablation_type": "fixed_vs_cost_aware_threshold",
            "description": "Fixed 0.5 threshold vs cost-aware threshold tuned at 10 bps",
            "depends_on": "best_headline_cell",
            "status": "active",
        },
        {
            "cell_id": "A4",
            "ablation_type": "raw_vs_isotonic_calibration",
            "description": "Raw probabilities vs cross-fitted isotonic recalibration",
            "depends_on": "best_headline_cell",
            "status": "active",
        },
    ]

    active_headline = sum(1 for c in cells if c["cell_type"] == "headline" and c["status"] == "active")
    active_ablations = sum(1 for a in ablations if a["status"] == "active")

    return {
        "_generated_at": now,
        "_generated_by": "scripts/generate_experiment_matrix.py",
        "_do_not_edit_manually": True,
        "_sentiment_approved": sentiment_approved,
        "_git_sha": git_sha,
        "_approval_hash": _approval_hash(APPROVAL_PATH),
        "_active_headline_cells": active_headline,
        "_active_ablation_cells": active_ablations,
        "cells": cells,
        "ablations": ablations,
    }


def main() -> None:
    if not APPROVAL_PATH.exists():
        print(f"ERROR: Sentiment approval file not found: {APPROVAL_PATH}", file=sys.stderr)
        sys.exit(1)

    approval = json.loads(APPROVAL_PATH.read_text(encoding="utf-8"))
    sentiment_approved: bool = bool(approval.get("approved", False))

    matrix = build_matrix(sentiment_approved)

    OUTPUT_PATH.write_text(
        yaml.dump(matrix, sort_keys=False, allow_unicode=True, default_flow_style=False),
        encoding="utf-8",
    )

    n_active = matrix["_active_headline_cells"]
    n_skipped = sum(1 for c in matrix["cells"] if c["status"] == "skipped_sentiment_not_approved")
    print(f"Wrote {OUTPUT_PATH.relative_to(REPO_ROOT)}")
    print(f"  Sentiment approved : {sentiment_approved}")
    print(f"  Active headline cells : {n_active}")
    print(f"  Skipped (sentiment) : {n_skipped}")


if __name__ == "__main__":
    main()
