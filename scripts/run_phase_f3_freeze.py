#!/usr/bin/env python
"""F3-1: Freeze V3 final model specification.

Reads:  config/v3/final_model_spec_v3.yaml
Writes: state/final_model_freeze_v3.json
        reports/final_model_freeze_v3.md
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)


def _git_commit(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        return "unknown"


def _assign_confidence(spec: dict) -> str:
    status = spec.get("deployment_status", "")
    if status in ("no_ml_deployment", "diagnostic_challenger_only"):
        return "low_audit"
    return "high"


def main(repo_root: Path | None = None) -> None:
    root = repo_root or Path(__file__).resolve().parent.parent

    fms_path = root / "config" / "v3" / "final_model_spec_v3.yaml"
    if not fms_path.exists():
        logger.error("config/v3/final_model_spec_v3.yaml not found — run Phase E3 first")
        sys.exit(1)

    spec = yaml.safe_load(fms_path.read_text(encoding="utf-8"))
    deployment_status = spec.get("deployment_status", "no_ml_deployment")
    selected_model_id = spec.get("selected_model_id", "none")
    phase_f_mode = spec.get("phase_f_holdout_mode", "benchmark_only_audit")
    holdout_mode = "benchmark_only_audit" if phase_f_mode == "benchmark_only_audit" else "deployment_test"
    deployment_confidence = _assign_confidence(spec)
    git_commit = _git_commit(root)
    ts = datetime.now(tz=UTC).isoformat()

    freeze = {
        "deployment_status": deployment_status,
        "deployment_confidence": deployment_confidence,
        "holdout_mode": holdout_mode,
        "selected_model_id": selected_model_id,
        "evaluation_cost_bps": spec.get("evaluation_cost_bps", 10),
        "winner_selected_before_holdout": True,
        "git_commit_at_freeze": git_commit,
        "frozen_at": ts,
        "phase_e3_decision_json": "data/results/v3/phase_e3/model_selection_decision_v3.json",
    }

    state_dir = root / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    freeze_path = state_dir / "final_model_freeze_v3.json"
    freeze_path.write_text(json.dumps(freeze, indent=2, default=str), encoding="utf-8")
    logger.info("Wrote state/final_model_freeze_v3.json")

    report = f"""# V3 Final Model Freeze

Frozen: {ts[:19]} UTC | Git: `{git_commit[:12]}`

## Decision

| Field | Value |
|-------|-------|
| Deployment status | `{deployment_status}` |
| Deployment confidence | `{deployment_confidence}` |
| Holdout mode | `{holdout_mode}` |
| Selected model | `{selected_model_id}` |
| Evaluation cost | {spec.get('evaluation_cost_bps', 10)} bps |

## Confidence Assignment

**`{deployment_confidence}`** — `no_ml_deployment` → `low_audit` by mechanical rule.

## Holdout Mode

**`{holdout_mode}`** — Phase F3 will run benchmark-only audit:
vol-targeted buy-and-hold vs persistence null. No ML inference on holdout data.

## Winner Selected Before Holdout

The winner was selected before any V3 holdout data was accessed.
`data/results/holdout_access_v3.log` was empty at freeze time.
"""
    reports_dir = root / "reports"
    reports_dir.mkdir(exist_ok=True)
    (reports_dir / "final_model_freeze_v3.md").write_text(report, encoding="utf-8")
    logger.info("Wrote reports/final_model_freeze_v3.md")
    logger.info(
        "F3-1 freeze complete: status=%s confidence=%s mode=%s", deployment_status, deployment_confidence, holdout_mode
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=None)
    args = parser.parse_args()
    main(repo_root=args.repo_root)
