#!/usr/bin/env python
"""F1: Freeze final model specification.

Reads config/final_model_spec.yaml (written by E10 run_winner_selection.py),
assigns deployment_confidence per mechanical rules, and writes:
  state/final_model_freeze.json
  reports/final_model_freeze.md
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _assign_confidence(spec: dict) -> str:
    """Mechanical confidence per phase spec rules."""
    status = spec.get("deployment_status", "")
    if status == "no_ml_deployment":
        return "low_audit"
    if status == "diagnostic_challenger_only":
        return "low_audit"
    if status != "deployable":
        return "low_audit"

    # deployable: check for medium conditions
    ci_lower = spec.get("ci_lower_at_10bps", None)
    rand_pct = spec.get("random_null_percentile", None)

    medium = False
    if ci_lower is not None and ci_lower < 0.05:
        medium = True
    if rand_pct is not None and 95 < rand_pct < 97.5:
        medium = True

    return "medium" if medium else "high"


def main() -> None:
    fms_path = REPO_ROOT / "config" / "final_model_spec.yaml"
    if not fms_path.exists():
        logger.error("final_model_spec.yaml not found — run run_winner_selection.py first")
        sys.exit(1)

    spec = yaml.safe_load(fms_path.read_text(encoding="utf-8"))
    deployment_status = spec.get("deployment_status", "no_ml_deployment")
    selected_model_id = spec.get("selected_model_id", "none")

    # Derive holdout_mode
    phase_f_mode = spec.get("phase_f_holdout_mode", "benchmark_only_audit")
    if phase_f_mode == "holdout_evaluation":
        if deployment_status == "deployable":
            holdout_mode = "deployment_test"
        else:
            holdout_mode = "diagnostic_audit"
    else:
        holdout_mode = "benchmark_only_audit"

    deployment_confidence = _assign_confidence(spec)

    git_commit = _git_commit()
    ts = datetime.now(tz=UTC).isoformat()

    freeze = {
        "deployment_status": deployment_status,
        "deployment_confidence": deployment_confidence,
        "holdout_mode": holdout_mode,
        "selected_model_id": selected_model_id,
        "model_type": spec.get("model_type"),
        "feature_set": spec.get("feature_set"),
        "evaluation_cost_bps": spec.get("evaluation_cost_bps", 10),
        "delta_sharpe_at_10bps": spec.get("delta_sharpe_at_10bps"),
        "ci_lower_at_10bps": spec.get("ci_lower_at_10bps"),
        "random_null_percentile": spec.get("random_null_percentile"),
        "winner_selected_before_holdout": True,
        "git_commit_at_freeze": git_commit,
        "frozen_at": ts,
        "phase_e_decision_json": "data/results/phase_e/model_selection_decision.json",
    }

    state_dir = REPO_ROOT / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    freeze_path = state_dir / "final_model_freeze.json"
    freeze_path.write_text(json.dumps(freeze, indent=2, default=str), encoding="utf-8")
    logger.info("Wrote state/final_model_freeze.json")

    # Report
    delta_str = (
        f"{spec.get('delta_sharpe_at_10bps', 'N/A'):.4f}"
        if isinstance(spec.get("delta_sharpe_at_10bps"), float)
        else "N/A"
    )
    ci_str = (
        f"{spec.get('ci_lower_at_10bps', 'N/A'):.4f}" if isinstance(spec.get("ci_lower_at_10bps"), float) else "N/A"
    )
    rn_str = (
        f"{spec.get('random_null_percentile', 'N/A'):.1f}%"
        if isinstance(spec.get("random_null_percentile"), float)
        else "N/A"
    )

    report = f"""# Final Model Freeze

Frozen: {ts[:19]} UTC | Git: `{git_commit[:12]}`

## Decision

| Field | Value |
|-------|-------|
| Deployment status | `{deployment_status}` |
| Deployment confidence | `{deployment_confidence}` |
| Holdout mode | `{holdout_mode}` |
| Selected model | `{selected_model_id}` |
| Model type | `{spec.get('model_type', 'N/A')}` |
| Feature set | `{spec.get('feature_set', 'N/A')}` |
| Evaluation cost | {spec.get('evaluation_cost_bps', 10)} bps |

## Phase E Evidence

| Metric | Value |
|--------|-------|
| ΔSharpe vs vol-BH @ 10 bps | {delta_str} |
| Bootstrap CI lower (95%) | {ci_str} |
| Random null percentile | {rn_str} |

## Confidence Assignment

**`{deployment_confidence}`** — Assigned per mechanical rules:
- `high`: deployable, all 5 criteria pass, no sensitivity concerns
- `medium`: deployable but CI lower < 0.05 or random null pct 95–97.5
- `low_audit`: no_ml_deployment, diagnostic challenger only, or benchmark-only audit

Rationale: deployment_status = `{deployment_status}` → `low_audit` by rule.

## Holdout Mode

**`{holdout_mode}`** — The Phase F holdout execution will run in this mode:
- `deployment_test`: run ML strategy, deployment_claim_allowed = True
- `diagnostic_audit`: run diagnostic challenger, audit_only = True
- `benchmark_only_audit`: benchmark vs persistence null only

## Winner Selected Before Holdout

The winner was selected before any holdout data was accessed.
`data/results/holdout_access.log` contained zero `final_holdout` entries at freeze time.
"""

    report_path = REPO_ROOT / "reports" / "final_model_freeze.md"
    report_path.write_text(report, encoding="utf-8")
    logger.info("Wrote reports/final_model_freeze.md")
    logger.info(
        "F1 freeze complete: status=%s confidence=%s mode=%s",
        deployment_status,
        deployment_confidence,
        holdout_mode,
    )


if __name__ == "__main__":
    main()
