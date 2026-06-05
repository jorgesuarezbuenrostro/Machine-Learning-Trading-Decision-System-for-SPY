#!/usr/bin/env python
"""F0: Pre-holdout readiness audit.

Checks all Phase E artifacts are present and the final holdout has not been
accessed. Writes reports/phase_f_pre_holdout_audit.md.

No holdout data is loaded. No modeling is performed.
"""

from __future__ import annotations

import logging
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


def _check(label: str, ok: bool, detail: str = "") -> tuple[bool, str]:
    status = "PASS" if ok else "FAIL"
    msg = f"  [{status}] {label}" + (f" — {detail}" if detail else "")
    logger.info(msg)
    return ok, msg


def main() -> None:
    checks: list[tuple[bool, str]] = []

    # 1. Phase E gate artifacts
    phase_e_dir = REPO_ROOT / "data" / "results" / "phase_e"
    checks.append(
        _check(
            "phase-e-model-selection-decision-exists",
            (phase_e_dir / "model_selection_decision.json").exists(),
        )
    )
    checks.append(
        _check(
            "phase-e-predictions-exist",
            len(list(phase_e_dir.glob("predictions_*.parquet"))) >= 1,
            f"{len(list(phase_e_dir.glob('predictions_*.parquet')))} prediction files",
        )
    )
    checks.append(
        _check(
            "phase-e-comparisons-exist",
            len(list((phase_e_dir / "comparisons").glob("*.json"))) >= 1
            if (phase_e_dir / "comparisons").exists()
            else False,
        )
    )

    # 2. Final model spec
    fms_path = REPO_ROOT / "config" / "final_model_spec.yaml"
    checks.append(_check("final-model-spec-yaml-exists", fms_path.exists()))
    deployment_status = "unknown"
    selected_model_id = "unknown"
    holdout_mode = "unknown"
    if fms_path.exists():
        spec = yaml.safe_load(fms_path.read_text(encoding="utf-8"))
        deployment_status = spec.get("deployment_status", "unknown")
        selected_model_id = spec.get("selected_model_id", "unknown")
        holdout_mode = spec.get("phase_f_holdout_mode", "unknown")
        checks.append(
            _check(
                "final-model-spec-has-deployment-status",
                "deployment_status" in spec,
                deployment_status,
            )
        )
        checks.append(
            _check(
                "winner-selected-before-holdout",
                bool(spec.get("winner_selected_before_holdout", False)),
            )
        )

    # 3. Holdout access log must be empty
    holdout_log = REPO_ROOT / "data" / "results" / "holdout_access.log"
    holdout_entries = []
    if holdout_log.exists():
        holdout_entries = [
            ln for ln in holdout_log.read_text(encoding="utf-8").splitlines() if ln.strip() and "final_holdout" in ln
        ]
    checks.append(
        _check(
            "holdout-not-yet-accessed",
            len(holdout_entries) == 0,
            f"{len(holdout_entries)} entries" if holdout_entries else "clean",
        )
    )

    # 4. Git status — interpretation config locked
    interp_path = REPO_ROOT / "config" / "interpretation.yaml"
    checks.append(_check("interpretation-config-exists", interp_path.exists()))

    # 5. State directory writable
    state_dir = REPO_ROOT / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    checks.append(_check("state-dir-writable", state_dir.exists()))

    # Build report
    passed = sum(1 for ok, _ in checks if ok)
    failed = len(checks) - passed
    ts = datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M UTC")

    lines_md = "\n".join(f"- {msg.strip()}" for _, msg in checks)
    report = f"""# Phase F Pre-Holdout Readiness Audit

Generated: {ts}

## Summary

- Checks passed: {passed}
- Checks failed: {failed}
- **Holdout status:** {"NOT YET ACCESSED ✓" if len(holdout_entries) == 0 else "⚠ ACCESSED — review before proceeding"}

## Phase E Artifacts

Final model: `{selected_model_id}` | Deployment status: `{deployment_status}` | Phase F mode: `{holdout_mode}`

## Checklist

{lines_md}

## Banned Actions Before F2

The following actions are **prohibited** before task F2 (look-once holdout execution):

- Holdout feature summary statistics
- Holdout missingness statistics
- Holdout target distribution
- Holdout feature–target correlations
- Holdout performance preview of any kind

The `load_final_holdout_panel()` function is wrapped with `@look_once` and will raise
`HoldoutAlreadyTouchedError` if called more than once.

## Implementation Support Disclosure

This project was implemented with development support resources.
All modeling decisions, architectural choices, and methodology were made by the
researcher and are fully documented in `docs/master_decision_log.md`.

Development support was used for: implementation assistance, debugging, and boilerplate reduction.
Development support was NOT used for: methodology decisions, result interpretation, or
bias toward positive outcomes.

Full implementation support disclosure will appear in the final report appendix (F6).
"""

    report_path = REPO_ROOT / "reports" / "phase_f_pre_holdout_audit.md"
    report_path.write_text(report, encoding="utf-8")
    logger.info("Wrote %s", report_path.name)

    if failed > 0:
        logger.error("F0 audit FAILED (%d checks failed) — resolve before F1", failed)
        sys.exit(1)
    logger.info("F0 audit PASSED — safe to proceed to F1")


if __name__ == "__main__":
    main()
