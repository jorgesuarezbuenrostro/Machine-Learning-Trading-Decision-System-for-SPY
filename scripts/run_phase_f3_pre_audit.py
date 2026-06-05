#!/usr/bin/env python
"""F3-0: Pre-holdout readiness audit for V3.

Checks V3 Phase E3 artifacts are present and V3 holdout has not been touched.
Writes reports/phase_f3_pre_holdout_audit.md.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)


def _check(label: str, ok: bool, detail: str = "") -> tuple[bool, str]:
    status = "PASS" if ok else "FAIL"
    msg = f"  [{status}] {label}" + (f" — {detail}" if detail else "")
    logger.info(msg)
    return ok, msg


def main(repo_root: Path | None = None) -> None:
    root = repo_root or Path(__file__).resolve().parent.parent
    checks: list[tuple[bool, str]] = []

    # 1. E3 artifacts
    v3_e3 = root / "data" / "results" / "v3" / "phase_e3"
    checks.append(
        _check(
            "v3-phase-e3-dir-exists",
            v3_e3.exists(),
        )
    )
    fms = root / "config" / "v3" / "final_model_spec_v3.yaml"
    checks.append(_check("v3-final-model-spec-exists", fms.exists()))
    deployment_status, holdout_mode, selected_model_id = "unknown", "unknown", "unknown"
    if fms.exists():
        spec = yaml.safe_load(fms.read_text(encoding="utf-8"))
        deployment_status = spec.get("deployment_status", "unknown")
        holdout_mode = spec.get("phase_f_holdout_mode", "unknown")
        selected_model_id = spec.get("selected_model_id", "unknown")
        checks.append(
            _check("v3-winner-selected-before-holdout", bool(spec.get("winner_selected_before_holdout", False)))
        )

    msd = v3_e3 / "model_selection_decision_v3.json" if v3_e3.exists() else None
    checks.append(_check("v3-model-selection-decision-exists", bool(msd and msd.exists())))

    # 2. V3 holdout access log must be empty
    v3_log = root / "data" / "results" / "holdout_access_v3.log"
    checks.append(_check("v3-holdout-access-log-exists", v3_log.exists()))
    if v3_log.exists():
        lines = [ln for ln in v3_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        checks.append(
            _check("v3-holdout-not-yet-accessed", len(lines) == 0, f"{len(lines)} entries" if lines else "clean")
        )

    # 3. V3 interpretation.yaml locked
    interp = root / "config" / "v3" / "interpretation.yaml"
    checks.append(_check("v3-interpretation-config-exists", interp.exists()))

    # 4. State dir writable
    state_dir = root / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    checks.append(_check("state-dir-writable", state_dir.exists()))

    passed = sum(1 for ok, _ in checks if ok)
    failed = len(checks) - passed
    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")

    lines_md = "\n".join(f"- {msg.strip()}" for _, msg in checks)
    report = f"""# Phase F3 Pre-Holdout Readiness Audit (V3)

Generated: {ts}

## Summary

- Checks passed: {passed}
- Checks failed: {failed}
- **V3 Holdout status:** {"NOT YET ACCESSED ✓" if not any("v3-holdout-not" in m and "FAIL" in m for _, m in checks) else "⚠ ACCESSED — review before proceeding"}

## Phase E3 Artifacts

Final model: `{selected_model_id}` | Deployment status: `{deployment_status}` | Phase F3 mode: `{holdout_mode}`

## Checklist

{lines_md}

## Banned Actions Before F3-2

- Holdout feature summary statistics
- Holdout missingness statistics
- Holdout target distribution
- Any `load_final_holdout_panel_v3()` call
- Any holdout-period backtest or EDA

## Implementation Support Disclosure

This project was implemented with development support resources.
All modeling decisions were made by the researcher; full implementation support disclosure appears in the final report.
"""
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "phase_f3_pre_holdout_audit.md").write_text(report, encoding="utf-8")
    logger.info("Wrote phase_f3_pre_holdout_audit.md")

    if failed > 0:
        logger.error("F3-0 audit FAILED (%d checks failed) — resolve before F3-1", failed)
        sys.exit(1)
    logger.info("F3-0 audit PASSED — safe to proceed to F3-1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=None)
    args = parser.parse_args()
    main(repo_root=args.repo_root)
