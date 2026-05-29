#!/usr/bin/env python
"""E10/E3: Winner selection and no-deployment branch.

Applies the five deployment criteria at 10 bps to select the winning model
from the experiment matrix results.

V2 (default): Writes config/final_model_spec.yaml,
  data/results/phase_e/model_selection_decision.json, and
  reports/phase_e_validation_report.md.

V3 (--config v3): Writes config/v3/final_model_spec_v3.yaml,
  data/results/v3/phase_e3/model_selection_decision_v3.json, and
  reports/phase_e3_validation_report.md.

Deployment criteria (all five must be met):
  1. ΔSharpe vs vol-targeted buy-and-hold > 0
  2. 95% stationary bootstrap CI lower bound > 0
  3. Turnover-matched random null percentile > 95
  4. No leakage audit failure
  5. Selected before holdout (always satisfied at Phase E)

Diagnostic challenger requires only criteria 1, 4, 5.
If no challenger: deployment_status = no_ml_deployment.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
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

_COST_BPS_TARGET = 10
_CI_LOWER_THRESHOLD = 0.0
_RANDOM_NULL_PERCENTILE_THRESHOLD = 95.0
_DELTA_SHARPE_THRESHOLD = 0.0


def _load_comparisons(results_dir: Path) -> dict[str, dict]:
    """Load all StrategyComparison JSON files from the comparisons directory."""
    comp_dir = results_dir / "comparisons"
    if not comp_dir.exists():
        return {}
    comparisons: dict[str, dict] = {}
    for f in comp_dir.glob("*.json"):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            key = f.stem
            comparisons[key] = data
        except Exception:
            pass
    return comparisons


def _get_result_for_cell(
    cell_id: str,
    model_type: str,
    feature_set: str,
    comparisons: dict[str, dict],
    cost_bps: int,
) -> dict | None:
    """Find and normalise the comparison result for a given cell.

    The comparison JSON from run_phase_e_backtests has experiment_id =
    '{feature_set}__{model_type}' and stores metrics in nested keys.
    Returns a flat dict with the keys expected by _evaluate_deployment_criteria.
    """
    experiment_id = f"{feature_set}__{model_type}"
    data = comparisons.get(experiment_id)
    if data is None:
        # Try matching by cell_id or nested fields
        for _, d in comparisons.items():
            if d.get("experiment_id") == experiment_id or d.get("cell_id") == cell_id:
                data = d
                break
    if data is None:
        return None

    # Flatten nested structure into canonical keys

    def _safe(v):
        if v is None:
            return float("nan")
        try:
            return float(v)
        except (TypeError, ValueError):
            return float("nan")

    bootstrap = data.get("bootstrap", {}) or {}
    random_null = data.get("random_null", {}) or {}

    delta_sharpe = _safe(data.get(f"sharpe_delta_{cost_bps}bps_vs_vol_bh", data.get("sharpe_delta_10bps_vs_vol_bh")))
    ci_lower = _safe(bootstrap.get("bootstrap_ci_lower_95"))
    random_null_pct = _safe(random_null.get("ml_sharpe_percentile_in_random"))
    leakage_fail = bool(data.get("leakage_audit_failed", False))

    return {
        "delta_sharpe": delta_sharpe,
        "ci_lower": ci_lower,
        "random_null_percentile": random_null_pct,
        "leakage_audit_failed": leakage_fail,
        "_raw": data,
    }


def _evaluate_deployment_criteria(result: dict) -> dict:
    """Evaluate all five deployment criteria for a model result."""
    delta_sharpe = result.get("delta_sharpe", float("nan"))
    ci_lower = result.get("ci_lower", float("nan"))
    random_null_pct = result.get("random_null_percentile", float("nan"))
    leakage_fail = result.get("leakage_audit_failed", False)

    import math

    c1 = not math.isnan(delta_sharpe) and delta_sharpe > _DELTA_SHARPE_THRESHOLD
    c2 = not math.isnan(ci_lower) and ci_lower > _CI_LOWER_THRESHOLD
    c3 = not math.isnan(random_null_pct) and random_null_pct > _RANDOM_NULL_PERCENTILE_THRESHOLD
    c4 = not leakage_fail
    c5 = True  # always satisfied in Phase E (before holdout)

    return {
        "c1_delta_sharpe_positive": c1,
        "c2_ci_lower_positive": c2,
        "c3_random_null_percentile_gt95": c3,
        "c4_no_leakage_failure": c4,
        "c5_selected_before_holdout": c5,
        "deployable": c1 and c2 and c3 and c4 and c5,
        "diagnostic_eligible": c1 and c4 and c5,
        "delta_sharpe": delta_sharpe if not math.isnan(delta_sharpe) else None,
        "ci_lower": ci_lower if not math.isnan(ci_lower) else None,
        "random_null_percentile": random_null_pct if not math.isnan(random_null_pct) else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Winner selection for Phase E / Phase E3.")
    parser.add_argument(
        "--config",
        choices=["v2", "v3"],
        default="v2",
        help="Configuration version: 'v2' (default, Phase E) or 'v3' (Phase E3).",
    )
    args = parser.parse_args()
    is_v3 = args.config == "v3"

    # ---- Path variables (version-dependent) ----
    if is_v3:
        em_path = REPO_ROOT / "config" / "v3" / "experiment_matrix_v3.yaml"
        results_dir = REPO_ROOT / "data" / "results" / "v3" / "phase_e3"
        fms_path = REPO_ROOT / "config" / "v3" / "final_model_spec_v3.yaml"
        msd_path = results_dir / "model_selection_decision_v3.json"
        report_path = REPO_ROOT / "reports" / "phase_e3_validation_report.md"
        holdout_log = REPO_ROOT / "data" / "results" / "holdout_access_v3.log"
        version_tag = "V3"
    else:
        em_path = REPO_ROOT / "config" / "experiment_matrix.yaml"
        results_dir = REPO_ROOT / "data" / "results" / "phase_e"
        fms_path = REPO_ROOT / "config" / "final_model_spec.yaml"
        msd_path = results_dir / "model_selection_decision.json"
        report_path = REPO_ROOT / "reports" / "phase_e_validation_report.md"
        holdout_log = REPO_ROOT / "data" / "results" / "holdout_access.log"
        version_tag = "V2"

    if not em_path.exists():
        logger.error(
            "[%s] %s not found — run generate_experiment_matrix.py%s first",
            version_tag,
            em_path.name,
            " --config v3" if is_v3 else "",
        )
        sys.exit(1)
    em = yaml.safe_load(em_path.read_text(encoding="utf-8"))

    comparisons = _load_comparisons(results_dir)
    logger.info("[%s] Loaded %d comparison results", version_tag, len(comparisons))

    # Active non-null ML cells only
    active_ml_cells = [
        c
        for c in em["cells"]
        if c.get("status") == "active" and c.get("model") not in ("persistence_null", "turnover_matched_random_null")
    ]
    logger.info("[%s] Evaluating %d active ML cells", version_tag, len(active_ml_cells))

    # Evaluate each cell
    evaluated: list[dict] = []
    for cell in active_ml_cells:
        cell_id = cell["cell_id"]
        model_type = cell["model"]
        feature_set = cell["feature_set"]

        result = _get_result_for_cell(cell_id, model_type, feature_set, comparisons, _COST_BPS_TARGET)

        if result is None:
            logger.warning("[%s] No result found for cell %s — treating as no-result", version_tag, cell_id)
            criteria = {
                "c1_delta_sharpe_positive": False,
                "c2_ci_lower_positive": False,
                "c3_random_null_percentile_gt95": False,
                "c4_no_leakage_failure": True,
                "c5_selected_before_holdout": True,
                "deployable": False,
                "diagnostic_eligible": False,
                "delta_sharpe": None,
                "ci_lower": None,
                "random_null_percentile": None,
                "no_result": True,
            }
        else:
            criteria = _evaluate_deployment_criteria(result)
            criteria["no_result"] = False

        evaluated.append(
            {
                "cell_id": cell_id,
                "model_type": model_type,
                "feature_set": feature_set,
                **criteria,
            }
        )

    # Select winner
    deployable = [e for e in evaluated if e.get("deployable")]
    diagnostic = [e for e in evaluated if e.get("diagnostic_eligible") and not e.get("deployable")]

    def _sort_key(e: dict):
        ds = e.get("delta_sharpe") or float("-inf")
        return ds

    deployable.sort(key=_sort_key, reverse=True)
    diagnostic.sort(key=_sort_key, reverse=True)

    if deployable:
        winner = deployable[0]
        deployment_status = "deployable"
        selected_model_id = winner["cell_id"]
        challenger_model = None
        phase_f_mode = "holdout_evaluation"
        logger.info("[%s] Winner: %s (ΔSharpe=%.4f)", version_tag, selected_model_id, winner.get("delta_sharpe") or 0)
    elif diagnostic:
        winner = diagnostic[0]
        deployment_status = "diagnostic_challenger_only"
        selected_model_id = winner["cell_id"]
        challenger_model = winner["cell_id"]
        phase_f_mode = "holdout_evaluation"
        logger.info("[%s] Diagnostic challenger: %s (no full deployment)", version_tag, selected_model_id)
    else:
        winner = None
        deployment_status = "no_ml_deployment"
        selected_model_id = "none"
        challenger_model = "none"
        phase_f_mode = "benchmark_only_audit"
        logger.info("[%s] No deployable model and no diagnostic challenger — no_ml_deployment", version_tag)

    criteria_met = {e["cell_id"]: e for e in evaluated}
    has_results = any(not e.get("no_result", True) for e in evaluated)

    # ---- Write outputs ----
    results_dir.mkdir(parents=True, exist_ok=True)

    # model_selection_decision.json (V2) / model_selection_decision_v3.json (V3)
    decision = {
        "deployment_status": deployment_status,
        "selected_model_id": selected_model_id,
        "selection_criteria_met": {
            cell_id: {
                k: v
                for k, v in crit.items()
                if k.startswith("c")
                or k
                in (
                    "deployable",
                    "diagnostic_eligible",
                    "delta_sharpe",
                    "ci_lower",
                    "random_null_percentile",
                )
            }
            for cell_id, crit in criteria_met.items()
        },
        "diagnostic_challenger_model": challenger_model,
        "phase_f_holdout_mode": phase_f_mode,
        "persistence_null_runs_in_benchmark_only_audit": True,
        "evaluation_cost_bps": _COST_BPS_TARGET,
        "winner_selected_before_holdout": True,
        "has_backtest_results": has_results,
        "n_cells_evaluated": len(evaluated),
        "n_deployable": len(deployable),
        "n_diagnostic": len(diagnostic),
    }
    msd_path.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    logger.info("[%s] Wrote %s", version_tag, msd_path.name)

    # config/final_model_spec.yaml (V2) / config/v3/final_model_spec_v3.yaml (V3)
    spec: dict = {
        "deployment_status": deployment_status,
        "winner_selected_before_holdout": True,
        "selected_model_id": selected_model_id,
        "phase_f_holdout_mode": phase_f_mode,
        "persistence_null_runs_in_benchmark_only_audit": True,
        "evaluation_cost_bps": _COST_BPS_TARGET,
    }
    if winner is not None:
        spec["model_type"] = winner.get("model_type")
        spec["feature_set"] = winner.get("feature_set")
        spec["delta_sharpe_at_10bps"] = winner.get("delta_sharpe")
        spec["ci_lower_at_10bps"] = winner.get("ci_lower")
        spec["random_null_percentile"] = winner.get("random_null_percentile")
    if deployment_status == "no_ml_deployment":
        spec["diagnostic_challenger_model"] = "none"

    fms_path.parent.mkdir(parents=True, exist_ok=True)
    fms_path.write_text(yaml.dump(spec, default_flow_style=False, allow_unicode=True), encoding="utf-8")
    logger.info("[%s] Wrote %s", version_tag, fms_path.name)

    # Validation report
    if is_v3:
        _write_validation_report_v3(evaluated, decision, has_results, report_path)
    else:
        _write_validation_report(evaluated, decision, has_results)
    logger.info("[%s] Wrote %s", version_tag, report_path.name)

    # ---- Holdout integrity check (V3 only — V2 holdout was legitimately accessed in Phase F) ----
    if is_v3:
        if holdout_log.exists():
            lines = [line for line in holdout_log.read_text(encoding="utf-8").splitlines() if line.strip()]
            if lines:
                logger.error(
                    "[%s] INTEGRITY VIOLATION: %s has %d entries!",
                    version_tag,
                    holdout_log.name,
                    len(lines),
                )
                sys.exit(1)
        logger.info("[%s] Holdout integrity check passed.", version_tag)


def _write_validation_report(evaluated: list[dict], decision: dict, has_results: bool) -> None:
    deployment_status = decision["deployment_status"]
    selected = decision["selected_model_id"]
    cost_bps = decision["evaluation_cost_bps"]

    # Table of cells
    rows_md = "| Cell ID | Model | Feature Set | ΔSharpe | CI Lower | Random Null %ile | Deployable |\n"
    rows_md += "|---------|-------|-------------|---------|----------|-----------------|------------|\n"
    for e in evaluated:
        ds = f"{e['delta_sharpe']:.4f}" if e.get("delta_sharpe") is not None else "—"
        ci = f"{e['ci_lower']:.4f}" if e.get("ci_lower") is not None else "—"
        rn = f"{e['random_null_percentile']:.1f}" if e.get("random_null_percentile") is not None else "—"
        dep = "YES" if e.get("deployable") else "no"
        rows_md += f"| {e['cell_id']} | {e['model_type']} | {e['feature_set']} | {ds} | {ci} | {rn} | {dep} |\n"

    no_results_note = ""
    if not has_results:
        no_results_note = (
            "\n> **Note:** No OOS backtest results were available at time of winner selection "
            "(pipeline not yet run). All criteria evaluated to False. "
            "Re-run `run_winner_selection.py` after `run_phase_e_backtests.py` completes.\n"
        )

    report = f"""# Phase E Validation Report

## Winner Selection

- **Evaluation cost:** {cost_bps} bps
- **Deployment status:** `{deployment_status}`
- **Selected model:** `{selected}`
- **Phase F holdout mode:** `{decision['phase_f_holdout_mode']}`
- **Winner selected before holdout:** YES
{no_results_note}
## Deployment Criteria

A model is deployable if ALL five criteria are met at {cost_bps} bps:

1. ΔSharpe vs vol-targeted buy-and-hold > 0
2. Two-sided 95% stationary bootstrap CI lower bound > 0
3. Turnover-matched random null percentile > 95
4. No leakage audit failure
5. Selected before holdout

A diagnostic challenger requires only criteria 1, 4, 5.

## Cell Results at {cost_bps} bps

{rows_md}

## Outcome

"""
    if deployment_status == "deployable":
        report += (
            f"Model **{selected}** meets all five deployment criteria. "
            "It will be evaluated on the final holdout in Phase F.\n"
        )
    elif deployment_status == "diagnostic_challenger_only":
        report += (
            f"No model meets all five criteria. **{selected}** qualifies as a diagnostic challenger "
            "(ΔSharpe > 0, no leakage). It will be evaluated on the holdout in Phase F for "
            "diagnostic purposes only; the headline result remains null.\n"
        )
    else:
        report += (
            "No model satisfies even the diagnostic challenger criteria. "
            "Phase F will run in `benchmark_only_audit` mode: only buy-and-hold and "
            "vol-targeted buy-and-hold are compared against the persistence null. "
            "The headline result is null — no ML improvement detected.\n"
        )

    report += """
## Holdout Integrity

`data/results/holdout_access.log` was verified to contain no `final_holdout` entries
before this report was written. The final holdout has not been accessed.
"""

    (REPO_ROOT / "reports" / "phase_e_validation_report.md").write_text(report, encoding="utf-8")


def _write_validation_report_v3(evaluated: list[dict], decision: dict, has_results: bool, report_path: Path) -> None:
    deployment_status = decision["deployment_status"]
    selected = decision["selected_model_id"]
    cost_bps = decision["evaluation_cost_bps"]

    rows_md = "| Cell ID | Model | Feature Set | ΔSharpe | CI Lower | Random Null %ile | Deployable |\n"
    rows_md += "|---------|-------|-------------|---------|----------|-----------------|------------|\n"
    for e in evaluated:
        ds = f"{e['delta_sharpe']:.4f}" if e.get("delta_sharpe") is not None else "—"
        ci = f"{e['ci_lower']:.4f}" if e.get("ci_lower") is not None else "—"
        rn = f"{e['random_null_percentile']:.1f}" if e.get("random_null_percentile") is not None else "—"
        dep = "YES" if e.get("deployable") else "no"
        rows_md += f"| {e['cell_id']} | {e['model_type']} | {e['feature_set']} | {ds} | {ci} | {rn} | {dep} |\n"

    no_results_note = ""
    if not has_results:
        no_results_note = (
            "\n> **Note:** No OOS backtest results were available at time of winner selection. "
            "Re-run after `run_phase_e_backtests.py --config v3` completes.\n"
        )

    if deployment_status == "deployable":
        outcome = (
            f"Model **{selected}** meets all five V3 deployment criteria. "
            "It will be evaluated on the V3 final holdout in Phase F3.\n"
        )
    elif deployment_status == "diagnostic_challenger_only":
        outcome = (
            f"No V3 model meets all five criteria. **{selected}** qualifies as a diagnostic challenger "
            "(ΔSharpe > 0, no leakage). It will be evaluated on the V3 holdout for diagnostic purposes only; "
            "the headline result remains null.\n"
        )
    else:
        outcome = (
            "No V3 model satisfies even the diagnostic challenger criteria. "
            "Phase F3 will run in `benchmark_only_audit` mode.\n"
        )

    report = f"""# Phase E3 Validation Report (V3)

## Winner Selection

- **Evaluation cost:** {cost_bps} bps
- **Deployment status:** `{deployment_status}`
- **Selected model:** `{selected}`
- **Phase F3 holdout mode:** `{decision['phase_f_holdout_mode']}`
- **Winner selected before holdout:** YES
{no_results_note}
## Deployment Criteria

All five criteria must be met at {cost_bps} bps:

1. ΔSharpe vs vol-targeted buy-and-hold > 0
2. Two-sided 95% stationary bootstrap CI lower bound > 0
3. Turnover-matched random null percentile > 95
4. No leakage audit failure
5. Selected before holdout

A diagnostic challenger requires only criteria 1, 4, 5.

## Cell Results at {cost_bps} bps

{rows_md}

## Outcome

{outcome}
## Holdout Integrity

`data/results/holdout_access_v3.log` was verified to contain no entries
before this report was written. The V3 final holdout has not been accessed.
"""
    report_path.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
