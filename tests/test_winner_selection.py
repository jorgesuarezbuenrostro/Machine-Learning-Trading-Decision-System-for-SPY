"""Tests for E10: winner selection and no-deployment branch."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_winner_selection import _evaluate_deployment_criteria  # noqa: E402

# ---------------------------------------------------------------------------
# Deployment criteria logic
# ---------------------------------------------------------------------------


def _make_result(**kwargs) -> dict:
    defaults = {
        "delta_sharpe": 0.5,
        "ci_lower": 0.1,
        "random_null_percentile": 96.0,
        "leakage_audit_failed": False,
    }
    defaults.update(kwargs)
    return defaults


def test_all_criteria_met_is_deployable():
    result = _make_result()
    crit = _evaluate_deployment_criteria(result)
    assert crit["deployable"] is True


def test_negative_delta_sharpe_not_deployable():
    result = _make_result(delta_sharpe=-0.1)
    crit = _evaluate_deployment_criteria(result)
    assert crit["deployable"] is False
    assert crit["c1_delta_sharpe_positive"] is False


def test_zero_delta_sharpe_not_deployable():
    result = _make_result(delta_sharpe=0.0)
    crit = _evaluate_deployment_criteria(result)
    assert crit["c1_delta_sharpe_positive"] is False


def test_negative_ci_lower_not_deployable():
    result = _make_result(ci_lower=-0.1)
    crit = _evaluate_deployment_criteria(result)
    assert crit["deployable"] is False
    assert crit["c2_ci_lower_positive"] is False


def test_low_random_null_percentile_not_deployable():
    result = _make_result(random_null_percentile=90.0)
    crit = _evaluate_deployment_criteria(result)
    assert crit["deployable"] is False
    assert crit["c3_random_null_percentile_gt95"] is False


def test_leakage_failure_not_deployable():
    result = _make_result(leakage_audit_failed=True)
    crit = _evaluate_deployment_criteria(result)
    assert crit["deployable"] is False
    assert crit["c4_no_leakage_failure"] is False


def test_c5_always_true():
    """Selected before holdout is always satisfied in Phase E."""
    result = _make_result()
    crit = _evaluate_deployment_criteria(result)
    assert crit["c5_selected_before_holdout"] is True


def test_diagnostic_eligible_when_c1_c4_c5_met():
    """A model failing c2 or c3 but passing c1/c4/c5 is diagnostic-eligible."""
    result = _make_result(ci_lower=-0.5, random_null_percentile=50.0)
    crit = _evaluate_deployment_criteria(result)
    assert crit["deployable"] is False
    assert crit["diagnostic_eligible"] is True


def test_not_diagnostic_when_c1_fails():
    result = _make_result(delta_sharpe=-0.1, ci_lower=-0.5, random_null_percentile=50.0)
    crit = _evaluate_deployment_criteria(result)
    assert crit["diagnostic_eligible"] is False


# ---------------------------------------------------------------------------
# Output files exist and have required structure
# ---------------------------------------------------------------------------


def test_final_model_spec_exists():
    fms = REPO_ROOT / "config" / "final_model_spec.yaml"
    assert fms.exists(), "final_model_spec.yaml not generated — run run_winner_selection.py"


def test_final_model_spec_has_deployment_status():
    fms = REPO_ROOT / "config" / "final_model_spec.yaml"
    if not fms.exists():
        pytest.skip("final_model_spec.yaml not yet generated")
    data = yaml.safe_load(fms.read_text(encoding="utf-8"))
    assert "deployment_status" in data


def test_final_model_spec_winner_selected_before_holdout():
    fms = REPO_ROOT / "config" / "final_model_spec.yaml"
    if not fms.exists():
        pytest.skip("final_model_spec.yaml not yet generated")
    data = yaml.safe_load(fms.read_text(encoding="utf-8"))
    assert data.get("winner_selected_before_holdout") is True


def test_model_selection_decision_exists():
    msd = REPO_ROOT / "data" / "results" / "phase_e" / "model_selection_decision.json"
    assert msd.exists(), "model_selection_decision.json not generated — run run_winner_selection.py"


def test_model_selection_decision_required_keys():
    msd = REPO_ROOT / "data" / "results" / "phase_e" / "model_selection_decision.json"
    if not msd.exists():
        pytest.skip("model_selection_decision.json not yet generated")
    data = json.loads(msd.read_text(encoding="utf-8"))
    for key in ("deployment_status", "selected_model_id", "selection_criteria_met"):
        assert key in data, f"Missing key: {key}"


def test_validation_report_exists():
    report = REPO_ROOT / "reports" / "phase_e_validation_report.md"
    assert report.exists(), "phase_e_validation_report.md not generated — run run_winner_selection.py"


def test_no_ml_deployment_status_when_no_results():
    """When no backtest results exist, deployment_status must be no_ml_deployment."""
    msd = REPO_ROOT / "data" / "results" / "phase_e" / "model_selection_decision.json"
    if not msd.exists():
        pytest.skip("model_selection_decision.json not yet generated")
    data = json.loads(msd.read_text(encoding="utf-8"))
    if not data.get("has_backtest_results", True):
        assert data["deployment_status"] == "no_ml_deployment"
