"""Tests for F1: final model freeze artifact."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
FREEZE_PATH = REPO_ROOT / "state" / "final_model_freeze.json"


def _load_freeze() -> dict:
    if not FREEZE_PATH.exists():
        pytest.skip("state/final_model_freeze.json not yet generated — run run_phase_f_freeze.py")
    return json.loads(FREEZE_PATH.read_text(encoding="utf-8"))


def test_freeze_exists():
    assert FREEZE_PATH.exists(), "state/final_model_freeze.json missing"


def test_freeze_has_required_keys():
    data = _load_freeze()
    required = {"deployment_status", "deployment_confidence", "holdout_mode"}
    missing = required - set(data.keys())
    assert not missing, f"Missing keys: {missing}"


def test_deployment_confidence_valid():
    data = _load_freeze()
    valid = {"high", "medium", "low_audit"}
    assert (
        data["deployment_confidence"] in valid
    ), f"deployment_confidence={data['deployment_confidence']} must be one of {valid}"


def test_holdout_mode_valid():
    data = _load_freeze()
    valid = {"deployment_test", "diagnostic_audit", "benchmark_only_audit"}
    assert data["holdout_mode"] in valid, f"holdout_mode={data['holdout_mode']} must be one of {valid}"


def test_deployment_status_valid():
    data = _load_freeze()
    valid = {"deployable", "diagnostic_challenger_only", "no_ml_deployment"}
    assert data["deployment_status"] in valid, f"deployment_status={data['deployment_status']} not valid"


def test_winner_selected_before_holdout():
    data = _load_freeze()
    assert data.get("winner_selected_before_holdout") is True


def test_freeze_has_git_commit():
    data = _load_freeze()
    assert "git_commit_at_freeze" in data
    assert data["git_commit_at_freeze"] != ""


def test_freeze_has_frozen_at_timestamp():
    data = _load_freeze()
    assert "frozen_at" in data
    ts = data["frozen_at"]
    assert "2026" in ts or "2025" in ts


def test_diagnostic_challenger_gets_low_audit():
    data = _load_freeze()
    if data["deployment_status"] == "diagnostic_challenger_only":
        assert data["deployment_confidence"] == "low_audit"


def test_diagnostic_challenger_holdout_mode():
    data = _load_freeze()
    if data["deployment_status"] == "diagnostic_challenger_only":
        assert data["holdout_mode"] == "diagnostic_audit"
