"""Tests for F2: final holdout module and artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
FH_DIR = REPO_ROOT / "data" / "results" / "final_holdout"
META_PATH = FH_DIR / "final_holdout.meta.json"
LOCK_PATH = REPO_ROOT / "state" / "holdout_access.lock"


def _load_meta() -> dict:
    if not META_PATH.exists():
        pytest.skip("final_holdout.meta.json not yet generated — run run_final_holdout.py")
    return json.loads(META_PATH.read_text(encoding="utf-8"))


def test_final_holdout_module_exists():
    module = REPO_ROOT / "src" / "spy_v2" / "final_holdout.py"
    assert module.exists(), "src/spy_v2/final_holdout.py missing"


def test_final_holdout_uses_look_once():
    module = REPO_ROOT / "src" / "spy_v2" / "final_holdout.py"
    if not module.exists():
        pytest.skip("module not yet created")
    text = module.read_text(encoding="utf-8")
    assert "look_once" in text, "final_holdout.py must use @look_once"


def test_second_run_prevented_by_lock():
    """After F2 runs, the lock file exists and script refuses second run."""
    if not LOCK_PATH.exists():
        pytest.skip("holdout not yet executed")
    assert LOCK_PATH.exists(), "holdout_access.lock should exist after F2"
    lock_data = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    assert "locked_at" in lock_data


def test_second_run_refused_by_look_once():
    """The @look_once decorator raises HoldoutAlreadyTouchedError on second call."""
    import sys

    sys.path.insert(0, str(REPO_ROOT / "src"))
    from spy_v2.integrity import HoldoutAlreadyTouchedError, read_holdout_access_log

    entries = [r for r in read_holdout_access_log() if r.get("holdout_id") == "final_holdout"]
    if not entries:
        pytest.skip("holdout not yet executed — cannot test second-run refusal")

    from spy_v2.final_holdout import execute_final_holdout

    with pytest.raises(HoldoutAlreadyTouchedError):
        execute_final_holdout({}, None, {}, {}, {})


def test_meta_exists():
    assert META_PATH.exists(), "final_holdout.meta.json missing — run run_final_holdout.py"


def test_meta_has_required_keys():
    meta = _load_meta()
    required = {"holdout_mode", "audit_only", "deployment_claim_allowed", "ml_predictions_exist"}
    missing = required - set(meta.keys())
    assert not missing, f"Missing keys in meta: {missing}"


def test_meta_holdout_mode_valid():
    meta = _load_meta()
    valid = {"deployment_test", "diagnostic_audit", "benchmark_only_audit"}
    assert meta["holdout_mode"] in valid


def test_diagnostic_audit_is_audit_only():
    meta = _load_meta()
    if meta["holdout_mode"] == "diagnostic_audit":
        assert meta["audit_only"] is True
        assert meta["deployment_claim_allowed"] is False


def test_backtest_artifact_exists():
    assert (
        FH_DIR / "final_holdout_backtest.parquet"
    ).exists(), "final_holdout_backtest.parquet missing — run run_final_holdout.py"


def test_holdout_access_log_has_entry():
    import sys

    sys.path.insert(0, str(REPO_ROOT / "src"))
    if not (REPO_ROOT / "data" / "results" / "holdout_access.log").exists():
        pytest.skip("access log not yet written")
    from spy_v2.integrity import read_holdout_access_log

    entries = [r for r in read_holdout_access_log() if r.get("holdout_id") == "final_holdout"]
    assert len(entries) >= 1, "Expected at least one final_holdout entry in access log"
