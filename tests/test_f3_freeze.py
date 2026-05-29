# tests/test_f3_freeze.py
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def test_freeze_reads_v3_spec(tmp_path, monkeypatch):
    """run_phase_f3_freeze reads config/v3/final_model_spec_v3.yaml."""
    spec_dir = tmp_path / "config" / "v3"
    spec_dir.mkdir(parents=True)
    (spec_dir / "final_model_spec_v3.yaml").write_text(
        "deployment_status: no_ml_deployment\n"
        "phase_f_holdout_mode: benchmark_only_audit\n"
        "winner_selected_before_holdout: true\n"
        "selected_model_id: none\n"
        "evaluation_cost_bps: 10\n",
        encoding="utf-8",
    )
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()

    import subprocess

    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_phase_f3_freeze.py"), "--repo-root", str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    freeze_path = state_dir / "final_model_freeze_v3.json"
    assert freeze_path.exists()
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    assert freeze["deployment_status"] == "no_ml_deployment"
    assert freeze["holdout_mode"] == "benchmark_only_audit"
    assert freeze["deployment_confidence"] == "low_audit"
    assert freeze["winner_selected_before_holdout"] is True


def test_freeze_writes_report(tmp_path):
    """run_phase_f3_freeze writes reports/final_model_freeze_v3.md."""
    import subprocess

    spec_dir = tmp_path / "config" / "v3"
    spec_dir.mkdir(parents=True)
    (spec_dir / "final_model_spec_v3.yaml").write_text(
        "deployment_status: no_ml_deployment\n"
        "phase_f_holdout_mode: benchmark_only_audit\n"
        "winner_selected_before_holdout: true\n"
        "selected_model_id: none\n"
        "evaluation_cost_bps: 10\n",
        encoding="utf-8",
    )
    (tmp_path / "state").mkdir()
    (tmp_path / "reports").mkdir()
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_phase_f3_freeze.py"), "--repo-root", str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert (tmp_path / "reports" / "final_model_freeze_v3.md").exists()
