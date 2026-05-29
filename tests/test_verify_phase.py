"""Integration tests for scripts/verify_phase.py.

These run the script in a subprocess — exit code 0 = all checks passed.
A6/A7 artifact checks are WARN (not FAIL) when pipeline hasn't been run, so
the tasks still exit 0 even in a fresh checkout.
"""

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
PYTHON = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
VERIFY = REPO_ROOT / "scripts" / "verify_phase.py"


def _run(*args, timeout: int = 90) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(PYTHON), str(VERIFY)] + list(args),
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        timeout=timeout,
    )


# ---------------------------------------------------------------------------
# AC: individual task checks exit 0
# ---------------------------------------------------------------------------


def test_verify_task_a1_exits_zero():
    r = _run("--task", "A1")
    assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"


def test_verify_task_a2_exits_zero():
    r = _run("--task", "A2")
    assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"


def test_verify_task_a4_exits_zero():
    r = _run("--task", "A4")
    assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"


def test_verify_task_a5_exits_zero():
    r = _run("--task", "A5")
    assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"


def test_verify_task_a6_exits_zero():
    r = _run("--task", "A6")
    assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"


def test_verify_task_a7_exits_zero():
    r = _run("--task", "A7")
    assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"


# ---------------------------------------------------------------------------
# AC: full phase A exits 0 and generates report
# ---------------------------------------------------------------------------


def test_verify_phase_a_exits_zero():
    r = _run("--phase", "A", timeout=120)
    assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"


def test_verify_phase_a_generates_report():
    _run("--phase", "A", timeout=120)
    report_path = REPO_ROOT / "reports" / "phase_a_report.md"
    assert report_path.exists(), "phase_a_report.md not generated"
    content = report_path.read_text()
    assert "Phase A Verification Report" in content


# ---------------------------------------------------------------------------
# Phase D task checks
# ---------------------------------------------------------------------------


def test_verify_task_d0_exits_zero():
    r = _run("--task", "D0")
    assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"


def test_verify_task_d1_exits_zero():
    r = _run("--task", "D1")
    assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"


def test_verify_task_d2_exits_zero():
    r = _run("--task", "D2")
    assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"


def test_verify_task_d3_exits_zero():
    r = _run("--task", "D3")
    assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"


def test_verify_task_d4_exits_zero():
    r = _run("--task", "D4")
    assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"


def test_verify_task_d5_exits_zero():
    r = _run("--task", "D5")
    assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"


def test_verify_task_d6_exits_zero():
    r = _run("--task", "D6")
    assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"


def test_verify_task_d7_exits_zero():
    r = _run("--task", "D7")
    assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"


def test_verify_task_d8_exits_zero():
    r = _run("--task", "D8")
    assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"


def test_verify_task_d9_exits_zero():
    r = _run("--task", "D9", timeout=120)
    assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"


def test_verify_task_d10_exits_zero():
    r = _run("--task", "D10", timeout=120)
    assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"
