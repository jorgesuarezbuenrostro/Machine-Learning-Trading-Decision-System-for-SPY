import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

import spy_v2.integrity as integrity_mod
from spy_v2.config import load_config
from spy_v2.integrity import (
    HoldoutAlreadyTouchedError,
    LagContract,
    leakage_check,
    look_once,
    read_holdout_access_log,
)

REPO_ROOT = Path(__file__).parent.parent
CONFIG_DIR = REPO_ROOT / "config"


@pytest.fixture
def cfg():
    return load_config(CONFIG_DIR)


@pytest.fixture(autouse=True)
def isolate_access_log(tmp_path, monkeypatch):
    """Each test gets a private access log; env override is unset by default."""
    log_path = tmp_path / "holdout_access.log"
    monkeypatch.setattr(integrity_mod, "_ACCESS_LOG", log_path)
    monkeypatch.delenv("SPY_V2_OVERRIDE_HOLDOUT_LOCK", raising=False)
    yield log_path


# ---------------------------------------------------------------------------
# AC: first call succeeds; record written with override=False
# ---------------------------------------------------------------------------


def test_look_once_first_call_returns_result():
    @look_once("test_holdout")
    def load_data():
        return "payload"

    assert load_data() == "payload"


def test_look_once_first_call_writes_record_with_override_false(isolate_access_log):
    @look_once("test_holdout")
    def load_data():
        return "payload"

    load_data()

    records = read_holdout_access_log()
    assert len(records) == 1
    assert records[0]["holdout_id"] == "test_holdout"
    assert records[0]["override"] is False


# ---------------------------------------------------------------------------
# AC: second call raises HoldoutAlreadyTouchedError
# ---------------------------------------------------------------------------


def test_look_once_second_call_raises():
    @look_once("test_holdout")
    def load_data():
        return "payload"

    load_data()
    with pytest.raises(HoldoutAlreadyTouchedError):
        load_data()


# ---------------------------------------------------------------------------
# AC: override env var permits second call; writes override=True record
# ---------------------------------------------------------------------------


def test_look_once_override_env_var_permits_second_call(monkeypatch):
    @look_once("test_holdout")
    def load_data():
        return "payload"

    load_data()
    monkeypatch.setenv("SPY_V2_OVERRIDE_HOLDOUT_LOCK", "1")
    assert load_data() == "payload"


def test_look_once_override_writes_second_record_with_override_true(monkeypatch):
    @look_once("test_holdout")
    def load_data():
        return "payload"

    load_data()
    monkeypatch.setenv("SPY_V2_OVERRIDE_HOLDOUT_LOCK", "1")
    load_data()

    records = read_holdout_access_log()
    assert len(records) == 2
    assert records[1]["override"] is True


# ---------------------------------------------------------------------------
# AC: access log JSONL schema — required fields present
# ---------------------------------------------------------------------------


def test_access_log_record_has_required_fields():
    @look_once("schema_test")
    def load_data():
        return "payload"

    load_data()

    records = read_holdout_access_log()
    assert records, "access log must not be empty"
    r = records[0]
    for field in ("ts", "run_id", "git_commit", "caller_module", "holdout_id", "override"):
        assert field in r, f"missing field: {field}"


# ---------------------------------------------------------------------------
# AC: leakage_check stub raises NotImplementedError with Phase-C reference
# ---------------------------------------------------------------------------


def test_leakage_check_raises_not_implemented():
    with pytest.raises(NotImplementedError, match="Phase C"):
        leakage_check(pd.DataFrame(), {})


# ---------------------------------------------------------------------------
# AC: run_hash deterministic across subprocess invocations
# ---------------------------------------------------------------------------


def test_run_hash_deterministic_across_subprocesses():
    src_dir = str(REPO_ROOT / "src")
    config_path = str(CONFIG_DIR)

    script = (
        f"import sys; sys.path.insert(0, {src_dir!r})\n"
        f"import warnings; warnings.filterwarnings('ignore')\n"
        f"from spy_v2.config import load_config\n"
        f"from spy_v2.integrity import run_hash\n"
        f"from pathlib import Path\n"
        f"cfg = load_config(Path({config_path!r}))\n"
        f"print(run_hash(cfg))\n"
    )

    r1 = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    r2 = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert r1.returncode == 0, r1.stderr
    assert r2.returncode == 0, r2.stderr
    assert r1.stdout.strip() == r2.stdout.strip()
    assert r1.stdout.strip()


# ---------------------------------------------------------------------------
# AC: LagContract is importable and accepts required fields
# ---------------------------------------------------------------------------


def test_lag_contract_accepts_valid_fields():
    contract = LagContract(
        feature="rsi_14",
        min_lag=1,
        source_columns=["spy_close"],
        description="14-day RSI computed from SPY close prices",
    )
    assert contract.feature == "rsi_14"
    assert contract.min_lag == 1
