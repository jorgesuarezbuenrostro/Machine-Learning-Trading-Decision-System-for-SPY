import json
import re
from pathlib import Path

import pytest

import spy_v2.logging as log_mod
from spy_v2.config import load_config

REPO_ROOT = Path(__file__).parent.parent
CONFIG_DIR = REPO_ROOT / "config"


@pytest.fixture
def cfg():
    return load_config(CONFIG_DIR)


@pytest.fixture(autouse=True)
def isolate_logging_state(tmp_path, monkeypatch):
    """Each test gets a private state dir and fresh module globals."""
    monkeypatch.setattr(log_mod, "_STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(log_mod, "_current_run_id", "no-run")
    monkeypatch.setattr(log_mod, "_console_configured", False)
    yield


# ---------------------------------------------------------------------------
# AC: init_run format
# ---------------------------------------------------------------------------


def test_init_run_returns_valid_run_id_format(cfg):
    run_id = log_mod.init_run(cfg, "test-command")
    assert re.match(
        r"^\d{4}-\d{2}-\d{2}T\d{6}Z_[0-9a-f]{8}$", run_id
    ), f"run_id {run_id!r} does not match YYYY-MM-DDTHHMMSSZ_<sha8>"


# ---------------------------------------------------------------------------
# AC: audit.jsonl append-only; size grows monotonically
# ---------------------------------------------------------------------------


def test_two_consecutive_init_run_appends_two_records(cfg, tmp_path):
    state_dir = tmp_path / "state"

    log_mod.init_run(cfg, "first")
    size_after_first = (state_dir / "audit.jsonl").stat().st_size

    log_mod.init_run(cfg, "second")
    size_after_second = (state_dir / "audit.jsonl").stat().st_size

    assert size_after_second > size_after_first

    lines = (state_dir / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    assert sum(1 for line in lines if json.loads(line)["event"] == "run_start") == 2


def test_audit_file_size_grows_monotonically(cfg, tmp_path):
    state_dir = tmp_path / "state"
    sizes = []
    for i in range(3):
        run_id = log_mod.init_run(cfg, f"run-{i}")
        log_mod.finalize_run(run_id, "ok")
        sizes.append((state_dir / "audit.jsonl").stat().st_size)
    assert sizes == sorted(sizes)
    assert all(s > 0 for s in sizes)


# ---------------------------------------------------------------------------
# AC: file output is one JSON object per line with required schema
# ---------------------------------------------------------------------------


def test_audit_jsonl_records_have_required_schema(cfg, tmp_path):
    state_dir = tmp_path / "state"
    run_id = log_mod.init_run(cfg, "schema-test")
    log_mod.finalize_run(run_id, "ok")

    lines = (state_dir / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    assert lines, "audit.jsonl must not be empty"
    for line in lines:
        record = json.loads(line)  # raises if not valid JSON
        assert "ts" in record
        assert "run_id" in record
        assert "event" in record
        assert "payload" in record


# ---------------------------------------------------------------------------
# AC: paired start/end records
# ---------------------------------------------------------------------------


def test_paired_run_start_and_run_end(cfg, tmp_path):
    state_dir = tmp_path / "state"
    run_id = log_mod.init_run(cfg, "paired-test")
    log_mod.finalize_run(run_id, "ok")

    records = [
        json.loads(line)
        for line in (state_dir / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    run_records = [r for r in records if r["run_id"] == run_id]
    events = [r["event"] for r in run_records]
    assert "run_start" in events
    assert "run_end" in events


def test_finalize_run_writes_status_and_detail_in_payload(cfg, tmp_path):
    state_dir = tmp_path / "state"
    run_id = log_mod.init_run(cfg, "error-test")
    log_mod.finalize_run(run_id, "error", detail="something went wrong")

    records = [
        json.loads(line)
        for line in (state_dir / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    end_record = next(r for r in records if r["event"] == "run_end")
    assert end_record["payload"]["status"] == "error"
    assert end_record["payload"]["detail"] == "something went wrong"


# ---------------------------------------------------------------------------
# AC: console output human-readable; get_logger usable
# ---------------------------------------------------------------------------


def test_get_logger_returns_usable_logger_with_placeholder_syntax(cfg):
    log_mod.init_run(cfg, "logger-test")
    log = log_mod.get_logger("spy_v2.test")
    # Must not raise; uses {} placeholder syntax (not f-string)
    log.debug("placeholder test val={v}", v=42)


def test_get_logger_binds_run_id_and_module(cfg):
    run_id = log_mod.init_run(cfg, "bind-test")
    assert log_mod._current_run_id == run_id
    log = log_mod.get_logger("spy_v2.test")
    # _options[-1] is the dict of extras bound via logger.bind()
    bound_extra = log._options[-1]  # type: ignore[index]
    assert bound_extra["run_id"] == run_id
    assert bound_extra["module"] == "spy_v2.test"
