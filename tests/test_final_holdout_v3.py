# tests/test_final_holdout_v3.py
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def _make_spy_raw(tmp_path: Path) -> pd.DataFrame:
    """Minimal SPY-like daily panel from 2015-01-01 to 2020-06-30."""
    idx = pd.date_range("2015-01-01", "2020-06-30", freq="B")
    import numpy as np

    rng = np.random.default_rng(42)
    prices = 200.0 + rng.normal(0, 1, len(idx)).cumsum()
    df = pd.DataFrame(
        {
            "Open": prices,
            "High": prices * 1.01,
            "Low": prices * 0.99,
            "Close": prices * 1.001,
            "Volume": 100_000_000,
        },
        index=idx,
    )
    return df


def test_execute_writes_lock_and_log(tmp_path, monkeypatch):
    """execute_final_holdout_v3 writes the lock file and one log entry."""
    from spy_v2 import final_holdout_v3 as fhv3
    from spy_v2.config import StrategyConfig

    # Redirect paths to tmp_path
    monkeypatch.setattr(fhv3, "_STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(fhv3, "_V3_LOCK_FILE", tmp_path / "state" / "holdout_access_v3.lock")
    monkeypatch.setattr(fhv3, "_V3_ACCESS_LOG", tmp_path / "data" / "results" / "holdout_access_v3.log")
    (tmp_path / "state").mkdir(parents=True)
    (tmp_path / "data" / "results").mkdir(parents=True)

    spy_raw = _make_spy_raw(tmp_path)
    monkeypatch.setattr(fhv3, "load_raw", lambda sym: spy_raw)

    freeze = {
        "evaluation_cost_bps": 10,
        "deployment_status": "no_ml_deployment",
        "holdout_mode": "benchmark_only_audit",
    }
    strat_cfg = StrategyConfig()

    fhv3.execute_final_holdout_v3(
        freeze=freeze,
        strat_cfg=strat_cfg,
        bs_cfg={},
        holdout_start="2017-01-01",
        holdout_end="2020-03-26",
    )

    assert (tmp_path / "state" / "holdout_access_v3.lock").exists()
    log_path = tmp_path / "data" / "results" / "holdout_access_v3.log"
    assert log_path.exists()
    lines = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["holdout_id"] == "final_holdout_v3"


def test_execute_second_call_raises(tmp_path, monkeypatch):
    """Second call to execute_final_holdout_v3 raises RuntimeError when lock exists."""
    from spy_v2 import final_holdout_v3 as fhv3
    from spy_v2.config import StrategyConfig

    lock_file = tmp_path / "holdout_access_v3.lock"
    lock_file.write_text(json.dumps({"locked_at": "2026-01-01T00:00:00+00:00"}), encoding="utf-8")
    monkeypatch.setattr(fhv3, "_V3_LOCK_FILE", lock_file)
    monkeypatch.setattr(fhv3, "_V3_ACCESS_LOG", tmp_path / "holdout_access_v3.log")

    with pytest.raises(RuntimeError, match="already executed"):
        fhv3.execute_final_holdout_v3(
            freeze={"evaluation_cost_bps": 10},
            strat_cfg=StrategyConfig(),
            bs_cfg={},
            holdout_start="2017-01-01",
            holdout_end="2020-03-26",
        )


def test_result_is_benchmark_only(tmp_path, monkeypatch):
    """Result has holdout_mode=benchmark_only_audit and ml_predictions_exist=False."""
    from spy_v2 import final_holdout_v3 as fhv3
    from spy_v2.config import StrategyConfig

    monkeypatch.setattr(fhv3, "_STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(fhv3, "_V3_LOCK_FILE", tmp_path / "state" / "holdout_access_v3.lock")
    monkeypatch.setattr(fhv3, "_V3_ACCESS_LOG", tmp_path / "data" / "results" / "holdout_access_v3.log")
    (tmp_path / "state").mkdir(parents=True)
    (tmp_path / "data" / "results").mkdir(parents=True)

    spy_raw = _make_spy_raw(tmp_path)
    monkeypatch.setattr(fhv3, "load_raw", lambda sym: spy_raw)

    result = fhv3.execute_final_holdout_v3(
        freeze={"evaluation_cost_bps": 10},
        strat_cfg=StrategyConfig(),
        bs_cfg={},
        holdout_start="2017-01-01",
        holdout_end="2020-03-26",
    )
    assert result.holdout_mode == "benchmark_only_audit"
    assert result.ml_predictions_exist is False
    assert result.deployment_claim_allowed is False
    assert result.audit_only is True
    assert result.bh_backtest is not None
    assert result.persistence_backtest is not None
    assert "bh_sharpe" in result.meta
    assert "n_holdout_rows" in result.meta


def test_meta_has_required_fields(tmp_path, monkeypatch):
    """meta dict contains all required fields."""
    from spy_v2 import final_holdout_v3 as fhv3
    from spy_v2.config import StrategyConfig

    monkeypatch.setattr(fhv3, "_STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(fhv3, "_V3_LOCK_FILE", tmp_path / "state" / "holdout_access_v3.lock")
    monkeypatch.setattr(fhv3, "_V3_ACCESS_LOG", tmp_path / "data" / "results" / "holdout_access_v3.log")
    (tmp_path / "state").mkdir(parents=True)
    (tmp_path / "data" / "results").mkdir(parents=True)

    spy_raw = _make_spy_raw(tmp_path)
    monkeypatch.setattr(fhv3, "load_raw", lambda sym: spy_raw)

    result = fhv3.execute_final_holdout_v3(
        freeze={"evaluation_cost_bps": 10},
        strat_cfg=StrategyConfig(),
        bs_cfg={},
        holdout_start="2017-01-01",
        holdout_end="2020-03-26",
    )
    required = {
        "holdout_mode",
        "audit_only",
        "deployment_claim_allowed",
        "ml_predictions_exist",
        "holdout_start",
        "holdout_end",
        "n_holdout_rows",
        "bh_sharpe",
        "persistence_null_sharpe",
        "cost_bps",
    }
    assert required.issubset(set(result.meta.keys()))
