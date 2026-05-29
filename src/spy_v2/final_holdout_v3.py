"""F3-2: V3 look-once final holdout execution (benchmark_only_audit mode).

V3 deployment_status = no_ml_deployment, so this module only executes
Branch C: vol-targeted BH benchmark + persistence null.

Integrity guarantees:
- state/holdout_access_v3.lock is written at start; raises RuntimeError on second call.
- data/results/holdout_access_v3.log gets exactly one JSONL entry per run.
- load_final_holdout_panel_v3() is NOT called here (it writes to the V2 log).
  Raw SPY is loaded directly via load_raw("spy").
- No shift(-n) anywhere in this module.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pandas_market_calendars as mcal

from spy_v2.config import BacktestConfig, StrategyConfig
from spy_v2.evaluation import sharpe
from spy_v2.ingest import load_raw
from spy_v2.strategy import BacktestResult, backtest_from_weights, signal_to_weight

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_STATE_DIR = _REPO_ROOT / "state"
_V3_LOCK_FILE = _STATE_DIR / "holdout_access_v3.lock"
_V3_ACCESS_LOG = _REPO_ROOT / "data" / "results" / "holdout_access_v3.log"

logger = logging.getLogger(__name__)


@dataclass
class FinalHoldoutResultV3:
    holdout_mode: str
    audit_only: bool
    deployment_claim_allowed: bool
    ml_predictions_exist: bool
    bh_backtest: BacktestResult
    persistence_backtest: BacktestResult
    meta: dict


def _nyse_days(start: str, end: str) -> pd.DatetimeIndex:
    nyse = mcal.get_calendar("NYSE")
    sched = nyse.schedule(start, end)
    return sched.index.normalize()


def _build_v3_spy_panel(spy_raw: pd.DataFrame, holdout_start: str, holdout_end: str) -> pd.DataFrame:
    days = _nyse_days(holdout_start, holdout_end)
    days = days[days <= spy_raw.index.max()]
    panel = pd.DataFrame(index=days)
    panel["spy_open"] = spy_raw["Open"].reindex(days).astype("float64")
    panel["spy_close"] = spy_raw["Close"].reindex(days).astype("float64")
    panel["spy_volume"] = spy_raw["Volume"].reindex(days).astype("float64")
    missing = panel[["spy_open", "spy_close"]].isnull().any(axis=1)
    if missing.any():
        raise ValueError(f"SPY V3 holdout panel has {missing.sum()} NaN rows")
    return panel


def _run_persistence_null(panel: pd.DataFrame, strat_cfg: StrategyConfig, cost_bps: float) -> BacktestResult:
    trailing = panel["spy_close"].pct_change(5).shift(1)
    signal = (trailing > 0).astype(float).fillna(0.0)
    weights = signal_to_weight(signal, panel, strat_cfg)
    return backtest_from_weights(weights, panel, BacktestConfig(roundtrip_bps=cost_bps), label="persistence_null_v3")


def execute_final_holdout_v3(
    freeze: dict,
    strat_cfg: StrategyConfig,
    bs_cfg: dict,
    holdout_start: str,
    holdout_end: str,
) -> FinalHoldoutResultV3:
    """Execute the V3 final holdout evaluation exactly once (benchmark_only_audit).

    Raises RuntimeError if state/holdout_access_v3.lock already exists.
    Writes the lock and one JSONL entry to data/results/holdout_access_v3.log.
    """
    if _V3_LOCK_FILE.exists():
        raise RuntimeError(
            "V3 holdout already executed — state/holdout_access_v3.lock exists. "
            "This function may not be called a second time."
        )

    _STATE_DIR.mkdir(parents=True, exist_ok=True)
    _V3_ACCESS_LOG.parent.mkdir(parents=True, exist_ok=True)

    _V3_LOCK_FILE.write_text(json.dumps({"locked_at": datetime.now(tz=UTC).isoformat()}), encoding="utf-8")

    record = {
        "ts": datetime.now(tz=UTC).isoformat(),
        "holdout_id": "final_holdout_v3",
        "holdout_start": holdout_start,
        "holdout_end": holdout_end,
    }
    with _V3_ACCESS_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")

    cost_bps = float(freeze.get("evaluation_cost_bps", 10))

    spy_raw = load_raw("spy")
    spy_raw.index = pd.to_datetime(spy_raw.index).normalize()
    if spy_raw.index.tz is not None:
        spy_raw.index = spy_raw.index.tz_localize(None)

    actual_end = min(holdout_end, str(spy_raw.index.max().date()))
    panel = _build_v3_spy_panel(spy_raw, holdout_start, actual_end)
    logger.info("V3 holdout panel: %d rows (%s to %s)", len(panel), holdout_start, actual_end)

    bh_signal = pd.Series(1.0, index=panel.index)
    bh_weights = signal_to_weight(bh_signal, panel, strat_cfg)
    bh_bt = backtest_from_weights(bh_weights, panel, BacktestConfig(roundtrip_bps=0.0), label="vol_bh_v3_holdout")
    bh_sharpe_val = sharpe(bh_bt.net_returns)
    logger.info("V3 Vol-BH Sharpe: %.4f", bh_sharpe_val)

    pers_bt = _run_persistence_null(panel, strat_cfg, cost_bps)
    pers_sharpe_val = sharpe(pers_bt.net_returns)
    logger.info("V3 Persistence null Sharpe @%g bps: %.4f", cost_bps, pers_sharpe_val)

    meta = {
        "holdout_mode": "benchmark_only_audit",
        "audit_only": True,
        "deployment_claim_allowed": False,
        "ml_predictions_exist": False,
        "holdout_start": holdout_start,
        "holdout_end": actual_end,
        "n_holdout_rows": len(panel),
        "bh_sharpe": bh_sharpe_val,
        "persistence_null_sharpe": pers_sharpe_val,
        "cost_bps": cost_bps,
    }

    return FinalHoldoutResultV3(
        holdout_mode="benchmark_only_audit",
        audit_only=True,
        deployment_claim_allowed=False,
        ml_predictions_exist=False,
        bh_backtest=bh_bt,
        persistence_backtest=pers_bt,
        meta=meta,
    )
