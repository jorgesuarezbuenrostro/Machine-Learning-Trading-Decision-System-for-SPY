"""F2: Look-once final holdout execution.

This module is called exactly once, in Phase F task F2.

Design:
- execute_final_holdout() is wrapped with @look_once("final_holdout").
  A second call raises HoldoutAlreadyTouchedError.
- state/holdout_access.lock is written at the start of execution.
  The script (run_final_holdout.py) refuses to run if this lock exists.
- Branch B (diagnostic_challenger_only): trains on all training data,
  predicts on holdout, runs backtest as audit_only.
- Branch C (no_ml_deployment, no challenger): benchmarks only.

Data loading note: for H1 (technical feature set), only SPY OHLCV is
required. We load raw SPY data directly rather than via load_final_holdout_panel
to avoid failures from secondary sources (MOVE) that have gaps in the
holdout window due to the raw snapshot fetch date.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from spy_v2.bootstrap import bootstrap_sharpe_difference_ci
from spy_v2.config import BacktestConfig, Config, StrategyConfig
from spy_v2.evaluation import sharpe
from spy_v2.experiments import tune_model_on_outer_fold
from spy_v2.ingest import load_raw
from spy_v2.integrity import look_once
from spy_v2.models import build_model
from spy_v2.nulls import null_turnover_matched_random
from spy_v2.pipeline import _compute_features, _load_pre_window_peak
from spy_v2.preprocessing import FoldPreprocessor
from spy_v2.strategy import BacktestResult, backtest_from_weights, signal_to_weight
from spy_v2.targets import compute_target

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_STATE_DIR = _REPO_ROOT / "state"
_LOCK_FILE = _STATE_DIR / "holdout_access.lock"

logger = logging.getLogger(__name__)

_TECHNICAL_COLS = {
    "price_ema9",
    "price_ma20",
    "price_ma40",
    "price_ma200",
    "ema9_ma20_gap",
    "ma20_ma40_gap",
    "ma40_ma200_gap",
    "ema9_above_ma20",
    "ma20_above_ma40",
    "ma40_above_ma200",
    "return_1d",
    "return_5d",
    "volume_ratio",
    "bollinger_width",
}


@dataclass
class FinalHoldoutResult:
    holdout_mode: str
    audit_only: bool
    deployment_claim_allowed: bool
    ml_predictions_exist: bool
    predictions: pd.DataFrame | None
    backtest: BacktestResult | None
    bh_backtest: BacktestResult | None
    persistence_backtest: BacktestResult | None
    meta: dict


def _load_spy_raw() -> pd.DataFrame:
    """Load raw SPY data, normalize index."""
    spy_raw = load_raw("spy")
    spy_raw.index = pd.to_datetime(spy_raw.index).normalize()
    if spy_raw.index.tz is not None:
        spy_raw.index = spy_raw.index.tz_localize(None)
    return spy_raw


def _nyse_days(start: str, end: str) -> pd.DatetimeIndex:
    nyse = mcal.get_calendar("NYSE")
    sched = nyse.schedule(start, end)
    return sched.index.normalize()


def _load_training_panel() -> pd.DataFrame:
    """Load the pre-holdout clean panel from data/clean/."""
    clean_dir = _REPO_ROOT / "data" / "clean"
    parquets = sorted(clean_dir.glob("panel_*.parquet"))
    if not parquets:
        raise FileNotFoundError("No panel_*.parquet found in data/clean/")
    df = pd.read_parquet(parquets[-1])
    if "date" in df.columns:
        df = df.set_index("date")
    df.index = pd.to_datetime(df.index)
    return df


def _load_feature_panel() -> pd.DataFrame:
    """Load pre-holdout feature panel from data/features/."""
    feat_dir = _REPO_ROOT / "data" / "features"
    parquets = sorted(feat_dir.glob("features_*.parquet"))
    if not parquets:
        raise FileNotFoundError("No features_*.parquet found in data/features/")
    df = pd.read_parquet(parquets[-1])
    if "date" in df.columns:
        df = df.set_index("date")
    df.index = pd.to_datetime(df.index)
    return df


def _build_holdout_spy_panel(
    spy_raw: pd.DataFrame,
    holdout_start: str,
    holdout_end: str,
) -> pd.DataFrame:
    """Build a minimal SPY panel for holdout dates.

    Includes all columns needed for technical features and backtesting.
    """
    days = _nyse_days(holdout_start, holdout_end)
    # Cap to available SPY data
    days = days[days <= spy_raw.index.max()]

    panel = pd.DataFrame(index=days)
    panel["spy_open"] = spy_raw["Open"].reindex(days).astype("float64")
    panel["spy_close"] = spy_raw["Close"].reindex(days).astype("float64")
    panel["spy_volume"] = spy_raw["Volume"].reindex(days).astype("float64")
    panel["spy_high"] = spy_raw["High"].reindex(days).astype("float64")
    panel["spy_low"] = spy_raw["Low"].reindex(days).astype("float64")

    missing = panel[["spy_open", "spy_close"]].isnull().any(axis=1)
    if missing.any():
        raise ValueError(f"SPY holdout panel has NaN on dates: {panel.index[missing].tolist()[:5]}")
    return panel


def _build_holdout_features(
    training_spy: pd.DataFrame,
    holdout_spy: pd.DataFrame,
) -> pd.DataFrame:
    """Compute features for holdout dates using full SPY history.

    Features are computed on the concatenated panel to preserve lookback windows.
    Only holdout rows are returned.
    """
    config_dir = _REPO_ROOT / "config"
    pre_window_peak = _load_pre_window_peak(config_dir)

    # Combine training and holdout SPY for lookback continuity
    combined = pd.concat([training_spy, holdout_spy]).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]

    # _compute_features needs specific column names; map the SPY columns
    feat_panel = combined.rename(columns={})  # already correctly named

    # Add placeholder zeros for non-SPY columns if not present
    # (technical features only need spy_open/spy_close/spy_volume/spy_high/spy_low)
    for col in ("vix_close", "uso_close", "move_close", "tlt_close"):
        if col not in feat_panel.columns:
            feat_panel[col] = 0.0

    feat_df = _compute_features(feat_panel, pre_window_peak)

    return feat_df.reindex(holdout_spy.index)


def _compute_holdout_target(
    spy_raw: pd.DataFrame,
    holdout_days: pd.DatetimeIndex,
) -> pd.Series:
    """Compute forward-return binary target for holdout rows.

    target[t] = 1 if spy_open[t+2] > spy_open[t+1], else 0.
    Uses all available SPY data so the last 2 days of the window have targets.
    """
    spy_open = spy_raw["Open"].copy()
    spy_open.index = pd.to_datetime(spy_open.index).normalize()
    # Build a minimal panel compatible with compute_target
    panel = pd.DataFrame({"spy_open": spy_open})
    target = compute_target(panel)
    return target.reindex(holdout_days)


def _run_persistence_null(panel: pd.DataFrame, strat_cfg: StrategyConfig, cost_bps: float) -> BacktestResult:
    trailing = panel["spy_close"].pct_change(5).shift(1)
    signal = (trailing > 0).astype(float).fillna(0.0)
    weights = signal_to_weight(signal, panel, strat_cfg)
    return backtest_from_weights(weights, panel, BacktestConfig(roundtrip_bps=cost_bps), label="persistence_null")


@look_once("final_holdout")
def execute_final_holdout(freeze: dict, cfg: Config, bs_cfg: dict, thr_cfg: dict, val_cfg: dict) -> FinalHoldoutResult:
    """Execute the final holdout evaluation exactly once.

    Wrapped with @look_once — raises HoldoutAlreadyTouchedError on second call.
    Writes state/holdout_access.lock at execution start.
    """
    _STATE_DIR.mkdir(parents=True, exist_ok=True)
    _LOCK_FILE.write_text(
        json.dumps({"locked_at": datetime.now(tz=UTC).isoformat()}),
        encoding="utf-8",
    )

    holdout_mode = freeze["holdout_mode"]
    strat_cfg = cfg.strategy
    cost_bps = float(freeze.get("evaluation_cost_bps", 10))

    holdout_start = str(cfg.data.holdout_start)

    # Load raw SPY data
    logger.info("Loading raw SPY data for holdout ...")
    spy_raw = _load_spy_raw()
    last_spy_date = spy_raw.index.max().date()
    holdout_end = str(last_spy_date)
    logger.info("Holdout window: %s to %s (SPY snapshot end)", holdout_start, holdout_end)

    training_clean = _load_training_panel()
    holdout_spy = _build_holdout_spy_panel(spy_raw, holdout_start, holdout_end)
    logger.info("Holdout panel: %d rows", len(holdout_spy))

    price_panel_holdout = holdout_spy[["spy_open", "spy_close"]].copy()

    # ---- Vol-targeted buy-and-hold benchmark ----
    logger.info("Running vol-targeted buy-and-hold benchmark ...")
    bh_signal = pd.Series(1.0, index=price_panel_holdout.index)
    bh_weights = signal_to_weight(bh_signal, price_panel_holdout, strat_cfg)
    bh_bt = backtest_from_weights(
        bh_weights, price_panel_holdout, BacktestConfig(roundtrip_bps=0.0), label="vol_bh_holdout"
    )
    bh_sharpe_val = sharpe(bh_bt.net_returns)
    logger.info("Vol-BH Sharpe: %.4f", bh_sharpe_val)

    # ---- Persistence null ----
    logger.info("Running persistence null ...")
    pers_bt = _run_persistence_null(price_panel_holdout, strat_cfg, cost_bps=cost_bps)
    pers_sharpe_val = sharpe(pers_bt.net_returns)
    logger.info("Persistence null Sharpe @%g bps: %.4f", cost_bps, pers_sharpe_val)

    # ---- Branch B (diagnostic_audit) or A (deployment_test) ----
    if holdout_mode in ("deployment_test", "diagnostic_audit"):
        audit_only = holdout_mode == "diagnostic_audit"
        deployment_claim_allowed = not audit_only

        model_type = freeze.get("model_type", "logistic_regression")
        feature_set = freeze.get("feature_set", "technical")
        logger.info(
            "Branch %s: %s × %s",
            "B (audit)" if audit_only else "A (deploy)",
            feature_set,
            model_type,
        )

        # Build holdout features
        holdout_feats = _build_holdout_features(training_clean, holdout_spy)

        # Select feature columns
        if feature_set == "technical":
            feature_cols_set = _TECHNICAL_COLS
        else:
            feature_cols_set = set(holdout_feats.columns)

        # Load training features
        train_panel = _load_feature_panel()
        train_cols = [c for c in train_panel.columns if c in feature_cols_set and c != "target"]

        X_train = train_panel[train_cols].copy()
        y_train = train_panel["target"].copy()
        valid_train = y_train.notna()
        X_train = X_train[valid_train]
        y_train = y_train[valid_train]

        # Tune on full training set via inner CV
        logger.info("Tuning %s on full training set (%d rows) ...", model_type, len(X_train))
        spy_prices_train = training_clean["spy_open"].reindex(X_train.index)
        tune_result = tune_model_on_outer_fold(
            model_type=model_type,
            X_outer_train=X_train,
            y_outer_train=y_train,
            spy_prices_outer_train=spy_prices_train,
            inner_cv_folds=int(val_cfg.get("inner_cv_folds", 5)),
            threshold_grid=thr_cfg["threshold_grid"],
            epsilon=float(thr_cfg["epsilon_sharpe_tie"]),
            cost_bps=float(thr_cfg["threshold_tuning_cost_bps"]),
            outer_fold_id=0,
        )
        logger.info(
            "Best params: %s | threshold: %.3f | delta_sharpe: %.4f",
            tune_result.best_params,
            tune_result.best_threshold,
            tune_result.best_mean_sharpe_delta,
        )

        # Fit preprocessor and final model
        pp = FoldPreprocessor()
        X_train_pp = pp.fit_transform(X_train)
        final_model = build_model(model_type, tune_result.best_params)
        final_model.fit(X_train_pp, y_train)

        # Predict on holdout
        holdout_cols = [c for c in train_cols if c in holdout_feats.columns]
        X_holdout = holdout_feats[holdout_cols].reindex(columns=train_cols)
        X_holdout_pp = pp.transform(X_holdout)

        p_up = pd.Series(
            final_model.predict_proba(X_holdout_pp)[:, 1],
            index=holdout_feats.index,
        )
        threshold = tune_result.best_threshold
        signal = (p_up >= threshold).astype(float)

        common_idx = p_up.index.intersection(price_panel_holdout.index)
        signal = signal.reindex(common_idx).fillna(0.0)
        p_up_aligned = p_up.reindex(common_idx)

        predictions = pd.DataFrame(
            {
                "date": common_idx,
                "p_up": p_up_aligned.values,
                "signal": signal.values,
                "threshold": threshold,
            }
        )

        # Backtest ML strategy
        weights = signal_to_weight(signal, price_panel_holdout.reindex(common_idx), strat_cfg)
        ml_bt = backtest_from_weights(
            weights,
            price_panel_holdout.reindex(weights.index),
            BacktestConfig(roundtrip_bps=cost_bps),
            label="ml_holdout",
        )
        ml_sharpe_val = sharpe(ml_bt.net_returns)
        delta_sharpe = ml_sharpe_val - bh_sharpe_val
        logger.info("ML Sharpe @%g bps: %.4f | ΔSharpe: %.4f", cost_bps, ml_sharpe_val, delta_sharpe)

        # Bootstrap CI
        bs_block = int(bs_cfg.get("block_length", 10))
        bs_n = int(bs_cfg.get("n_resamples", 10000))
        bs_seed = int(bs_cfg.get("bootstrap_seed", 2026))
        try:
            point_diff, ci_lo, ci_hi, p_val = bootstrap_sharpe_difference_ci(
                strategy_returns=ml_bt.net_returns,
                benchmark_returns=bh_bt.net_returns.reindex(ml_bt.net_returns.index),
                alpha=0.05,
                expected_block_length=bs_block,
                n_resamples=bs_n,
                seed=bs_seed,
            )
            bootstrap_result: dict = {
                "sharpe_delta_observed": float(point_diff) if not np.isnan(point_diff) else None,
                "bootstrap_ci_lower_95": float(ci_lo),
                "bootstrap_ci_upper_95": float(ci_hi),
                "two_sided_p_value": float(p_val),
                "ci_lower_positive": bool(ci_lo > 0) if not np.isnan(ci_lo) else None,
            }
        except Exception as exc:
            logger.warning("Bootstrap skipped: %s", exc)
            bootstrap_result = {"sharpe_delta_observed": delta_sharpe}

        # Turnover-matched random null
        n_random = int(bs_cfg.get("n_random_paths", 5000))
        rand_seed = int(bs_cfg.get("random_null_seed", 42))
        try:
            random_signals = null_turnover_matched_random(weights, n_paths=n_random, seed=rand_seed)
            random_sharpes = []
            for sig in random_signals:
                w = signal_to_weight(sig, price_panel_holdout.reindex(sig.index), strat_cfg)
                bt = backtest_from_weights(
                    w,
                    price_panel_holdout.reindex(w.index),
                    BacktestConfig(roundtrip_bps=cost_bps),
                    label="random",
                )
                random_sharpes.append(sharpe(bt.net_returns))
            rand_arr = np.array([s for s in random_sharpes if not np.isnan(s)])
            rand_pct = float(np.mean(rand_arr <= ml_sharpe_val) * 100) if len(rand_arr) > 0 else float("nan")
            random_null_result: dict = {
                "random_null_n_paths": n_random,
                "random_null_mean_sharpe": float(np.mean(rand_arr)) if len(rand_arr) > 0 else None,
                "random_null_p95_sharpe": float(np.percentile(rand_arr, 95)) if len(rand_arr) > 0 else None,
                "ml_sharpe_percentile_in_random": rand_pct,
            }
            logger.info("Random null percentile: %.1f%%", rand_pct)
        except Exception as exc:
            logger.warning("Random null skipped: %s", exc)
            random_null_result = {}

        meta = {
            "holdout_mode": holdout_mode,
            "audit_only": audit_only,
            "deployment_claim_allowed": deployment_claim_allowed,
            "ml_predictions_exist": True,
            "model_type": model_type,
            "feature_set": feature_set,
            "best_params": tune_result.best_params,
            "best_threshold": float(tune_result.best_threshold),
            "holdout_start": holdout_start,
            "holdout_end": holdout_end,
            "n_holdout_rows": int(len(common_idx)),
            "ml_sharpe": ml_sharpe_val,
            "bh_sharpe": bh_sharpe_val,
            "persistence_null_sharpe": pers_sharpe_val,
            "delta_sharpe_vs_vol_bh": delta_sharpe,
            "cost_bps": cost_bps,
            "bootstrap": bootstrap_result,
            "random_null": random_null_result,
        }

        return FinalHoldoutResult(
            holdout_mode=holdout_mode,
            audit_only=audit_only,
            deployment_claim_allowed=deployment_claim_allowed,
            ml_predictions_exist=True,
            predictions=predictions,
            backtest=ml_bt,
            bh_backtest=bh_bt,
            persistence_backtest=pers_bt,
            meta=meta,
        )

    else:
        # Branch C: benchmark_only_audit
        meta = {
            "holdout_mode": "benchmark_only_audit",
            "audit_only": True,
            "deployment_claim_allowed": False,
            "ml_predictions_exist": False,
            "holdout_start": holdout_start,
            "holdout_end": holdout_end,
            "bh_sharpe": bh_sharpe_val,
            "persistence_null_sharpe": pers_sharpe_val,
            "cost_bps": cost_bps,
        }
        return FinalHoldoutResult(
            holdout_mode="benchmark_only_audit",
            audit_only=True,
            deployment_claim_allowed=False,
            ml_predictions_exist=False,
            predictions=None,
            backtest=bh_bt,
            bh_backtest=bh_bt,
            persistence_backtest=pers_bt,
            meta=meta,
        )
