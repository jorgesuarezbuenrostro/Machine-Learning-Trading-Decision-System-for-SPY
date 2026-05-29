#!/usr/bin/env python
"""E6: Run backtests and null comparisons for Phase E OOS predictions.

Usage:
    python scripts/run_phase_e_backtests.py

Reads:
    data/results/phase_e/predictions_*.parquet
    config/costs.yaml, config/strategy.yaml, config/bootstrap.yaml

Writes:
    data/results/phase_e/backtests/<experiment_id>_<bps>bps.parquet + .meta.json
    data/results/phase_e/comparisons/<experiment_id>.json
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.bootstrap import bootstrap_sharpe_difference_ci  # noqa: E402
from spy_v2.config import BacktestConfig, StrategyConfig, load_config  # noqa: E402
from spy_v2.evaluation import sharpe  # noqa: E402
from spy_v2.nulls import null_turnover_matched_random  # noqa: E402
from spy_v2.strategy import backtest_from_weights, signal_to_weight  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def _load_price_panel(repo_root: Path) -> pd.DataFrame | None:
    """Load SPY open/close prices from the clean panel."""
    # Try clean panel first (authoritative price source)
    clean_dir = repo_root / "data" / "clean"
    if clean_dir.exists():
        parquets = sorted(clean_dir.glob("panel_*.parquet"))
        if parquets:
            df = pd.read_parquet(parquets[-1])
            if "date" in df.columns:
                df = df.set_index("date")
            df.index = pd.to_datetime(df.index)
            cols = [c for c in ("spy_open", "spy_close") if c in df.columns]
            if cols:
                return df[cols]
    # Fallback: feature panel (features_*.parquet)
    features_dir = repo_root / "data" / "features"
    if features_dir.exists():
        parquets = sorted(features_dir.glob("features_*.parquet"))
        if parquets:
            df = pd.read_parquet(parquets[-1])
            if "date" in df.columns:
                df = df.set_index("date")
            df.index = pd.to_datetime(df.index)
            cols = [c for c in ("spy_open", "spy_close") if c in df.columns]
            if cols:
                return df[cols]
    return None


def _load_price_panel_v3(repo_root: Path) -> pd.DataFrame | None:
    """Load SPY open/close prices from the V3 clean panel."""
    clean_dir = repo_root / "data" / "clean" / "v3"
    if clean_dir.exists():
        parquets = sorted(clean_dir.glob("panel_*.parquet"))
        if parquets:
            df = pd.read_parquet(parquets[-1])
            if "date" in df.columns:
                df = df.set_index("date")
            df.index = pd.to_datetime(df.index)
            cols = [c for c in ("spy_open", "spy_close") if c in df.columns]
            if cols:
                return df[cols]
    return None


def _make_signal_from_predictions(
    preds: pd.DataFrame,
    threshold: float | None = None,
) -> pd.Series:
    """Convert prediction DataFrame to binary signal Series.

    Uses per-row threshold (fold-specific tuned threshold) unless overridden.
    """
    preds = preds.set_index("date").sort_index()
    if threshold is not None:
        return (preds["p_up"] >= threshold).astype(float)
    # Use per-row threshold (each fold's tuned threshold is stored in the row)
    return (preds["p_up"] >= preds["threshold"]).astype(float)


def _run_ml_backtests(
    preds: pd.DataFrame,
    panel: pd.DataFrame,
    strat_cfg: StrategyConfig,
    cost_sweep: list[float],
    bt_dir: Path,
    experiment_id: str,
) -> dict[float, float]:
    """Run vol-targeted ML strategy backtest at each cost level. Returns {bps: sharpe}."""
    signal = _make_signal_from_predictions(preds)
    weights = signal_to_weight(signal, panel.reindex(signal.index), strat_cfg)
    sharpes = {}
    for bps in cost_sweep:
        bt_cfg = BacktestConfig(roundtrip_bps=bps)
        result = backtest_from_weights(
            weights,
            panel.reindex(weights.index),
            bt_cfg,
            label=f"{experiment_id}_{bps}bps",
        )
        out_path = bt_dir / f"{experiment_id}_{int(bps)}bps.parquet"
        result.to_parquet(out_path)
        sharpes[bps] = sharpe(result.net_returns)
        logger.info("  ML backtest @%g bps: Sharpe=%.4f", bps, sharpes[bps])
    return sharpes


def _run_bh_backtest(
    panel: pd.DataFrame,
    strat_cfg: StrategyConfig,
    cost_bps: float,
) -> float:
    """Vol-targeted buy-and-hold Sharpe at zero cost (benchmark)."""
    signal = pd.Series(1.0, index=panel.index)
    weights = signal_to_weight(signal, panel, strat_cfg)
    bt_cfg = BacktestConfig(roundtrip_bps=0.0)
    result = backtest_from_weights(weights, panel, bt_cfg, label="vol_bh")
    return sharpe(result.net_returns)


def _run_persistence_null(
    panel: pd.DataFrame,
    strat_cfg: StrategyConfig,
    cost_bps: float = 10.0,
) -> float:
    """Persistence null Sharpe."""
    trailing = panel["spy_close"].pct_change(5).shift(1)
    signal = (trailing > 0).astype(float).fillna(0.0)
    weights = signal_to_weight(signal, panel, strat_cfg)
    bt_cfg = BacktestConfig(roundtrip_bps=cost_bps)
    result = backtest_from_weights(weights, panel, bt_cfg, label="persistence_null")
    return sharpe(result.net_returns)


def _run_random_null(
    weights_ml: pd.Series,
    panel: pd.DataFrame,
    strat_cfg: StrategyConfig,
    cost_bps: float,
    n_paths: int,
    seed: int,
) -> dict:
    """Turnover-matched random null: n_paths Sharpes → percentile of ML Sharpe."""
    random_signals = null_turnover_matched_random(weights_ml, n_paths=n_paths, seed=seed)
    random_sharpes = []
    for sig in random_signals:
        w = signal_to_weight(sig, panel.reindex(sig.index), strat_cfg)
        bt = backtest_from_weights(w, panel.reindex(w.index), BacktestConfig(roundtrip_bps=cost_bps), label="random")
        random_sharpes.append(sharpe(bt.net_returns))
    random_sharpes_arr = np.array([s for s in random_sharpes if not np.isnan(s)])
    ml_weights = (
        signal_to_weight(
            _make_signal_from_predictions_from_weights(weights_ml),
            panel.reindex(weights_ml.index),
            strat_cfg,
        )
        if False
        else weights_ml
    )

    bt_ml = backtest_from_weights(
        ml_weights,
        panel.reindex(ml_weights.index),
        BacktestConfig(roundtrip_bps=cost_bps),
        label="ml",
    )
    ml_sharpe = sharpe(bt_ml.net_returns)
    pct = float(np.mean(random_sharpes_arr <= ml_sharpe) * 100) if len(random_sharpes_arr) > 0 else float("nan")
    return {
        "ml_sharpe_at_cost": ml_sharpe,
        "random_null_n_paths": n_paths,
        "random_null_mean_sharpe": float(np.mean(random_sharpes_arr)) if len(random_sharpes_arr) > 0 else float("nan"),
        "random_null_p95_sharpe": float(np.percentile(random_sharpes_arr, 95))
        if len(random_sharpes_arr) > 0
        else float("nan"),
        "ml_sharpe_percentile_in_random": pct,
    }


def _make_signal_from_predictions_from_weights(weights: pd.Series) -> pd.Series:
    return (weights > 0.01).astype(float)


def _bootstrap_sharpe_delta(
    net_returns_ml: pd.Series,
    net_returns_bh: pd.Series,
    block_length: int = 10,
    n_resamples: int = 10000,
    seed: int = 2026,
) -> dict:
    """Stationary block bootstrap CI for Sharpe delta."""
    try:
        point_diff, ci_lower, ci_upper, p_val = bootstrap_sharpe_difference_ci(
            strategy_returns=net_returns_ml,
            benchmark_returns=net_returns_bh,
            alpha=0.05,
            expected_block_length=block_length,
            n_resamples=n_resamples,
            seed=seed,
        )
        return {
            "sharpe_delta_observed": float(point_diff) if not np.isnan(point_diff) else None,
            "bootstrap_ci_lower_95": float(ci_lower),
            "bootstrap_ci_upper_95": float(ci_upper),
            "two_sided_p_value": float(p_val),
            "ci_lower_positive": ci_lower > 0,
        }
    except Exception as exc:
        logger.warning("Bootstrap failed: %s", exc)
        return {
            "sharpe_delta_observed": None,
            "bootstrap_ci_lower_95": None,
            "bootstrap_ci_upper_95": None,
            "ci_lower_positive": None,
        }


def main() -> None:
    import argparse  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="",
        help="Config subdirectory (e.g. 'v3'). Default: V2.",
    )
    args = parser.parse_args()

    is_v3 = args.config == "v3"

    if is_v3:
        cfg_dir = REPO_ROOT / "config" / "v3"
        phase_e_dir = REPO_ROOT / "data" / "results" / "v3" / "phase_e3"
    else:
        cfg_dir = REPO_ROOT / "config"
        phase_e_dir = REPO_ROOT / "data" / "results" / "phase_e"

    cfg = load_config(cfg_dir)
    strat_cfg = cfg.strategy
    cost_sweep = [float(b) for b in cfg.costs.roundtrip_bps_sweep]

    bs_cfg = yaml.safe_load((cfg_dir / "bootstrap.yaml").read_text(encoding="utf-8"))
    n_random_paths = int(bs_cfg["n_random_paths"])
    random_seed = int(bs_cfg["random_null_seed"])
    bs_seed = int(bs_cfg["bootstrap_seed"])
    bs_block = int(bs_cfg["block_length"])
    bs_n = int(bs_cfg["n_resamples"])

    bt_dir = phase_e_dir / "backtests"
    cmp_dir = phase_e_dir / "comparisons"
    bt_dir.mkdir(parents=True, exist_ok=True)
    cmp_dir.mkdir(parents=True, exist_ok=True)

    pred_files = sorted(phase_e_dir.glob("predictions_*.parquet"))
    if not pred_files:
        logger.error("No prediction files found in %s. Run predictions first.", phase_e_dir)
        sys.exit(1)

    panel = _load_price_panel_v3(REPO_ROOT) if is_v3 else _load_price_panel(REPO_ROOT)
    if panel is None:
        logger.error("Price panel not found.")
        sys.exit(1)

    for pred_path in pred_files:
        experiment_id = pred_path.stem.removeprefix("predictions_")
        logger.info("=== Experiment: %s ===", experiment_id)

        preds = pd.read_parquet(pred_path)
        preds["date"] = pd.to_datetime(preds["date"])

        # Align panel to prediction period
        pred_dates = preds["date"].sort_values().unique()
        panel_pred = panel.reindex(pred_dates)

        # ML backtests at each cost level
        ml_sharpes = _run_ml_backtests(preds, panel_pred, strat_cfg, cost_sweep, bt_dir, experiment_id)

        # Benchmark
        bh_sharpe = _run_bh_backtest(panel_pred, strat_cfg, cost_bps=0.0)

        # Persistence null at 10 bps
        pers_sharpe = _run_persistence_null(panel_pred, strat_cfg, cost_bps=10.0)

        # Bootstrap CI at headline cost (10 bps)
        signal = _make_signal_from_predictions(preds)
        weights = signal_to_weight(signal, panel_pred.reindex(signal.index), strat_cfg)
        bt_ml_10 = backtest_from_weights(
            weights,
            panel_pred.reindex(weights.index),
            BacktestConfig(roundtrip_bps=10.0),
            label="ml_10bps",
        )
        bt_bh = backtest_from_weights(
            signal_to_weight(pd.Series(1.0, index=panel_pred.index), panel_pred, strat_cfg),
            panel_pred,
            BacktestConfig(roundtrip_bps=0.0),
            label="bh",
        )

        try:
            bs_result = _bootstrap_sharpe_delta(
                bt_ml_10.net_returns,
                bt_bh.net_returns,
                block_length=bs_block,
                n_resamples=bs_n,
                seed=bs_seed,
            )
        except Exception as exc:
            logger.warning("Bootstrap skipped: %s", exc)
            bs_result = {"sharpe_delta_observed": ml_sharpes.get(10.0, None)}

        # Turnover-matched random null at 10 bps
        try:
            random_result = _run_random_null(
                weights_ml=weights,
                panel=panel_pred,
                strat_cfg=strat_cfg,
                cost_bps=10.0,
                n_paths=n_random_paths,
                seed=random_seed,
            )
        except Exception as exc:
            logger.warning("Random null skipped: %s", exc)
            random_result = {}

        comparison = {
            "experiment_id": experiment_id,
            "ml_sharpe_by_cost": {f"{int(bps)}bps": v for bps, v in ml_sharpes.items()},
            "bh_sharpe": bh_sharpe,
            "persistence_null_sharpe_10bps": pers_sharpe,
            "sharpe_delta_10bps_vs_vol_bh": (ml_sharpes.get(10.0, float("nan")) - bh_sharpe)
            if not np.isnan(bh_sharpe)
            else float("nan"),
            "bootstrap": bs_result,
            "random_null": random_result,
        }

        cmp_path = cmp_dir / f"{experiment_id}.json"
        cmp_path.write_text(json.dumps(comparison, indent=2, default=str), encoding="utf-8")
        logger.info("Wrote comparison → %s", cmp_path.name)

    version_tag = "V3" if is_v3 else "E6"
    logger.info("[%s] Backtests complete.", version_tag)


if __name__ == "__main__":
    main()
