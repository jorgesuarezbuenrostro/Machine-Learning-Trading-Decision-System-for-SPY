#!/usr/bin/env python
"""E5: Generate out-of-sample predictions for all active experiment cells.

Usage:
    python scripts/run_walk_forward_predictions.py [--feature-set FEATURE_SET] [--model MODEL_TYPE]

Reads:
    data/features/<hash>.parquet   (feature panel with target + spy_open)
    data/splits/walk_forward_*.json
    config/experiment_matrix.yaml
    config/models.yaml, config/thresholds.yaml, config/validation.yaml

Writes:
    data/results/phase_e/predictions_<experiment_id>.parquet
    data/results/phase_e/fold_metadata_<experiment_id>.json

Every prediction row comes from a model not trained on that row.
Holdout rows (>= holdout_start) are excluded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.config import load_config  # noqa: E402
from spy_v2.cv import get_fold_data, load_walk_forward_folds  # noqa: E402
from spy_v2.experiments import tune_model_on_outer_fold  # noqa: E402
from spy_v2.models import build_model  # noqa: E402
from spy_v2.preprocessing import FoldPreprocessor  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

_FEATURE_SETS = {
    "technical": lambda cols: [c for c in cols if c in _TECHNICAL_COLS],
    "technical_macro_regime": lambda cols: [c for c in cols if c in _TECHNICAL_COLS | _MACRO_COLS | _REGIME_COLS],
    "technical_macro_regime_sentiment": lambda cols: cols,
}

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
    "bullish_ma_stack",
    "bearish_ma_stack",
    "return_1d",
    "return_5d",
    "volume_ratio",
    "bollinger_width",
}
# Only macro columns that are actually built by build_features.py (no FRED/correlation cols)
_MACRO_COLS = {
    "vix_ret_1d",
    "vix_ret_5d",
    "vix_dist_ma10",
    "vix_z20",
    "vix_vol_10",
    "uso_ret_1d",
    "uso_ret_5d",
    "uso_dist_ma10",
    "uso_z20",
    "uso_vol_10",
    "move_ret_1d",
    "move_ret_5d",
    "move_dist_ma10",
    "move_z20",
    "move_vol_10",
    "tlt_ret_1d",
    "tlt_ret_5d",
    "tlt_dist_ma10",
    "tlt_z20",
    "tlt_vol_10",
}
# Regime flags, trend, and interaction columns as built by Phase C
_REGIME_COLS = {
    "vix_tercile",
    "high_vix_flag",
    "oil_spike_flag",
    "move_stress_flag",
    "risk_off_flag",
    "spy_trend",
    "crisis_regime",
    "ema9_ma20_x_vix",
    "ma20_ma40_x_move",
    "return5d_x_vix",
    "bollinger_x_move",
    "volume_x_oil",
}

# ---------------------------------------------------------------------------
# V3 feature-set column maps
# ---------------------------------------------------------------------------

_TECHNICAL_COLS_V3: set[str] = {
    "bb_position",
    "bearish_ma_stack",
    "bearish_ma_stack_v3",
    "bollinger_width",
    "bullish_ma_stack",
    "bullish_ma_stack_v3",
    "ema9_above_ma20",
    "ema9_cross_down_sma20",
    "ema9_cross_up_sma20",
    "ema9_ma20_gap",
    "ma100_above_ma200",
    "ma100_ma200_gap",
    "ma20_above_ma40",
    "ma20_ma40_gap",
    "ma40_above_ma100",
    "ma40_above_ma200",
    "ma40_ma100_gap",
    "ma40_ma200_gap",
    "price_ema9",
    "price_ma100",
    "price_ma20",
    "price_ma200",
    "price_ma40",
    "return_10d",
    "return_1d",
    "return_5d",
    "volume_ratio",
}


def _load_feature_panel(repo_root: Path) -> pd.DataFrame | None:
    """Load the most-recent features_*.parquet and merge in spy_open from clean panel."""
    features_dir = repo_root / "data" / "features"
    if not features_dir.exists():
        return None
    parquets = sorted(features_dir.glob("features_*.parquet"))
    if not parquets:
        return None
    panel = pd.read_parquet(parquets[-1])

    # Ensure DatetimeIndex named 'date'
    if not isinstance(panel.index, pd.DatetimeIndex):
        if "date" in panel.columns:
            panel = panel.set_index("date")
    panel.index = pd.to_datetime(panel.index)

    # Merge spy_open from clean panel if not already present
    if "spy_open" not in panel.columns:
        clean_dir = repo_root / "data" / "clean"
        clean_files = sorted(clean_dir.glob("panel_*.parquet")) if clean_dir.exists() else []
        if clean_files:
            clean = pd.read_parquet(clean_files[-1])
            if "date" in clean.columns:
                clean = clean.set_index("date")
            clean.index = pd.to_datetime(clean.index)
            panel = panel.join(clean[["spy_open"]], how="left")

    return panel


def _params_hash(params: dict) -> str:
    s = json.dumps(params, sort_keys=True)
    return hashlib.sha256(s.encode()).hexdigest()[:12]


def _experiment_id(feature_set: str, model_type: str) -> str:
    return f"{feature_set}__{model_type}"


def run_experiment(
    feature_set: str,
    model_type: str,
    panel: pd.DataFrame,
    folds,
    threshold_grid: list[float],
    inner_cv_folds: int,
    epsilon: float,
    cost_bps: float,
    holdout_start: date,
    output_dir: Path,
    seed: int = 2026,
) -> None:
    """Run one experiment cell (feature_set × model_type) over all folds."""
    np.random.seed(seed)

    # Identify feature columns for this feature set
    all_feature_cols = [c for c in panel.columns if c not in ("target", "spy_open", "spy_close", "spy_volume")]
    if feature_set == "technical":
        feature_cols = [c for c in all_feature_cols if c in _TECHNICAL_COLS]
    elif feature_set == "technical_macro_regime":
        feature_cols = [c for c in all_feature_cols if c in _TECHNICAL_COLS | _MACRO_COLS | _REGIME_COLS]
    elif feature_set == "technical_v3":
        feature_cols = [c for c in all_feature_cols if c in _TECHNICAL_COLS_V3]
    elif feature_set == "technical_macro_regime_v3":
        feature_cols = all_feature_cols  # V3 panel has no uso_ cols; all non-reserved cols are valid
    else:
        feature_cols = all_feature_cols

    if not feature_cols:
        logger.warning("No feature columns found for feature_set=%s — skipping", feature_set)
        return

    experiment_id = _experiment_id(feature_set, model_type)
    logger.info("Starting experiment: %s", experiment_id)

    all_rows: list[dict] = []
    fold_metadata: list[dict] = []

    for fold in folds:
        # Build panel with features + target + prices
        fold_panel = panel[feature_cols + ["target"]].copy()
        fold_data = get_fold_data(fold, fold_panel, target_col="target", holdout_start=holdout_start)

        if len(fold_data.X_train) < 50:
            logger.warning(
                "Fold %d: too few training rows (%d) — skipping",
                fold.fold_id,
                len(fold_data.X_train),
            )
            continue
        if len(fold_data.X_test) == 0:
            logger.warning("Fold %d: empty test set — skipping", fold.fold_id)
            continue

        # Get SPY prices for vol targeting
        spy_prices_train = panel["spy_open"].reindex(fold_data.X_train.index)

        # Inner CV tuning
        tune_result = tune_model_on_outer_fold(
            model_type=model_type,
            X_outer_train=fold_data.X_train,
            y_outer_train=fold_data.y_train,
            spy_prices_outer_train=spy_prices_train,
            inner_cv_folds=inner_cv_folds,
            threshold_grid=threshold_grid,
            epsilon=epsilon,
            cost_bps=cost_bps,
            outer_fold_id=fold.fold_id,
        )

        # Preprocess: fit on outer train, apply to test
        pp = FoldPreprocessor()
        X_train_pp = pp.fit_transform(fold_data.X_train)
        X_test_pp = pp.transform(fold_data.X_test)

        # Fit final model on full outer train
        model = build_model(model_type, tune_result.best_params)
        model.fit(X_train_pp, fold_data.y_train)

        # Predict on outer test
        proba = model.predict_proba(X_test_pp)[:, 1]

        hp_hash = _params_hash(tune_result.best_params)

        for i, (idx, p_up) in enumerate(zip(fold_data.X_test.index, proba)):
            all_rows.append(
                {
                    "date": idx,
                    "y_true": int(fold_data.y_test.iloc[i]),
                    "p_up": float(p_up),
                    "model": model_type,
                    "feature_set": feature_set,
                    "fold_id": fold.fold_id,
                    "threshold": tune_result.best_threshold,
                    "hyperparameter_hash": hp_hash,
                }
            )

        fold_metadata.append(
            {
                "fold_id": fold.fold_id,
                "train_start": fold.train_start.isoformat(),
                "train_end": fold.train_end.isoformat(),
                "test_start": fold.test_start.isoformat(),
                "test_end": fold.test_end.isoformat(),
                "n_train": len(fold_data.X_train),
                "n_test": len(fold_data.X_test),
                "best_params": tune_result.best_params,
                "best_threshold": tune_result.best_threshold,
                "best_mean_sharpe_delta": tune_result.best_mean_sharpe_delta,
                "n_inner_folds": tune_result.n_inner_folds,
            }
        )

        logger.info(
            "Fold %d: train=%d test=%d thr=%.3f model=%s",
            fold.fold_id,
            len(fold_data.X_train),
            len(fold_data.X_test),
            tune_result.best_threshold,
            model.model_id,
        )

    if not all_rows:
        logger.warning("No predictions produced for %s — no output written", experiment_id)
        return

    df = pd.DataFrame(all_rows)

    # Verify no duplicate dates
    if df["date"].duplicated().any():
        dupes = df[df["date"].duplicated(keep=False)]["date"].unique()
        logger.error("Duplicate dates in predictions for %s: %s", experiment_id, dupes[:5])

    # Verify holdout excluded
    df["date_only"] = pd.to_datetime(df["date"]).dt.date
    if any(d >= holdout_start for d in df["date_only"]):
        logger.error("Holdout dates found in predictions — this should never happen!")
    df = df.drop(columns=["date_only"])

    # Save Parquet
    pred_path = output_dir / f"predictions_{experiment_id}.parquet"
    df.to_parquet(pred_path, index=False)
    logger.info("Wrote %d predictions → %s", len(df), pred_path.name)

    # Save fold metadata
    meta_path = output_dir / f"fold_metadata_{experiment_id}.json"
    meta_path.write_text(
        json.dumps(
            {
                "experiment_id": experiment_id,
                "feature_set": feature_set,
                "model": model_type,
                "n_folds": len(fold_metadata),
                "n_predictions": len(df),
                "seed": seed,
                "n_jobs": 1,
                "folds": fold_metadata,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    logger.info("Wrote fold metadata → %s", meta_path.name)


def _load_feature_panel_v3(repo_root: Path) -> pd.DataFrame | None:
    """Load V3 feature panel from data/features/v3/ and merge spy_open from clean/v3/."""
    features_dir = repo_root / "data" / "features" / "v3"
    if not features_dir.exists():
        return None
    parquets = sorted(features_dir.glob("features_v3_*.parquet"))
    if not parquets:
        return None
    panel = pd.read_parquet(parquets[-1])
    if not isinstance(panel.index, pd.DatetimeIndex):
        if "date" in panel.columns:
            panel = panel.set_index("date")
    panel.index = pd.to_datetime(panel.index)

    if "spy_open" not in panel.columns:
        clean_dir = repo_root / "data" / "clean" / "v3"
        if clean_dir.exists():
            clean_files = sorted(clean_dir.glob("panel_*.parquet"))
            if clean_files:
                clean = pd.read_parquet(clean_files[-1])
                if "date" in clean.columns:
                    clean = clean.set_index("date")
                clean.index = pd.to_datetime(clean.index)
                if "spy_open" in clean.columns:
                    panel = panel.join(clean[["spy_open"]], how="left")
    return panel


def _main_v3(args) -> None:
    """V3 walk-forward predictions pipeline."""
    cfg_dir = REPO_ROOT / "config" / "v3"
    cfg = load_config(cfg_dir)
    holdout_start = cfg.data.holdout_start

    threshold_grid_raw = yaml.safe_load((cfg_dir / "thresholds.yaml").read_text(encoding="utf-8"))
    threshold_grid = threshold_grid_raw["threshold_grid"]
    cost_bps = threshold_grid_raw["threshold_tuning_cost_bps"]
    epsilon = threshold_grid_raw["epsilon_sharpe_tie"]
    val_cfg = yaml.safe_load((cfg_dir / "validation.yaml").read_text(encoding="utf-8"))
    inner_cv_folds = val_cfg["inner_cv_folds"]

    em = yaml.safe_load((cfg_dir / "experiment_matrix_v3.yaml").read_text(encoding="utf-8"))
    active_cells = [
        c
        for c in em["cells"]
        if c["status"] == "active" and c["model"] not in ("persistence_null", "turnover_matched_random_null")
    ]
    if args.feature_set:
        active_cells = [c for c in active_cells if c["feature_set"] == args.feature_set]
    if args.model:
        active_cells = [c for c in active_cells if c["model"] == args.model]

    if args.dry_run:
        print(f"[V3] Would run {len(active_cells)} cells:")
        for c in active_cells:
            print(f"  {c['cell_id']}: {c['feature_set']} × {c['model']}")
        return

    panel = _load_feature_panel_v3(REPO_ROOT)
    if panel is None:
        logger.error("V3 feature panel not found. Run: python scripts/build_features.py --config v3")
        sys.exit(1)

    splits_dir = REPO_ROOT / "data" / "splits" / "v3"
    folds = load_walk_forward_folds(splits_dir)
    logger.info("[V3] Loaded %d folds from %s", len(folds), splits_dir)

    output_dir = REPO_ROOT / "data" / "results" / "v3" / "phase_e3"
    output_dir.mkdir(parents=True, exist_ok=True)

    for cell in active_cells:
        feature_set = cell["feature_set"]
        model_type = cell["model"]
        logger.info("[V3] === Cell %s: %s × %s ===", cell["cell_id"], feature_set, model_type)
        run_experiment(
            feature_set=feature_set,
            model_type=model_type,
            panel=panel,
            folds=folds,
            threshold_grid=threshold_grid,
            inner_cv_folds=inner_cv_folds,
            epsilon=epsilon,
            cost_bps=cost_bps,
            holdout_start=holdout_start,
            output_dir=output_dir,
        )

    logger.info("[V3] Done. Predictions in %s", output_dir)

    v3_log = REPO_ROOT / "data" / "results" / "holdout_access_v3.log"
    if v3_log.exists():
        lines = [line for line in v3_log.read_text().splitlines() if line.strip()]
        if lines:
            logger.error("INTEGRITY VIOLATION: holdout_access_v3.log has %d entries after V3 predictions!", len(lines))
            sys.exit(1)
    logger.info("[V3] Holdout integrity check passed — holdout_access_v3.log empty.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-set", default=None, help="Filter to one feature set")
    parser.add_argument("--model", default=None, help="Filter to one model type")
    parser.add_argument("--dry-run", action="store_true", help="Print cells to run without running")
    parser.add_argument(
        "--config",
        default="",
        help="Config subdirectory (e.g. 'v3'). Default: V2.",
    )
    args = parser.parse_args()

    if args.config == "v3":
        _main_v3(args)
        return

    # ---- V2 path (unchanged) ----

    # Load config
    cfg = load_config(REPO_ROOT / "config")
    holdout_start = cfg.data.holdout_start
    threshold_grid_raw = yaml.safe_load((REPO_ROOT / "config" / "thresholds.yaml").read_text(encoding="utf-8"))
    threshold_grid = threshold_grid_raw["threshold_grid"]
    cost_bps = threshold_grid_raw["threshold_tuning_cost_bps"]
    epsilon = threshold_grid_raw["epsilon_sharpe_tie"]
    val_cfg = yaml.safe_load((REPO_ROOT / "config" / "validation.yaml").read_text(encoding="utf-8"))
    inner_cv_folds = val_cfg["inner_cv_folds"]

    # Load experiment matrix
    em = yaml.safe_load((REPO_ROOT / "config" / "experiment_matrix.yaml").read_text(encoding="utf-8"))
    active_cells = [
        c
        for c in em["cells"]
        if c["status"] == "active" and c["model"] not in ("persistence_null", "turnover_matched_random_null")
    ]

    if args.feature_set:
        active_cells = [c for c in active_cells if c["feature_set"] == args.feature_set]
    if args.model:
        active_cells = [c for c in active_cells if c["model"] == args.model]

    if args.dry_run:
        print(f"Would run {len(active_cells)} cells:")
        for c in active_cells:
            print(f"  {c['cell_id']}: {c['feature_set']} × {c['model']}")
        return

    # Load feature panel
    panel = _load_feature_panel(REPO_ROOT)
    if panel is None:
        logger.error("Feature panel not found. Run: python scripts/build_features.py")
        sys.exit(1)

    # Load walk-forward folds
    splits_dir = REPO_ROOT / "data" / "splits"
    folds = load_walk_forward_folds(splits_dir)
    logger.info("Loaded %d folds from %s", len(folds), splits_dir)

    # Output directory
    output_dir = REPO_ROOT / "data" / "results" / "phase_e"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Run each cell
    for cell in active_cells:
        feature_set = cell["feature_set"]
        model_type = cell["model"]
        logger.info("=== Cell %s: %s × %s ===", cell["cell_id"], feature_set, model_type)
        run_experiment(
            feature_set=feature_set,
            model_type=model_type,
            panel=panel,
            folds=folds,
            threshold_grid=threshold_grid,
            inner_cv_folds=inner_cv_folds,
            epsilon=epsilon,
            cost_bps=cost_bps,
            holdout_start=holdout_start,
            output_dir=output_dir,
        )

    logger.info("Done. Predictions in %s", output_dir)


if __name__ == "__main__":
    main()
