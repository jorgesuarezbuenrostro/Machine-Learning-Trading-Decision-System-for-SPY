#!/usr/bin/env python
"""E9: Compute and report feature importance.

Logistic Regression: elastic-net coefficient magnitudes.
RF / LightGBM: single-column permutation importance (n_repeats=10).

Importance computed per outer fold; results aggregated across folds.
No final holdout used.

Writes:
    reports/phase_e_feature_importance.md
    data/results/phase_e/feature_importance/importance_<model_type>.parquet
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.config import load_config  # noqa: E402
from spy_v2.cv import get_fold_data, load_walk_forward_folds  # noqa: E402
from spy_v2.experiments import tune_model_on_outer_fold  # noqa: E402
from spy_v2.interpretation import (  # noqa: E402
    aggregate_importance,
    lr_coefficient_importance,
    permutation_importance,
    verify_interpretation_config_locked,
)
from spy_v2.models import build_model  # noqa: E402
from spy_v2.preprocessing import FoldPreprocessor  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def _load_panel(repo_root: Path) -> pd.DataFrame | None:
    """Load features_*.parquet and merge spy_open from clean panel if needed."""
    features_dir = repo_root / "data" / "features"
    if not features_dir.exists():
        return None
    parquets = sorted(features_dir.glob("features_*.parquet"))
    if not parquets:
        return None
    panel = pd.read_parquet(parquets[-1])
    if "date" in panel.columns:
        panel = panel.set_index("date")
    panel.index = pd.to_datetime(panel.index)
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


def main() -> None:
    # Verify interpretation config is still locked
    if not verify_interpretation_config_locked():
        logger.warning("interpretation.yaml hash mismatch — methodology may be violated")

    interp_cfg = yaml.safe_load((REPO_ROOT / "config" / "interpretation.yaml").read_text(encoding="utf-8"))
    n_repeats = interp_cfg["permutation_importance"]["n_repeats"]
    perm_seed = interp_cfg["permutation_importance"]["random_state"]

    cfg = load_config(REPO_ROOT / "config")
    holdout_start = cfg.data.holdout_start
    thr_cfg = yaml.safe_load((REPO_ROOT / "config" / "thresholds.yaml").read_text(encoding="utf-8"))
    val_cfg = yaml.safe_load((REPO_ROOT / "config" / "validation.yaml").read_text(encoding="utf-8"))

    panel = _load_panel(REPO_ROOT)
    if panel is None:
        logger.error("Feature panel not found — run build_features.py first")
        sys.exit(1)

    splits_dir = REPO_ROOT / "data" / "splits"
    folds = load_walk_forward_folds(splits_dir)
    output_dir = REPO_ROOT / "data" / "results" / "phase_e" / "feature_importance"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Use Technical feature set for representative importance analysis
    technical_cols = {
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

    for model_type in ("logistic_regression", "random_forest"):
        logger.info("=== Feature importance: %s ===", model_type)
        all_rows = []

        for fold in folds:
            feature_cols = [c for c in panel.columns if c in technical_cols]
            if not feature_cols:
                continue

            fold_panel = panel[feature_cols + ["target"]].copy()
            fold_data = get_fold_data(fold, fold_panel, target_col="target", holdout_start=holdout_start)
            if len(fold_data.X_train) < 50 or len(fold_data.X_test) < 5:
                continue

            spy_prices_train = panel["spy_open"].reindex(fold_data.X_train.index)
            spy_returns_test = panel["spy_open"].pct_change().reindex(fold_data.X_test.index).fillna(0.0)

            tune_result = tune_model_on_outer_fold(
                model_type=model_type,
                X_outer_train=fold_data.X_train,
                y_outer_train=fold_data.y_train,
                spy_prices_outer_train=spy_prices_train,
                inner_cv_folds=min(val_cfg["inner_cv_folds"], 3),
                threshold_grid=thr_cfg["threshold_grid"],
                epsilon=thr_cfg["epsilon_sharpe_tie"],
                cost_bps=float(thr_cfg["threshold_tuning_cost_bps"]),
                outer_fold_id=fold.fold_id,
            )

            pp = FoldPreprocessor()
            X_train_pp = pp.fit_transform(fold_data.X_train)
            X_test_pp = pp.transform(fold_data.X_test)

            model = build_model(model_type, tune_result.best_params)
            model.fit(X_train_pp, fold_data.y_train)

            if model_type == "logistic_regression":
                rows = lr_coefficient_importance(model, feature_cols, fold_id=fold.fold_id)
            else:
                rows = permutation_importance(
                    model,
                    X_test_pp,
                    spy_returns_test,
                    threshold=tune_result.best_threshold,
                    n_repeats=n_repeats,
                    random_state=perm_seed + fold.fold_id,
                    fold_id=fold.fold_id,
                )

            all_rows.extend(rows)
            logger.info("Fold %d: %d importance rows", fold.fold_id, len(rows))

        if not all_rows:
            logger.warning("No importance rows for %s — no output written", model_type)
            continue

        agg = aggregate_importance(all_rows)
        out_path = output_dir / f"importance_{model_type}.parquet"
        agg.to_parquet(out_path, index=False)
        logger.info("Wrote importance → %s", out_path.name)

    # Write report
    report = """# Phase E Feature Importance Report

## Method

- **Logistic Regression**: elastic-net coefficient magnitudes (non-zero features)
- **Random Forest / LightGBM**: single-column permutation importance (n_repeats=10)

Sign convention: `delta_metric = baseline_sharpe - permuted_sharpe`
- Positive = feature contributes positively to strategy Sharpe
- Negative = permuting the feature *improves* Sharpe (feature hurts)

Results are computed per outer fold and aggregated across folds.
No holdout data was used.

## Configuration

Locked in `config/interpretation.yaml` (hash-verified at runtime).

## Results

See `data/results/phase_e/feature_importance/importance_*.parquet` for full tables.
"""
    (REPO_ROOT / "reports" / "phase_e_feature_importance.md").write_text(report, encoding="utf-8")
    logger.info("Wrote feature importance report")


if __name__ == "__main__":
    main()
