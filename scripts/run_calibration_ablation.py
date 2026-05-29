#!/usr/bin/env python
"""E8: Cross-fitted isotonic recalibration ablation.

Cross-fitted calibration procedure (no calibrator sees outer-test labels):
  For each outer fold:
    1. Split outer_train into K=5 inner folds.
    2. Train model on inner_train_k.
    3. Predict inner_validation_k.
    4. Concatenate OOF predictions → OOF array.
    5. Fit isotonic calibrator on OOF (y_true, p_uncal).
    6. Train final model on full outer_train.
    7. Predict outer_test (uncalibrated probabilities).
    8. Apply calibrator to outer_test probabilities.

Writes:
    reports/phase_e_calibration.md
    data/results/phase_e/calibration/raw_vs_calibrated.parquet
    data/results/phase_e/calibration/brier_scores.json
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

from spy_v2.config import (  # noqa: E402
    load_config,  # noqa: E402
)
from spy_v2.cv import get_fold_data, load_walk_forward_folds, make_inner_folds  # noqa: E402
from spy_v2.experiments import tune_model_on_outer_fold  # noqa: E402
from spy_v2.models import build_model  # noqa: E402
from spy_v2.preprocessing import FoldPreprocessor  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def brier_score(y_true: np.ndarray, p_pred: np.ndarray) -> float:
    """Mean squared error between true labels and predicted probabilities."""
    return float(np.mean((y_true - p_pred) ** 2))


def expected_calibration_error(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error (ECE): weighted mean abs(fraction_positive - mean_pred)."""
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (p_pred >= bins[i]) & (p_pred < bins[i + 1])
        if mask.sum() == 0:
            continue
        frac_pos = float(y_true[mask].mean())
        mean_pred = float(p_pred[mask].mean())
        ece += mask.sum() / n * abs(frac_pos - mean_pred)
    return float(ece)


def cross_fit_isotonic_calibrator(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_type: str,
    best_params: dict,
    n_inner_folds: int = 5,
):
    """Fit an isotonic calibrator using cross-fitted OOF predictions.

    Returns the fitted IsotonicRegression calibrator.
    """
    from sklearn.isotonic import IsotonicRegression  # noqa: PLC0415

    try:
        inner_folds = make_inner_folds(X_train, y_train, n_folds=n_inner_folds)
    except ValueError:
        return None
    usable = [f for f in inner_folds if len(f.X_train) >= 20 and len(f.X_val) >= 5]

    if not usable:
        return None

    oof_y: list[float] = []
    oof_p: list[float] = []

    for fold in usable:
        pp = FoldPreprocessor()
        X_tr = pp.fit_transform(fold.X_train)
        X_val = pp.transform(fold.X_val)

        model = build_model(model_type, best_params)
        model.fit(X_tr, fold.y_train)
        proba = model.predict_proba(X_val)[:, 1]

        oof_y.extend(fold.y_val.tolist())
        oof_p.extend(proba.tolist())

    if not oof_y:
        return None

    cal = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    cal.fit(np.array(oof_p), np.array(oof_y))
    return cal


def _load_price_panel(repo_root: Path) -> pd.DataFrame | None:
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
    cfg = load_config(REPO_ROOT / "config")
    holdout_start = cfg.data.holdout_start
    thr_cfg = yaml.safe_load((REPO_ROOT / "config" / "thresholds.yaml").read_text(encoding="utf-8"))
    val_cfg = yaml.safe_load((REPO_ROOT / "config" / "validation.yaml").read_text(encoding="utf-8"))
    inner_cv_folds = val_cfg["inner_cv_folds"]
    threshold_grid = thr_cfg["threshold_grid"]
    epsilon = thr_cfg["epsilon_sharpe_tie"]
    cost_bps = float(thr_cfg["threshold_tuning_cost_bps"])

    # Load feature panel
    panel = _load_price_panel(REPO_ROOT)
    if panel is None:
        logger.error("Feature panel not found — run build_features.py first")
        sys.exit(1)

    # Load folds
    splits_dir = REPO_ROOT / "data" / "splits"
    folds = load_walk_forward_folds(splits_dir)
    logger.info("Loaded %d folds", len(folds))

    # Use the best non-sentiment headline cell (Technical+Macro+Regime × best model)
    # For calibration ablation, use Technical × LR as representative
    feature_set = "technical"
    model_type = "logistic_regression"
    feature_cols_set = {
        "price_ema9",
        "price_ma20",
        "return_1d",
        "return_5d",
        "volume_ratio",
        "bollinger_width",
        "ma20_ma40_gap",
        "ema9_above_ma20",
    }

    output_dir = REPO_ROOT / "data" / "results" / "phase_e" / "calibration"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows_raw: list[dict] = []
    rows_cal: list[dict] = []

    for fold in folds:
        feature_cols = [
            c for c in panel.columns if c in feature_cols_set or c.startswith("price_") or c.startswith("return_")
        ]
        feature_cols = [c for c in feature_cols if c not in ("target", "spy_open", "spy_close")]
        if not feature_cols:
            continue

        fold_panel = panel[feature_cols + ["target"]].copy()
        fold_data = get_fold_data(fold, fold_panel, target_col="target", holdout_start=holdout_start)
        if len(fold_data.X_train) < 50 or len(fold_data.X_test) == 0:
            continue

        spy_prices_train = panel["spy_open"].reindex(fold_data.X_train.index)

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

        pp = FoldPreprocessor()
        X_train_pp = pp.fit_transform(fold_data.X_train)
        X_test_pp = pp.transform(fold_data.X_test)

        # Fit calibrator (cross-fitted on outer train)
        calibrator = cross_fit_isotonic_calibrator(
            X_train_pp,
            fold_data.y_train,
            model_type,
            tune_result.best_params,
            n_inner_folds=inner_cv_folds,
        )

        # Fit final model on full outer train
        model = build_model(model_type, tune_result.best_params)
        model.fit(X_train_pp, fold_data.y_train)
        proba_raw = model.predict_proba(X_test_pp)[:, 1]

        # Apply calibrator to test probabilities
        proba_cal = np.clip(calibrator.predict(proba_raw), 0.0, 1.0) if calibrator is not None else proba_raw

        for i, idx in enumerate(fold_data.X_test.index):
            rows_raw.append(
                {
                    "date": idx,
                    "y_true": int(fold_data.y_test.iloc[i]),
                    "p_up": float(proba_raw[i]),
                    "fold_id": fold.fold_id,
                    "calibration": "raw",
                }
            )
            rows_cal.append(
                {
                    "date": idx,
                    "y_true": int(fold_data.y_test.iloc[i]),
                    "p_up": float(proba_cal[i]),
                    "fold_id": fold.fold_id,
                    "calibration": "isotonic",
                }
            )

        logger.info("Fold %d: n_test=%d", fold.fold_id, len(fold_data.X_test))

    if not rows_raw:
        logger.error("No calibration rows produced — check feature panel")
        sys.exit(1)

    df_raw = pd.DataFrame(rows_raw)
    df_cal = pd.DataFrame(rows_cal)
    df_all = pd.concat([df_raw, df_cal], ignore_index=True)
    df_all.to_parquet(output_dir / "raw_vs_calibrated.parquet", index=False)

    # Brier scores and ECE
    y_raw = df_raw["y_true"].values
    p_raw = df_raw["p_up"].values
    p_cal = df_cal["p_up"].values

    brier_raw = brier_score(y_raw, p_raw)
    brier_cal = brier_score(y_raw, p_cal)
    ece_raw = expected_calibration_error(y_raw, p_raw)
    ece_cal = expected_calibration_error(y_raw, p_cal)

    brier_dict = {
        "model": model_type,
        "feature_set": feature_set,
        "brier_score_raw": brier_raw,
        "brier_score_calibrated": brier_cal,
        "ece_raw": ece_raw,
        "ece_calibrated": ece_cal,
        "n_predictions": len(df_raw),
    }
    (output_dir / "brier_scores.json").write_text(json.dumps(brier_dict, indent=2), encoding="utf-8")
    logger.info(
        "Brier (raw=%.4f, cal=%.4f), ECE (raw=%.4f, cal=%.4f)",
        brier_raw,
        brier_cal,
        ece_raw,
        ece_cal,
    )

    # Write calibration report
    report = f"""# Phase E Calibration Ablation Report

## Method

Cross-fitted isotonic recalibration (K={inner_cv_folds} inner folds).
No calibrator sees outer-test labels.

## Results

| Metric | Raw | Calibrated |
|--------|-----|-----------|
| Brier Score | {brier_raw:.4f} | {brier_cal:.4f} |
| ECE | {ece_raw:.4f} | {ece_cal:.4f} |

N predictions: {len(df_raw)}

## Interpretation

Brier score: lower is better (0 = perfect, 0.25 = random).
ECE: lower is better (0 = perfectly calibrated).
"""
    (REPO_ROOT / "reports" / "phase_e_calibration.md").write_text(report, encoding="utf-8")
    logger.info("Wrote calibration report")


if __name__ == "__main__":
    main()
