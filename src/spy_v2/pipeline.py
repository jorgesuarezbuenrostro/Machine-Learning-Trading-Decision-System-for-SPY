"""C9: Feature panel build pipeline.

Single entry point for computing the full feature panel, running leakage
audits, and writing/loading results with sha256-verified sidecar metadata.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from spy_v2.config import Config
from spy_v2.features import interactions, macro, regimes, technical
from spy_v2.features.regimes import crisis_regime
from spy_v2.integrity import (
    LeakageError,
    audit_future_invariance,
    audit_negative_shifts,
    audit_target_correlation,
)
from spy_v2.targets import compute_target

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

_REQUIRED_COLUMNS = [
    "spy_open",
    "spy_close",
    "spy_volume",
    "vix_close",
    "uso_close",
    "move_close",
    "tlt_close",
]

# ---------------------------------------------------------------------------
# Dispatch tables: feature name → callable(panel) → Series
# ---------------------------------------------------------------------------

_TECHNICAL_FNS: dict[str, Any] = {
    "price_ema9": technical.price_ema9,
    "price_ma20": technical.price_ma20,
    "price_ma40": technical.price_ma40,
    "price_ma200": technical.price_ma200,
    "ema9_ma20_gap": technical.ema9_ma20_gap,
    "ma20_ma40_gap": technical.ma20_ma40_gap,
    "ma40_ma200_gap": technical.ma40_ma200_gap,
    "ema9_above_ma20": technical.ema9_above_ma20,
    "ma20_above_ma40": technical.ma20_above_ma40,
    "ma40_above_ma200": technical.ma40_above_ma200,
    "bullish_ma_stack": technical.bullish_ma_stack,
    "bearish_ma_stack": technical.bearish_ma_stack,
    "return_1d": technical.return_1d,
    "return_5d": technical.return_5d,
    "volume_ratio": technical.volume_ratio,
    "bollinger_width": technical.bollinger_width,
}

_MACRO_FNS: dict[str, Any] = {
    "vix_ret_1d": macro.vix_ret_1d,
    "vix_ret_5d": macro.vix_ret_5d,
    "vix_dist_ma10": macro.vix_dist_ma10,
    "vix_z20": macro.vix_z20,
    "vix_vol_10": macro.vix_vol_10,
    "uso_ret_1d": macro.uso_ret_1d,
    "uso_ret_5d": macro.uso_ret_5d,
    "uso_dist_ma10": macro.uso_dist_ma10,
    "uso_z20": macro.uso_z20,
    "uso_vol_10": macro.uso_vol_10,
    "move_ret_1d": macro.move_ret_1d,
    "move_ret_5d": macro.move_ret_5d,
    "move_dist_ma10": macro.move_dist_ma10,
    "move_z20": macro.move_z20,
    "move_vol_10": macro.move_vol_10,
    "tlt_ret_1d": macro.tlt_ret_1d,
    "tlt_ret_5d": macro.tlt_ret_5d,
    "tlt_dist_ma10": macro.tlt_dist_ma10,
    "tlt_z20": macro.tlt_z20,
    "tlt_vol_10": macro.tlt_vol_10,
}

_SIMPLE_REGIME_FNS: dict[str, Any] = {
    "vix_tercile": regimes.vix_tercile,
    "high_vix_flag": regimes.high_vix_flag,
    "oil_spike_flag": regimes.oil_spike_flag,
    "move_stress_flag": regimes.move_stress_flag,
    "risk_off_flag": regimes.risk_off_flag,
    "spy_trend": regimes.spy_trend,
}

_INTERACTION_FNS: dict[str, Any] = {
    "ema9_ma20_x_vix": interactions.ema9_ma20_x_vix,
    "ma20_ma40_x_move": interactions.ma20_ma40_x_move,
    "return5d_x_vix": interactions.return5d_x_vix,
    "bollinger_x_move": interactions.bollinger_x_move,
    "volume_x_oil": interactions.volume_x_oil,
}

_ALL_SIMPLE_FNS: dict[str, Any] = {
    **_TECHNICAL_FNS,
    **_MACRO_FNS,
    **_SIMPLE_REGIME_FNS,
    **_INTERACTION_FNS,
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _load_pre_window_peak(config_dir: Path) -> float | None:
    regimes_path = config_dir / "regimes.yaml"
    if not regimes_path.exists():
        return None
    data = yaml.safe_load(regimes_path.read_text(encoding="utf-8"))
    try:
        return float(data["crisis_regime"]["pre_window_peak_lookup"]["value"])
    except (KeyError, TypeError):
        return None


def _compute_features(panel: pd.DataFrame, pre_window_peak: float | None) -> pd.DataFrame:
    cols: dict[str, pd.Series] = {}
    for name, fn in _ALL_SIMPLE_FNS.items():
        cols[name] = fn(panel)
    cols["crisis_regime"] = crisis_regime(panel, pre_window_peak=pre_window_peak)
    return pd.DataFrame(cols, index=panel.index)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_feature_panel(
    panel: pd.DataFrame,
    cfg: Config,
    regime_spec: dict | None = None,
) -> pd.DataFrame:
    """Build the full feature panel from the clean panel.

    Parameters
    ----------
    panel:
        Clean panel from Phase A.
    cfg:
        Project Config (used for holdout_start).
    regime_spec:
        Optional override for regime parameters. If it contains any
        sentiment-type keys (starting with "sent_"), raises NotImplementedError
        since sentiment features are implemented in Phase D.

    Returns
    -------
    pd.DataFrame
        Feature DataFrame with one row per tradeable date (cold-start and
        NaN-target rows dropped). Columns: all non-sentiment features + "target".
    """
    # Sentinel: block sentiment features
    if regime_spec is not None:
        for key, spec in regime_spec.items():
            if key.startswith("sent_") or spec.get("type", "").startswith("sent_"):
                raise NotImplementedError(
                    f"Sentiment feature '{key}' is not implemented until Phase D. "
                    "Use build_feature_panel without sentiment regime_spec in Phase C."
                )

    # 1. Validate required columns
    missing = [c for c in _REQUIRED_COLUMNS if c not in panel.columns]
    if missing:
        raise ValueError(f"Panel missing required columns: {missing}")

    # 2. Exclude holdout rows
    holdout_start = pd.Timestamp(cfg.data.holdout_start)
    panel = panel[panel.index < holdout_start]

    # 3. Compute target
    target = compute_target(panel)

    # 4. Compute features (using pre_window_peak from config)
    config_dir = _REPO_ROOT / "config"
    pre_window_peak = _load_pre_window_peak(config_dir)
    feature_df = _compute_features(panel, pre_window_peak)

    # 5. Concat target
    feature_df["target"] = target

    # 6. Run leakage audits

    # 6a. Future-invariance audit (all feature columns, not target)
    feat_cols_only = feature_df.drop(columns=["target"])

    def _build_fn(p: pd.DataFrame) -> pd.DataFrame:
        return _compute_features(p, pre_window_peak)

    fi_violations = audit_future_invariance(feat_cols_only, panel, _build_fn, n_test_dates=5)
    if fi_violations:
        raise LeakageError(f"future_invariance violations: {fi_violations}")

    # 6b. Target-correlation audit (numeric columns only)
    numeric_feat_cols = feat_cols_only.select_dtypes(include=["number"])
    overrides_path = config_dir / "feature_overrides.yaml"
    audit_target_correlation(numeric_feat_cols, target, overrides_path)

    # 6c. Negative-shift audit
    features_dir = _REPO_ROOT / "src" / "spy_v2" / "features"
    neg_shifts = audit_negative_shifts(features_dir)
    if neg_shifts:
        raise LeakageError(f"negative_shift violations: {neg_shifts}")

    # 7. Drop rows where target is NaN
    feature_df = feature_df[feature_df["target"].notna()]

    # 8. Drop rows with NaN in numeric feature columns
    num_cols = feature_df.select_dtypes(include=["number"]).columns.tolist()
    feature_df = feature_df.dropna(subset=num_cols)

    return feature_df


def write_feature_panel(
    feature_panel: pd.DataFrame,
    audit_report: dict,
    output_dir: Path,
    config_hash: str,
) -> Path:
    """Write feature panel and sidecar metadata to output_dir.

    Returns path to the parquet file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = output_dir / f"features_{config_hash}.parquet"
    feature_panel.to_parquet(parquet_path, index=True)

    sha = _sha256_file(parquet_path)
    meta = {
        "row_count": len(feature_panel),
        "feature_count": len(feature_panel.columns) - 1,  # exclude target
        "date_start": str(feature_panel.index[0].date()),
        "date_end": str(feature_panel.index[-1].date()),
        "sha256": sha,
        "run_hash": hashlib.sha256(str(uuid.uuid4()).encode()).hexdigest()[:12],
        "audit_report": audit_report,
    }
    meta_path = output_dir / f"features_{config_hash}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return parquet_path


def load_feature_panel(
    output_dir: Path,
    config_hash: str,
) -> tuple[pd.DataFrame, dict]:
    """Load feature panel and metadata, verifying sha256 integrity.

    Raises ValueError if sha256 does not match metadata.
    """
    output_dir = Path(output_dir)
    parquet_path = output_dir / f"features_{config_hash}.parquet"
    meta_path = output_dir / f"features_{config_hash}.meta.json"

    if not parquet_path.exists():
        raise FileNotFoundError(f"Feature panel not found: {parquet_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Feature panel metadata not found: {meta_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    actual_sha = _sha256_file(parquet_path)

    if actual_sha != meta["sha256"]:
        raise ValueError(
            f"sha256 mismatch for {parquet_path.name}: "
            f"expected={meta['sha256']}, actual={actual_sha}"
        )

    feature_panel = pd.read_parquet(parquet_path)
    return feature_panel, meta
