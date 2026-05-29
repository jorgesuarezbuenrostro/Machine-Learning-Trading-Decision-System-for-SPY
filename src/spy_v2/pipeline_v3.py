"""V3 feature panel build pipeline.

Mirrors pipeline.py but uses V3 dispatch tables:
- Required columns: spy_open/close/volume, vix_close, qqq_close, oil_close, move_close, tlt_close
- No uso_close; QQQ and oil replace USO
- Includes V3 composites: bullish/bearish_ma_stack_v3, oil_spike_flag_v3, risk_off_flag_v3, cross-asset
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
from spy_v2.features import cross_asset_v3, interactions, macro, regimes, technical
from spy_v2.features.regimes import crisis_regime
from spy_v2.integrity import (
    LeakageError,
    audit_future_invariance,
    audit_negative_shifts,
    audit_target_correlation,
)
from spy_v2.targets import compute_target

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

_REQUIRED_COLUMNS_V3 = [
    "spy_open",
    "spy_close",
    "spy_volume",
    "vix_close",
    "qqq_close",
    "oil_close",
    "move_close",
    "tlt_close",
]

# ---------------------------------------------------------------------------
# V3 Dispatch tables
# ---------------------------------------------------------------------------

_TECHNICAL_FNS_V3: dict[str, Any] = {
    # V2 baseline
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
    # V3 additions
    "price_ma100": technical.price_ma100,
    "ma40_ma100_gap": technical.ma40_ma100_gap,
    "ma100_ma200_gap": technical.ma100_ma200_gap,
    "ma40_above_ma100": technical.ma40_above_ma100,
    "ma100_above_ma200": technical.ma100_above_ma200,
    "bullish_ma_stack_v3": technical.bullish_ma_stack_v3,
    "bearish_ma_stack_v3": technical.bearish_ma_stack_v3,
    "return_10d": technical.return_10d,
    "bb_position": technical.bb_position,
    "ema9_cross_up_sma20": technical.ema9_cross_up_sma20,
    "ema9_cross_down_sma20": technical.ema9_cross_down_sma20,
}

_MACRO_FNS_V3: dict[str, Any] = {
    "vix_ret_1d": macro.vix_ret_1d,
    "vix_ret_5d": macro.vix_ret_5d,
    "vix_dist_ma10": macro.vix_dist_ma10,
    "vix_z20": macro.vix_z20,
    "vix_vol_10": macro.vix_vol_10,
    # USO removed; QQQ added
    "qqq_ret_1d": macro.qqq_ret_1d,
    "qqq_ret_5d": macro.qqq_ret_5d,
    "qqq_dist_ma10": macro.qqq_dist_ma10,
    "qqq_z20": macro.qqq_z20,
    "qqq_vol_10": macro.qqq_vol_10,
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
    # Oil (CL=F) added
    "oil_ret_1d": macro.oil_ret_1d,
    "oil_ret_5d": macro.oil_ret_5d,
    "oil_dist_ma10": macro.oil_dist_ma10,
    "oil_z20": macro.oil_z20,
    "oil_vol_10": macro.oil_vol_10,
}

_CROSS_ASSET_FNS_V3: dict[str, Any] = {
    "spy_qqq_ratio": cross_asset_v3.spy_qqq_ratio,
    "spy_qqq_ratio_z20": cross_asset_v3.spy_qqq_ratio_z20,
}

_SIMPLE_REGIME_FNS_V3: dict[str, Any] = {
    "vix_tercile": regimes.vix_tercile,
    "high_vix_flag": regimes.high_vix_flag,
    "oil_spike_flag_v3": regimes.oil_spike_flag_v3,
    "move_stress_flag": regimes.move_stress_flag,
    "risk_off_flag_v3": regimes.risk_off_flag_v3,
    "spy_trend": regimes.spy_trend,
}

_INTERACTION_FNS_V3: dict[str, Any] = {
    "ema9_ma20_x_vix": interactions.ema9_ma20_x_vix,
    "ma20_ma40_x_move": interactions.ma20_ma40_x_move,
    "return5d_x_vix": interactions.return5d_x_vix,
    "bollinger_x_move": interactions.bollinger_x_move,
    "volume_x_oil_v3": interactions.volume_x_oil_v3,
    "bb_width_x_move_z20": interactions.bb_width_x_move_z20,
    "return5d_x_move_z20": interactions.return5d_x_move_z20,
    "tlt_ret1d_x_move_ret1d": interactions.tlt_ret1d_x_move_ret1d,
}

_ALL_SIMPLE_FNS_V3: dict[str, Any] = {
    **_TECHNICAL_FNS_V3,
    **_MACRO_FNS_V3,
    **_CROSS_ASSET_FNS_V3,
    **_SIMPLE_REGIME_FNS_V3,
    **_INTERACTION_FNS_V3,
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _load_pre_window_peak_v3(config_dir: Path) -> float | None:
    regimes_path = config_dir / "regimes.yaml"
    if not regimes_path.exists():
        return None
    data = yaml.safe_load(regimes_path.read_text(encoding="utf-8"))
    try:
        return float(data["crisis_regime"]["pre_window_peak_lookup"]["value"])
    except (KeyError, TypeError):
        return None


def _compute_features_v3(panel: pd.DataFrame, pre_window_peak: float | None) -> pd.DataFrame:
    cols: dict[str, pd.Series] = {}
    for name, fn in _ALL_SIMPLE_FNS_V3.items():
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


def build_feature_panel_v3(
    panel: pd.DataFrame,
    cfg: Config,
    config_dir: Path | None = None,
) -> pd.DataFrame:
    """Build the V3 feature panel from the V3 clean panel.

    Parameters
    ----------
    panel:
        V3 clean panel (must contain _REQUIRED_COLUMNS_V3).
    cfg:
        V3 Config (used for holdout_start).
    config_dir:
        Path to the config directory with regimes.yaml and feature_overrides.yaml.
        Defaults to repo_root/config/v3.
    """
    if config_dir is None:
        config_dir = _REPO_ROOT / "config" / "v3"

    missing = [c for c in _REQUIRED_COLUMNS_V3 if c not in panel.columns]
    if missing:
        raise ValueError(f"Panel missing required columns: {missing}")

    holdout_start = pd.Timestamp(cfg.data.holdout_start)
    panel = panel[panel.index < holdout_start]

    target = compute_target(panel)

    pre_window_peak = _load_pre_window_peak_v3(config_dir)
    feature_df = _compute_features_v3(panel, pre_window_peak)
    feature_df["target"] = target

    # Leakage audits
    feat_cols_only = feature_df.drop(columns=["target"])

    def _build_fn(p: pd.DataFrame) -> pd.DataFrame:
        return _compute_features_v3(p, pre_window_peak)

    fi_violations = audit_future_invariance(feat_cols_only, panel, _build_fn, n_test_dates=5)
    if fi_violations:
        raise LeakageError(f"future_invariance violations: {fi_violations}")

    numeric_feat_cols = feat_cols_only.select_dtypes(include=["number"])
    overrides_path = config_dir / "feature_overrides.yaml"
    audit_target_correlation(numeric_feat_cols, target, overrides_path)

    features_dir = _REPO_ROOT / "src" / "spy_v2" / "features"
    neg_shifts = audit_negative_shifts(features_dir)
    if neg_shifts:
        raise LeakageError(f"negative_shift violations: {neg_shifts}")

    feature_df = feature_df[feature_df["target"].notna()]
    num_cols = feature_df.select_dtypes(include=["number"]).columns.tolist()
    feature_df = feature_df.dropna(subset=num_cols)

    return feature_df


def write_feature_panel_v3(
    feature_panel: pd.DataFrame,
    audit_report: dict,
    output_dir: Path,
    config_hash: str,
) -> Path:
    """Write V3 feature panel and sidecar to output_dir."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = output_dir / f"features_v3_{config_hash}.parquet"
    feature_panel.to_parquet(parquet_path, index=True)

    sha = _sha256_file(parquet_path)
    meta = {
        "row_count": len(feature_panel),
        "feature_count": len(feature_panel.columns) - 1,
        "date_start": str(feature_panel.index[0].date()),
        "date_end": str(feature_panel.index[-1].date()),
        "sha256": sha,
        "run_hash": hashlib.sha256(str(uuid.uuid4()).encode()).hexdigest()[:12],
        "audit_report": audit_report,
        "version": "v3",
    }
    meta_path = output_dir / f"features_v3_{config_hash}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return parquet_path


def load_feature_panel_v3(output_dir: Path, config_hash: str) -> tuple[pd.DataFrame, dict]:
    """Load V3 feature panel and metadata, verifying sha256 integrity."""
    output_dir = Path(output_dir)
    parquet_path = output_dir / f"features_v3_{config_hash}.parquet"
    meta_path = output_dir / f"features_v3_{config_hash}.meta.json"

    if not parquet_path.exists():
        raise FileNotFoundError(f"V3 feature panel not found: {parquet_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"V3 feature panel metadata not found: {meta_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    actual_sha = _sha256_file(parquet_path)

    if actual_sha != meta["sha256"]:
        raise ValueError(f"sha256 mismatch for {parquet_path.name}: " f"expected={meta['sha256']}, actual={actual_sha}")

    feature_panel = pd.read_parquet(parquet_path)
    return feature_panel, meta
