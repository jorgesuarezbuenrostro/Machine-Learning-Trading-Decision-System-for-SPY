"""C4: Macro features — VIX, USO, MOVE, TLT-derived returns, z-scores, distances.

20 features: 5 transforms × 4 assets (vix, uso, move, tlt).
All have min_lag=0 — macro closes are known at close of t.
"""

from __future__ import annotations

import pandas as pd

from spy_v2.integrity import LagContract, register_contract


def _ret_1d(series: pd.Series) -> pd.Series:
    return series.pct_change(1, fill_method=None)


def _ret_5d(series: pd.Series) -> pd.Series:
    return series.pct_change(5, fill_method=None)


def _dist_ma10(series: pd.Series) -> pd.Series:
    return series / series.rolling(10, min_periods=10).mean() - 1


def _z20(series: pd.Series) -> pd.Series:
    """Rolling-20 z-score. Constant input → std=0 → z-score=0.0 (not NaN)."""
    roll_mean = series.rolling(20, min_periods=20).mean()
    roll_std = series.rolling(20, min_periods=20).std()
    z = (series - roll_mean) / roll_std
    # Replace 0/0 (constant series) with 0.0
    z = z.where(roll_std > 0, other=0.0)
    # Mask cold-start rows where roll_mean is NaN
    z = z.where(roll_mean.notna())
    return z


def _vol_10(series: pd.Series) -> pd.Series:
    """10-day rolling std of 1-day returns."""
    return series.pct_change(1, fill_method=None).rolling(10, min_periods=10).std()


# ---------------------------------------------------------------------------
# VIX features
# ---------------------------------------------------------------------------


def vix_ret_1d(panel: pd.DataFrame) -> pd.Series:
    return _ret_1d(panel["vix_close"])


def vix_ret_5d(panel: pd.DataFrame) -> pd.Series:
    return _ret_5d(panel["vix_close"])


def vix_dist_ma10(panel: pd.DataFrame) -> pd.Series:
    return _dist_ma10(panel["vix_close"])


def vix_z20(panel: pd.DataFrame) -> pd.Series:
    return _z20(panel["vix_close"])


def vix_vol_10(panel: pd.DataFrame) -> pd.Series:
    return _vol_10(panel["vix_close"])


# ---------------------------------------------------------------------------
# USO features
# ---------------------------------------------------------------------------


def uso_ret_1d(panel: pd.DataFrame) -> pd.Series:
    return _ret_1d(panel["uso_close"])


def uso_ret_5d(panel: pd.DataFrame) -> pd.Series:
    return _ret_5d(panel["uso_close"])


def uso_dist_ma10(panel: pd.DataFrame) -> pd.Series:
    return _dist_ma10(panel["uso_close"])


def uso_z20(panel: pd.DataFrame) -> pd.Series:
    return _z20(panel["uso_close"])


def uso_vol_10(panel: pd.DataFrame) -> pd.Series:
    return _vol_10(panel["uso_close"])


# ---------------------------------------------------------------------------
# MOVE features
# ---------------------------------------------------------------------------


def move_ret_1d(panel: pd.DataFrame) -> pd.Series:
    return _ret_1d(panel["move_close"])


def move_ret_5d(panel: pd.DataFrame) -> pd.Series:
    return _ret_5d(panel["move_close"])


def move_dist_ma10(panel: pd.DataFrame) -> pd.Series:
    return _dist_ma10(panel["move_close"])


def move_z20(panel: pd.DataFrame) -> pd.Series:
    return _z20(panel["move_close"])


def move_vol_10(panel: pd.DataFrame) -> pd.Series:
    return _vol_10(panel["move_close"])


# ---------------------------------------------------------------------------
# TLT features (ingested unconditionally; regularization decides retention)
# ---------------------------------------------------------------------------


def tlt_ret_1d(panel: pd.DataFrame) -> pd.Series:
    return _ret_1d(panel["tlt_close"])


def tlt_ret_5d(panel: pd.DataFrame) -> pd.Series:
    return _ret_5d(panel["tlt_close"])


def tlt_dist_ma10(panel: pd.DataFrame) -> pd.Series:
    return _dist_ma10(panel["tlt_close"])


def tlt_z20(panel: pd.DataFrame) -> pd.Series:
    return _z20(panel["tlt_close"])


def tlt_vol_10(panel: pd.DataFrame) -> pd.Series:
    return _vol_10(panel["tlt_close"])


# ---------------------------------------------------------------------------
# QQQ features (V3 addition — tech-regime signal)
# ---------------------------------------------------------------------------


def qqq_ret_1d(panel: pd.DataFrame) -> pd.Series:
    return _ret_1d(panel["qqq_close"])


def qqq_ret_5d(panel: pd.DataFrame) -> pd.Series:
    return _ret_5d(panel["qqq_close"])


def qqq_dist_ma10(panel: pd.DataFrame) -> pd.Series:
    return _dist_ma10(panel["qqq_close"])


def qqq_z20(panel: pd.DataFrame) -> pd.Series:
    return _z20(panel["qqq_close"])


def qqq_vol_10(panel: pd.DataFrame) -> pd.Series:
    return _vol_10(panel["qqq_close"])


# ---------------------------------------------------------------------------
# Oil features (V3 addition — WTI CL=F replaces USO)
# ---------------------------------------------------------------------------


def oil_ret_1d(panel: pd.DataFrame) -> pd.Series:
    return _ret_1d(panel["oil_close"])


def oil_ret_5d(panel: pd.DataFrame) -> pd.Series:
    return _ret_5d(panel["oil_close"])


def oil_dist_ma10(panel: pd.DataFrame) -> pd.Series:
    return _dist_ma10(panel["oil_close"])


def oil_z20(panel: pd.DataFrame) -> pd.Series:
    return _z20(panel["oil_close"])


def oil_vol_10(panel: pd.DataFrame) -> pd.Series:
    return _vol_10(panel["oil_close"])


# ---------------------------------------------------------------------------
# LagContract registrations (all min_lag=0)
# ---------------------------------------------------------------------------

_MACRO_FEATURES = [
    ("vix_ret_1d", "vix_close"),
    ("vix_ret_5d", "vix_close"),
    ("vix_dist_ma10", "vix_close"),
    ("vix_z20", "vix_close"),
    ("vix_vol_10", "vix_close"),
    ("uso_ret_1d", "uso_close"),
    ("uso_ret_5d", "uso_close"),
    ("uso_dist_ma10", "uso_close"),
    ("uso_z20", "uso_close"),
    ("uso_vol_10", "uso_close"),
    ("move_ret_1d", "move_close"),
    ("move_ret_5d", "move_close"),
    ("move_dist_ma10", "move_close"),
    ("move_z20", "move_close"),
    ("move_vol_10", "move_close"),
    ("tlt_ret_1d", "tlt_close"),
    ("tlt_ret_5d", "tlt_close"),
    ("tlt_dist_ma10", "tlt_close"),
    ("tlt_z20", "tlt_close"),
    ("tlt_vol_10", "tlt_close"),
    ("qqq_ret_1d", "qqq_close"),
    ("qqq_ret_5d", "qqq_close"),
    ("qqq_dist_ma10", "qqq_close"),
    ("qqq_z20", "qqq_close"),
    ("qqq_vol_10", "qqq_close"),
    ("oil_ret_1d", "oil_close"),
    ("oil_ret_5d", "oil_close"),
    ("oil_dist_ma10", "oil_close"),
    ("oil_z20", "oil_close"),
    ("oil_vol_10", "oil_close"),
]

for _name, _col in _MACRO_FEATURES:
    register_contract(
        LagContract(
            feature=_name,
            min_lag=0,
            source_columns=[_col],
            description=f"{_name} from {_col}",
        )
    )
