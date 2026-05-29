"""C6: Interaction features — technical × macro cross-products.

5 interactions: each is the element-wise product of one technical feature
and one macro feature. All have min_lag=0.
"""

from __future__ import annotations

import pandas as pd

from spy_v2.features.macro import (
    move_ret_1d,
    move_ret_5d,
    move_z20,
    oil_ret_1d,
    tlt_ret_1d,
    uso_ret_1d,
    vix_ret_1d,
    vix_z20,
)
from spy_v2.features.technical import (
    bollinger_width,
    ema9_ma20_gap,
    ma20_ma40_gap,
    return_5d,
    volume_ratio,
)
from spy_v2.integrity import LagContract, register_contract


def ema9_ma20_x_vix(panel: pd.DataFrame) -> pd.Series:
    return ema9_ma20_gap(panel) * vix_z20(panel)


def ma20_ma40_x_move(panel: pd.DataFrame) -> pd.Series:
    return ma20_ma40_gap(panel) * move_z20(panel)


def return5d_x_vix(panel: pd.DataFrame) -> pd.Series:
    return return_5d(panel) * vix_ret_1d(panel)


def bollinger_x_move(panel: pd.DataFrame) -> pd.Series:
    return bollinger_width(panel) * move_ret_5d(panel)


def volume_x_oil(panel: pd.DataFrame) -> pd.Series:
    return volume_ratio(panel) * uso_ret_1d(panel)


# ---------------------------------------------------------------------------
# V3 interactions: MOVE-based cross products + oil_close replacement
# ---------------------------------------------------------------------------


def volume_x_oil_v3(panel: pd.DataFrame) -> pd.Series:
    """volume_ratio x oil_ret_1d (V3: uses CL=F oil_close instead of uso_close)."""
    return volume_ratio(panel) * oil_ret_1d(panel)


def bb_width_x_move_z20(panel: pd.DataFrame) -> pd.Series:
    """bollinger_width x move_z20."""
    return bollinger_width(panel) * move_z20(panel)


def return5d_x_move_z20(panel: pd.DataFrame) -> pd.Series:
    """return_5d x move_z20."""
    return return_5d(panel) * move_z20(panel)


def tlt_ret1d_x_move_ret1d(panel: pd.DataFrame) -> pd.Series:
    """tlt_ret_1d x move_ret_1d."""
    return tlt_ret_1d(panel) * move_ret_1d(panel)


# ---------------------------------------------------------------------------
# LagContract registrations (all min_lag=0)
# ---------------------------------------------------------------------------

_INTERACTION_FEATURES = [
    (
        "ema9_ma20_x_vix",
        ["spy_close", "vix_close"],
        "ema9_ma20_gap × vix_z20",
    ),
    (
        "ma20_ma40_x_move",
        ["spy_close", "move_close"],
        "ma20_ma40_gap × move_z20",
    ),
    (
        "return5d_x_vix",
        ["spy_close", "vix_close"],
        "return_5d × vix_ret_1d",
    ),
    (
        "bollinger_x_move",
        ["spy_close", "move_close"],
        "bollinger_width × move_ret_5d",
    ),
    (
        "volume_x_oil",
        ["spy_volume", "uso_close"],
        "volume_ratio x uso_ret_1d",
    ),
    (
        "volume_x_oil_v3",
        ["spy_volume", "oil_close"],
        "volume_ratio x oil_ret_1d (V3 CL=F)",
    ),
    (
        "bb_width_x_move_z20",
        ["spy_close", "move_close"],
        "bollinger_width x move_z20",
    ),
    (
        "return5d_x_move_z20",
        ["spy_close", "move_close"],
        "return_5d x move_z20",
    ),
    (
        "tlt_ret1d_x_move_ret1d",
        ["tlt_close", "move_close"],
        "tlt_ret_1d x move_ret_1d",
    ),
]

for _name, _cols, _desc in _INTERACTION_FEATURES:
    register_contract(LagContract(feature=_name, min_lag=0, source_columns=_cols, description=_desc))
