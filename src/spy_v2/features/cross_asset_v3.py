"""V3 cross-asset features: SPY/QQQ ratio and z-score.

2 features, all min_lag=0 -- both spy_close and qqq_close are known at close of day t.
"""

from __future__ import annotations

import pandas as pd

from spy_v2.features.macro import _z20
from spy_v2.integrity import LagContract, register_contract


def spy_qqq_ratio(panel: pd.DataFrame) -> pd.Series:
    """spy_close / qqq_close -- tech-vs-broad regime signal."""
    return panel["spy_close"] / panel["qqq_close"]


def spy_qqq_ratio_z20(panel: pd.DataFrame) -> pd.Series:
    """20-day rolling z-score of spy_qqq_ratio."""
    return _z20(spy_qqq_ratio(panel))


_CROSS_ASSET_V3_FEATURES = [
    ("spy_qqq_ratio", ["spy_close", "qqq_close"], "spy_close / qqq_close"),
    ("spy_qqq_ratio_z20", ["spy_close", "qqq_close"], "20-day z-score of spy_qqq_ratio"),
]

for _name, _cols, _desc in _CROSS_ASSET_V3_FEATURES:
    register_contract(LagContract(feature=_name, min_lag=0, source_columns=_cols, description=_desc))
