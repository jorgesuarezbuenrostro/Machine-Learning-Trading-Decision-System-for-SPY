"""C3: Technical features — price-vs-MA, MA gaps, MA crosses, momentum, volume, volatility.

All features have min_lag=0: they depend only on spy_close and spy_volume known
at close of day t. Negative-index shifts are forbidden in this module.
"""

from __future__ import annotations

import pandas as pd

from spy_v2.integrity import LagContract, register_contract

# ---------------------------------------------------------------------------
# Internal helpers (not registered, not exported)
# ---------------------------------------------------------------------------


def _ma(panel: pd.DataFrame, window: int) -> pd.Series:
    """Simple moving average of spy_close with min_periods=window."""
    return panel["spy_close"].rolling(window, min_periods=window).mean()


def _ema(panel: pd.DataFrame, span: int) -> pd.Series:
    """Exponential moving average of spy_close."""
    return panel["spy_close"].ewm(span=span, min_periods=span, adjust=False).mean()


def _bollinger_top(panel: pd.DataFrame, window: int = 20, n_std: float = 2.0) -> pd.Series:
    m = _ma(panel, window)
    s = panel["spy_close"].rolling(window, min_periods=window).std()
    return m + n_std * s


def _bollinger_bottom(panel: pd.DataFrame, window: int = 20, n_std: float = 2.0) -> pd.Series:
    m = _ma(panel, window)
    s = panel["spy_close"].rolling(window, min_periods=window).std()
    return m - n_std * s


# ---------------------------------------------------------------------------
# Price-vs-MA features
# ---------------------------------------------------------------------------


def price_ema9(panel: pd.DataFrame) -> pd.Series:
    """spy_close / EMA9 - 1."""
    return panel["spy_close"] / _ema(panel, 9) - 1


def price_ma20(panel: pd.DataFrame) -> pd.Series:
    """spy_close / MA20 - 1."""
    return panel["spy_close"] / _ma(panel, 20) - 1


def price_ma40(panel: pd.DataFrame) -> pd.Series:
    """spy_close / MA40 - 1."""
    return panel["spy_close"] / _ma(panel, 40) - 1


def price_ma200(panel: pd.DataFrame) -> pd.Series:
    """spy_close / MA200 - 1."""
    return panel["spy_close"] / _ma(panel, 200) - 1


# ---------------------------------------------------------------------------
# MA gap features
# ---------------------------------------------------------------------------


def ema9_ma20_gap(panel: pd.DataFrame) -> pd.Series:
    """EMA9 / MA20 - 1."""
    return _ema(panel, 9) / _ma(panel, 20) - 1


def ma20_ma40_gap(panel: pd.DataFrame) -> pd.Series:
    """MA20 / MA40 - 1."""
    return _ma(panel, 20) / _ma(panel, 40) - 1


def ma40_ma200_gap(panel: pd.DataFrame) -> pd.Series:
    """MA40 / MA200 - 1."""
    return _ma(panel, 40) / _ma(panel, 200) - 1


# ---------------------------------------------------------------------------
# MA cross flags
# ---------------------------------------------------------------------------


def ema9_above_ma20(panel: pd.DataFrame) -> pd.Series:
    """1 if EMA9 > MA20, else 0. int8."""
    return (_ema(panel, 9) > _ma(panel, 20)).astype("int8")


def ma20_above_ma40(panel: pd.DataFrame) -> pd.Series:
    """1 if MA20 > MA40, else 0. int8."""
    return (_ma(panel, 20) > _ma(panel, 40)).astype("int8")


def ma40_above_ma200(panel: pd.DataFrame) -> pd.Series:
    """1 if MA40 > MA200, else 0. int8."""
    return (_ma(panel, 40) > _ma(panel, 200)).astype("int8")


def bullish_ma_stack(panel: pd.DataFrame) -> pd.Series:
    """1 if EMA9 > MA20 > MA40 > MA200. int8."""
    e9 = _ema(panel, 9)
    m20 = _ma(panel, 20)
    m40 = _ma(panel, 40)
    m200 = _ma(panel, 200)
    return ((e9 > m20) & (m20 > m40) & (m40 > m200)).astype("int8")


def bearish_ma_stack(panel: pd.DataFrame) -> pd.Series:
    """1 if EMA9 < MA20 < MA40 < MA200 (fully bearish MA stack). int8."""
    e9 = _ema(panel, 9)
    m20 = _ma(panel, 20)
    m40 = _ma(panel, 40)
    m200 = _ma(panel, 200)
    return ((e9 < m20) & (m20 < m40) & (m40 < m200)).astype("int8")


# ---------------------------------------------------------------------------
# Momentum and volume
# ---------------------------------------------------------------------------


def return_1d(panel: pd.DataFrame) -> pd.Series:
    """spy_close 1-day percent change."""
    return panel["spy_close"].pct_change(1, fill_method=None)


def return_5d(panel: pd.DataFrame) -> pd.Series:
    """spy_close 5-day percent change."""
    return panel["spy_close"].pct_change(5, fill_method=None)


def volume_ratio(panel: pd.DataFrame) -> pd.Series:
    """spy_volume / 20-day rolling mean of spy_volume."""
    return panel["spy_volume"] / panel["spy_volume"].rolling(20, min_periods=20).mean()


def bollinger_width(panel: pd.DataFrame) -> pd.Series:
    """(Bollinger top - Bollinger bottom) / MA20."""
    top = _bollinger_top(panel)
    bot = _bollinger_bottom(panel)
    m20 = _ma(panel, 20)
    return (top - bot) / m20


# ---------------------------------------------------------------------------
# V3 additions: MA100 stack, return_10d, bb_position, crossover events
# ---------------------------------------------------------------------------


def price_ma100(panel: pd.DataFrame) -> pd.Series:
    """spy_close / MA100 - 1."""
    return panel["spy_close"] / _ma(panel, 100) - 1


def ma40_ma100_gap(panel: pd.DataFrame) -> pd.Series:
    """MA40 / MA100 - 1."""
    return _ma(panel, 40) / _ma(panel, 100) - 1


def ma100_ma200_gap(panel: pd.DataFrame) -> pd.Series:
    """MA100 / MA200 - 1."""
    return _ma(panel, 100) / _ma(panel, 200) - 1


def ma40_above_ma100(panel: pd.DataFrame) -> pd.Series:
    """1 if MA40 > MA100, else 0. int8."""
    return (_ma(panel, 40) > _ma(panel, 100)).astype("int8")


def ma100_above_ma200(panel: pd.DataFrame) -> pd.Series:
    """1 if MA100 > MA200, else 0. int8."""
    return (_ma(panel, 100) > _ma(panel, 200)).astype("int8")


def bullish_ma_stack_v3(panel: pd.DataFrame) -> pd.Series:
    """1 if EMA9 > MA20 > MA40 > MA100 > MA200 (V3 5-layer stack). int8."""
    e9 = _ema(panel, 9)
    m20 = _ma(panel, 20)
    m40 = _ma(panel, 40)
    m100 = _ma(panel, 100)
    m200 = _ma(panel, 200)
    return ((e9 > m20) & (m20 > m40) & (m40 > m100) & (m100 > m200)).astype("int8")


def bearish_ma_stack_v3(panel: pd.DataFrame) -> pd.Series:
    """1 if EMA9 < MA20 < MA40 < MA100 < MA200 (V3 5-layer bearish stack). int8."""
    e9 = _ema(panel, 9)
    m20 = _ma(panel, 20)
    m40 = _ma(panel, 40)
    m100 = _ma(panel, 100)
    m200 = _ma(panel, 200)
    return ((e9 < m20) & (m20 < m40) & (m40 < m100) & (m100 < m200)).astype("int8")


def return_10d(panel: pd.DataFrame) -> pd.Series:
    """spy_close 10-day percent change."""
    return panel["spy_close"].pct_change(10, fill_method=None)


def bb_position(panel: pd.DataFrame) -> pd.Series:
    """Position of spy_close within Bollinger Band: (close - bottom) / (top - bottom).

    Falls back to 0.5 when band width is zero (constant 20-day price).
    NaN during first 20-day cold start.
    """
    top = _bollinger_top(panel)
    bot = _bollinger_bottom(panel)
    width = top - bot
    pos = (panel["spy_close"] - bot) / width
    pos = pos.where(width > 0, other=0.5)
    pos = pos.where(top.notna())
    return pos


def ema9_cross_up_sma20(panel: pd.DataFrame) -> pd.Series:
    """1 on the day EMA9 transitions from at-or-below MA20 to above MA20. int8.

    Uses shift(+1) for the previous day's state — pure lookback, no leakage.
    Only fires when MA20 was valid on the prior day (prevents cold-start artifact).
    """
    e9 = _ema(panel, 9)
    m20 = _ma(panel, 20)
    above_now = (e9 > m20) & m20.notna()
    above_prev = above_now.shift(1).fillna(False).astype(bool)
    prev_valid = m20.shift(1).notna()
    return ((above_now & ~above_prev) & prev_valid).astype("int8")


def ema9_cross_down_sma20(panel: pd.DataFrame) -> pd.Series:
    """1 on the day EMA9 transitions from at-or-above MA20 to below MA20. int8.

    Uses shift(+1) for the previous day's state — pure lookback, no leakage.
    Only fires when MA20 was valid on the prior day (prevents cold-start artifact).
    """
    e9 = _ema(panel, 9)
    m20 = _ma(panel, 20)
    below_now = (e9 < m20) & m20.notna()
    below_prev = below_now.shift(1).fillna(False).astype(bool)
    prev_valid = m20.shift(1).notna()
    return ((below_now & ~below_prev) & prev_valid).astype("int8")


# ---------------------------------------------------------------------------
# LagContract registrations (all min_lag=0)
# ---------------------------------------------------------------------------

_TECHNICAL_FEATURES = [
    ("price_ema9", ["spy_close"], "spy_close / EMA9 - 1"),
    ("price_ma20", ["spy_close"], "spy_close / MA20 - 1"),
    ("price_ma40", ["spy_close"], "spy_close / MA40 - 1"),
    ("price_ma200", ["spy_close"], "spy_close / MA200 - 1"),
    ("ema9_ma20_gap", ["spy_close"], "EMA9 / MA20 - 1"),
    ("ma20_ma40_gap", ["spy_close"], "MA20 / MA40 - 1"),
    ("ma40_ma200_gap", ["spy_close"], "MA40 / MA200 - 1"),
    ("ema9_above_ma20", ["spy_close"], "Binary: EMA9 > MA20"),
    ("ma20_above_ma40", ["spy_close"], "Binary: MA20 > MA40"),
    ("ma40_above_ma200", ["spy_close"], "Binary: MA40 > MA200"),
    ("bullish_ma_stack", ["spy_close"], "Binary: EMA9>MA20>MA40>MA200"),
    ("bearish_ma_stack", ["spy_close"], "Binary: EMA9<MA20<MA40<MA200"),
    ("return_1d", ["spy_close"], "1-day percent change"),
    ("return_5d", ["spy_close"], "5-day percent change"),
    ("volume_ratio", ["spy_volume"], "Volume / 20d rolling mean"),
    ("bollinger_width", ["spy_close"], "(BollingerTop - BollingerBottom) / MA20"),
    ("price_ma100", ["spy_close"], "spy_close / MA100 - 1"),
    ("ma40_ma100_gap", ["spy_close"], "MA40 / MA100 - 1"),
    ("ma100_ma200_gap", ["spy_close"], "MA100 / MA200 - 1"),
    ("ma40_above_ma100", ["spy_close"], "Binary: MA40 > MA100"),
    ("ma100_above_ma200", ["spy_close"], "Binary: MA100 > MA200"),
    ("bullish_ma_stack_v3", ["spy_close"], "Binary: EMA9>MA20>MA40>MA100>MA200"),
    ("bearish_ma_stack_v3", ["spy_close"], "Binary: EMA9<MA20<MA40<MA100<MA200"),
    ("return_10d", ["spy_close"], "10-day percent change"),
    ("bb_position", ["spy_close"], "Position within Bollinger Band [0, 1]"),
    ("ema9_cross_up_sma20", ["spy_close"], "Transition: EMA9 crossed above MA20"),
    ("ema9_cross_down_sma20", ["spy_close"], "Transition: EMA9 crossed below MA20"),
]

for _name, _cols, _desc in _TECHNICAL_FEATURES:
    register_contract(LagContract(feature=_name, min_lag=0, source_columns=_cols, description=_desc))
