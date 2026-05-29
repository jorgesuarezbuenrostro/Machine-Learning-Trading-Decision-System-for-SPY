"""C5: Regime features — data-driven crisis detection, VIX terciles, oil/MOVE stress flags.

All features have min_lag=0 (expanding-window quantiles computed from [window_start, t]).
Per C-D12, full-sample quantiles are forbidden — expanding window is mandatory.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from spy_v2.integrity import LagContract, register_contract


def vix_tercile(panel: pd.DataFrame) -> pd.Series:
    """Expanding-window VIX tercile label: 'low', 'mid', 'high', or 'unknown'.

    Cold-start: first 60 trading days → 'unknown'.
    Expanding quantiles prevent look-ahead on thresholds.
    """
    cold_start = 60
    vix = panel["vix_close"]
    # min_periods=cold_start+1 ensures exactly cold_start rows remain "unknown"
    q33 = vix.expanding(min_periods=cold_start + 1).quantile(0.33)
    q67 = vix.expanding(min_periods=cold_start + 1).quantile(0.67)

    result = pd.Series("unknown", index=panel.index, dtype=object)
    warmed = q33.notna()
    result[warmed & (vix >= q67)] = "high"
    result[warmed & (vix <= q33)] = "low"
    result[warmed & (vix > q33) & (vix < q67)] = "mid"
    return result


def high_vix_flag(panel: pd.DataFrame, threshold_z: float = 1.0) -> pd.Series:
    """Binary flag: 1 if VIX z-score (expanding window) exceeds threshold_z.

    Cold-start: 0 for first 60 days.
    """
    cold_start = 60
    vix = panel["vix_close"]
    roll_mean = vix.expanding(min_periods=cold_start).mean()
    roll_std = vix.expanding(min_periods=cold_start).std()
    z = (vix - roll_mean) / roll_std.replace(0, np.nan)
    flag = (z > threshold_z).astype("int8")
    flag[roll_mean.isna()] = 0
    return flag


def oil_spike_flag(panel: pd.DataFrame, threshold_5d: float = 0.05) -> pd.Series:
    """Binary flag: 1 if uso_close 5-day return > threshold_5d."""
    ret5d = panel["uso_close"].pct_change(5, fill_method=None)
    return (ret5d > threshold_5d).astype("int8").where(ret5d.notna(), other=0).astype("int8")


def move_stress_flag(panel: pd.DataFrame, threshold_z: float = 1.0) -> pd.Series:
    """Binary flag: 1 if MOVE z-score (expanding window) exceeds threshold_z."""
    cold_start = 20
    move = panel["move_close"]
    roll_mean = move.expanding(min_periods=cold_start).mean()
    roll_std = move.expanding(min_periods=cold_start).std()
    z = (move - roll_mean) / roll_std.replace(0, np.nan)
    flag = (z > threshold_z).astype("int8")
    flag[roll_mean.isna()] = 0
    return flag


def risk_off_flag(panel: pd.DataFrame) -> pd.Series:
    """Binary flag: 1 if at least 2 of (high_vix_flag, oil_spike_flag, move_stress_flag) are 1."""
    h = high_vix_flag(panel).astype(int)
    o = oil_spike_flag(panel).astype(int)
    m = move_stress_flag(panel).astype(int)
    return ((h + o + m) >= 2).astype("int8")


# ---------------------------------------------------------------------------
# V3 regime variants (use oil_close from CL=F, not uso_close)
# ---------------------------------------------------------------------------


def oil_spike_flag_v3(panel: pd.DataFrame, threshold_5d: float = 0.05) -> pd.Series:
    """Binary flag: 1 if oil_close 5-day return > threshold_5d (V3, uses CL=F)."""
    ret5d = panel["oil_close"].pct_change(5, fill_method=None)
    return (ret5d > threshold_5d).astype("int8").where(ret5d.notna(), other=0).astype("int8")


def risk_off_flag_v3(panel: pd.DataFrame) -> pd.Series:
    """Binary flag: 1 if >=2 of (high_vix_flag, oil_spike_flag_v3, move_stress_flag) are 1."""
    h = high_vix_flag(panel).astype(int)
    o = oil_spike_flag_v3(panel).astype(int)
    m = move_stress_flag(panel).astype(int)
    return ((h + o + m) >= 2).astype("int8")


def spy_trend(panel: pd.DataFrame, window: int = 200) -> pd.Series:
    """Bull/bear trend label based on MA200 slope over last 20 days.

    Returns 'bull', 'bear', or 'unknown' (cold-start first 220 days).
    """
    cold_start = 220
    ma200 = panel["spy_close"].rolling(window, min_periods=window).mean()
    slope = ma200.diff(20)  # 20-day change in MA200

    result = pd.Series("unknown", index=panel.index, dtype=object)
    warmed = ma200.notna() & slope.notna()
    result[warmed & (slope > 0)] = "bull"
    result[warmed & (slope <= 0)] = "bear"
    # Force cold_start rows back to 'unknown'
    result.iloc[:cold_start] = "unknown"
    return result


def crisis_regime(
    panel: pd.DataFrame,
    dd_threshold: float = -0.20,
    pre_window_peak: float | None = None,
) -> pd.Series:
    """Data-driven peak-to-trough-to-recovery crisis detection (live-mode only, per C-D6).

    Algorithm (single forward pass, no look-ahead):
      1. running_peak starts at pre_window_peak (or -inf if None).
      2. For each row t:
         - Update running_peak = max(running_peak, spy_close[t]).
         - If not in_crisis: check drawdown from running_peak.
           If dd <= dd_threshold → enter crisis.
         - If in_crisis: check if price recovered to crisis_peak_value.
           If yes → exit crisis.
         - Record crisis flag.

    Parameters
    ----------
    pre_window_peak:
        Seed value from config/regimes.yaml to detect crises that started
        before the window begin date. Use None for unit tests starting at
        normal market state.
    """
    spy = panel["spy_close"].values
    n = len(spy)
    flags = np.zeros(n, dtype="int8")

    running_peak = pre_window_peak if pre_window_peak is not None else -float("inf")
    in_crisis = False
    crisis_peak_value: float | None = None

    for i in range(n):
        price = spy[i]
        if np.isnan(price):
            flags[i] = 1 if in_crisis else 0
            continue

        running_peak = max(running_peak, price)

        if not in_crisis:
            dd = price / running_peak - 1.0
            if dd <= dd_threshold:
                in_crisis = True
                crisis_peak_value = running_peak
        else:
            if crisis_peak_value is not None and price >= crisis_peak_value:
                in_crisis = False
                crisis_peak_value = None

        flags[i] = 1 if in_crisis else 0

    return pd.Series(flags, index=panel.index, dtype="int8")


def compute_regimes(panel: pd.DataFrame, regime_spec: dict) -> pd.DataFrame:
    """Orchestrator: build one column per regime in regime_spec.

    Parameters
    ----------
    regime_spec:
        Dict mapping output column name → {"type": <fn_name>, "kwargs": {...}}.
        Example:
            {"vix_tercile": {"type": "vix_tercile"},
             "crisis": {"type": "crisis_regime", "kwargs": {"pre_window_peak": 309.198}}}
    """
    _dispatch = {
        "vix_tercile": vix_tercile,
        "high_vix_flag": high_vix_flag,
        "oil_spike_flag": oil_spike_flag,
        "move_stress_flag": move_stress_flag,
        "risk_off_flag": risk_off_flag,
        "oil_spike_flag_v3": oil_spike_flag_v3,
        "risk_off_flag_v3": risk_off_flag_v3,
        "spy_trend": spy_trend,
        "crisis_regime": crisis_regime,
    }
    cols = {}
    for col_name, spec in regime_spec.items():
        fn_name = spec["type"]
        fn = _dispatch.get(fn_name)
        if fn is None:
            raise ValueError(f"Unknown regime type: '{fn_name}'")
        kwargs = spec.get("kwargs", {})
        cols[col_name] = fn(panel, **kwargs)
    return pd.DataFrame(cols, index=panel.index)


# ---------------------------------------------------------------------------
# LagContract registrations (all min_lag=0)
# ---------------------------------------------------------------------------

_REGIME_FEATURES = [
    ("vix_tercile", ["vix_close"], "Expanding-window VIX tercile"),
    ("high_vix_flag", ["vix_close"], "Binary: VIX expanding z-score > threshold"),
    ("oil_spike_flag", ["uso_close"], "Binary: USO 5d return > threshold"),
    ("move_stress_flag", ["move_close"], "Binary: MOVE expanding z-score > threshold"),
    ("risk_off_flag", ["vix_close", "uso_close", "move_close"], "Binary: >=2 stress flags active"),
    ("spy_trend", ["spy_close"], "Bull/bear based on MA200 slope"),
    ("crisis_regime", ["spy_close"], "Binary: peak-to-trough crisis detection"),
    ("oil_spike_flag_v3", ["oil_close"], "Binary: oil_close 5d return > threshold (V3 CL=F)"),
    ("risk_off_flag_v3", ["vix_close", "oil_close", "move_close"], "Binary: >=2 stress flags (V3)"),
]

for _name, _cols, _desc in _REGIME_FEATURES:
    register_contract(LagContract(feature=_name, min_lag=0, source_columns=_cols, description=_desc))
