"""Target convention (locked per C-D3):

target[t] = 1 if (spy_open[t+2] / spy_open[t+1] - 1) > 0 else 0

Timing interpretation:
- target[t] is the label associated with the signal generated at close of day t.
- The strategy uses signal[t] to take a position at open of day t+1.
- The position earns the return from open of t+1 to open of t+2.
- That return's sign IS the target at row t.

Why open-to-open: the strategy in Phase B uses open-to-open returns for
backtesting. Predicting a different return convention (close-to-close, multi-day)
would create a target-strategy mismatch — the model could be right about the
predicted quantity while the strategy loses money on the actual quantity.

Strict inequality: zero-return days are labeled SELL (0). The probability of an
exact zero is negligible on adjusted prices but the convention is locked.

Last two rows: target[T-1] and target[T] are NaN because they would require
open[T+1] and open[T+2] which do not exist. These rows are dropped before
joining with features.
"""

from __future__ import annotations

import pandas as pd


def compute_target(panel: pd.DataFrame) -> pd.Series:
    """Compute the binary forward-return target per C-D3.

    Parameters
    ----------
    panel:
        DataFrame with ``spy_open`` column, indexed by trading dates.

    Returns
    -------
    pd.Series
        Binary Int8 (nullable) series indexed identically to panel.
        Values: 1 (BUY) if open[t+2]/open[t+1] - 1 > 0, 0 (SELL) otherwise.
        Last two rows are pd.NA (insufficient forward data).
    """
    forward_return = panel["spy_open"].shift(-2) / panel["spy_open"].shift(-1) - 1
    target = (forward_return > 0).astype("Int8")
    target[forward_return.isna()] = pd.NA
    return target
