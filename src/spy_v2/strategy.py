"""B1/B2: signal_to_weight, backtest engine, BacktestResult.

Open-to-open return convention (B-D2):
  returns[t] = open[t] / open[t-1] - 1
  vol_estimate[t] includes returns[t] (no .shift() applied)
  signal at close of t → weight[t] → executed at open of t+1
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from spy_v2.config import BacktestConfig, StrategyConfig


def _compute_realized_vol(panel: pd.DataFrame, cfg: StrategyConfig) -> pd.Series:
    """EWMA std of open-to-open returns, annualized by √252. No shift applied."""
    returns = panel["spy_open"].pct_change()
    return returns.ewm(
        halflife=cfg.vol_halflife_days, min_periods=cfg.vol_min_days
    ).std() * np.sqrt(252)


def signal_to_weight(
    signal: pd.Series,
    panel: pd.DataFrame,
    cfg: StrategyConfig,
) -> pd.Series:
    """Convert a probability signal to vol-targeted position weights.

    Parameters
    ----------
    signal:
        Daily signal values in [0, 1].  Index must align with panel.
    panel:
        DataFrame containing ``spy_open`` column.
    cfg:
        Strategy configuration.

    Returns
    -------
    pd.Series
        Weight series aligned to signal.index, values in [0, max_leverage].
        Cold-start rows (fewer than vol_min_days returns) are 0.

    Timestamp alignment (open-to-open return convention):

    - signal[t] represents the signal generated at close of day t.
    - The weight at row t represents the position taken at open of day t+1.
    - returns = panel["spy_open"].pct_change()
      returns[t] = (open[t] / open[t-1]) - 1
      This is the return from open of t-1 to open of t — information available
      at open of t, and therefore at close of t.
    - vol_estimate[t] uses EWMA over returns[0..t] inclusive.
      Because returns[t] is known at open of t < close of t < open of t+1,
      using vol_estimate[t] to size weight[t] is leak-safe by construction.
    - NO .shift() is applied to vol_estimate. The lag is provided by the
      return convention, not by an explicit shift.

    Worked example (date t = 2023-06-15, halflife = 20):
      - 2023-06-14 close: signal[t-1] generated using features through close of t-1.
      - 2023-06-15 open: returns[t] = open[t]/open[t-1] - 1 known.
                         weight[t-1] executed.
      - 2023-06-15 close: signal[t] generated. vol_estimate[t] computed using
                          returns[0..t]. All inputs known.
      - 2023-06-16 open: weight[t] executed at this price.
      - 2023-06-16 open to 2023-06-17 open: period during which weight[t] earns return.
    """
    realized_vol = _compute_realized_vol(panel, cfg)
    binary_signal = (signal >= cfg.signal_threshold).astype(float)
    leverage = (cfg.vol_target_annual / realized_vol).clip(upper=cfg.max_leverage)
    weight = binary_signal * leverage
    # Cold-start: no vol estimate yet (NaN before min_periods) → zero weight
    weight = weight.where(realized_vol.notna(), cfg.cold_start_weight)
    return weight.reindex(signal.index)


@dataclass(frozen=True)
class BacktestResult:
    """Structured output of a backtest run.

    Series attributes are indexed by the weight dates (panel.index minus the last row,
    because the last weight's forward return is unavailable).

    Attributes
    ----------
    weights:
        Position weights w_t ∈ [0, max_leverage].
    gross_returns:
        w_t × forward_open_return_t.
    costs:
        |Δw_t| × roundtrip_bps / 2 / 10_000.  First row: |w[0]|.
    net_returns:
        gross_returns - costs.
    equity_curve:
        (1 + net_returns).cumprod() × initial_capital.
    turnover:
        |Δw_t|.  First row: |w[0]| (entering from flat).
    meta:
        Scalar metadata: label, period_start, period_end, n_days,
        run_hash, plus config snapshots.
    """

    weights: pd.Series
    gross_returns: pd.Series
    costs: pd.Series
    net_returns: pd.Series
    equity_curve: pd.Series
    turnover: pd.Series
    meta: dict[str, Any]

    def to_parquet(self, path: Path) -> None:
        """Write parquet + sidecar meta.json.

        Parameters
        ----------
        path:
            Destination path for the parquet file.  The meta JSON is written
            alongside as ``path.with_suffix('.meta.json')``.
        """
        path = Path(path)
        df = pd.DataFrame(
            {
                "weights": self.weights,
                "gross_returns": self.gross_returns,
                "costs": self.costs,
                "net_returns": self.net_returns,
                "equity_curve": self.equity_curve,
                "turnover": self.turnover,
            }
        )
        df.to_parquet(path)
        meta_serializable = {
            k: (v.isoformat() if isinstance(v, date) else v) for k, v in self.meta.items()
        }
        path.with_suffix(".meta.json").write_text(
            json.dumps(meta_serializable, indent=2, default=str), encoding="utf-8"
        )

    @classmethod
    def from_parquet(cls, path: Path) -> BacktestResult:
        """Load from parquet + sidecar meta.json.

        Raises
        ------
        FileNotFoundError
            If the sidecar JSON is missing (includes expected path in message).
        """
        path = Path(path)
        meta_path = path.with_suffix(".meta.json")
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Sidecar meta.json not found: {meta_path}. "
                "Ensure both the parquet and .meta.json files are present."
            )
        df = pd.read_parquet(path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return cls(
            weights=df["weights"],
            gross_returns=df["gross_returns"],
            costs=df["costs"],
            net_returns=df["net_returns"],
            equity_curve=df["equity_curve"],
            turnover=df["turnover"],
            meta=meta,
        )


def backtest_from_weights(
    weights: pd.Series,
    panel: pd.DataFrame,
    bt_cfg: BacktestConfig,
    label: str,
) -> BacktestResult:
    """Apply weights to market returns, charge costs, and return a BacktestResult.

    Parameters
    ----------
    weights:
        Position weights series (output of ``signal_to_weight`` or a null signal).
    panel:
        DataFrame containing at minimum ``spy_open``.
    bt_cfg:
        Backtest configuration (cost level, initial capital).
    label:
        Human-readable identifier stored in meta.

    Returns
    -------
    BacktestResult
        All series share ``weights.index[:-1]`` (last weight's forward return is NaN).
    """
    # Forward open-to-open return: r[t] = open[t+1] / open[t] - 1
    # Computed without shift(-1) to satisfy the no-negative-shift rule outside targets.py.
    opens = panel["spy_open"].values
    fwd_arr = np.empty(len(opens))
    fwd_arr[:-1] = opens[1:] / opens[:-1] - 1.0
    fwd_arr[-1] = np.nan
    forward_returns = pd.Series(fwd_arr, index=panel["spy_open"].index).reindex(weights.index)

    # Drop last row (no forward return available)
    valid_idx = forward_returns.dropna().index
    w = weights.reindex(valid_idx)
    fwd = forward_returns.reindex(valid_idx)

    # Turnover: first row = |w[0]|, subsequent = |Δw|
    w_prev = pd.Series(np.concatenate([[0.0], w.values[:-1]]), index=valid_idx, name="w_prev")
    turnover = (w - w_prev).abs()

    costs = turnover * (bt_cfg.roundtrip_bps / 2.0) / 10_000.0
    gross = w * fwd
    net = gross - costs
    equity = (1.0 + net).cumprod() * bt_cfg.initial_capital

    run_hash = hashlib.sha256(
        (label + str(bt_cfg.roundtrip_bps) + str(uuid.uuid4())).encode()
    ).hexdigest()[:16]

    meta: dict[str, Any] = {
        "label": label,
        "period_start": str(valid_idx[0].date()),
        "period_end": str(valid_idx[-1].date()),
        "n_days": len(valid_idx),
        "run_hash": run_hash,
        "roundtrip_bps": bt_cfg.roundtrip_bps,
        "initial_capital": bt_cfg.initial_capital,
    }

    return BacktestResult(
        weights=w,
        gross_returns=gross,
        costs=costs,
        net_returns=net,
        equity_curve=equity,
        turnover=turnover,
        meta=meta,
    )


def backtest(
    signal: pd.Series,
    panel: pd.DataFrame,
    strat_cfg: StrategyConfig,
    bt_cfg: BacktestConfig,
    label: str,
) -> BacktestResult:
    """Convenience wrapper: signal → weights → backtest.

    Equivalent to ``backtest_from_weights(signal_to_weight(signal, panel, strat_cfg), ...)``.
    """
    weights = signal_to_weight(signal, panel, strat_cfg)
    return backtest_from_weights(weights, panel, bt_cfg, label)
