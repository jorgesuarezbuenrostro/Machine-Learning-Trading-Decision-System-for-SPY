"""Tests for V3 DataConfig extensions."""

from datetime import date

import pytest

from spy_v2.config import DataConfig

BASE_SYMBOLS = {
    "spy": "SPY",
    "vix": "^VIX",
    "tlt": "TLT",
    "qqq": "QQQ",
    "oil": "CL=F",
    "move": "^MOVE",
}

BASE_DATES = {
    "window_start": date(2002, 11, 13),
    "window_end": date(2020, 3, 26),
    "holdout_start": date(2017, 1, 1),
}


def test_allow_yfinance_move_false_rejects_move_ticker():
    """Default (allow_yfinance_move=False) must still reject ^MOVE — V2 policy."""
    with pytest.raises(ValueError, match="allow_yfinance_move"):
        DataConfig(
            **BASE_DATES,
            symbols={**BASE_SYMBOLS},  # has move: ^MOVE
            frequency="B",
            fred_series=["DGS10"],
            allow_yfinance_move=False,
        )


def test_allow_yfinance_move_true_accepts_move_ticker():
    """allow_yfinance_move=True must allow move: ^MOVE (V3 policy)."""
    cfg = DataConfig(
        **BASE_DATES,
        symbols={**BASE_SYMBOLS},
        frequency="B",
        fred_series=["DGS10"],
        allow_yfinance_move=True,
    )
    assert cfg.symbols["move"] == "^MOVE"


def test_v2_config_unchanged_manual_still_works():
    """move: __manual__ must still be accepted regardless of allow_yfinance_move."""
    symbols = {**BASE_SYMBOLS, "move": "__manual__"}
    cfg = DataConfig(
        **BASE_DATES,
        symbols=symbols,
        frequency="B",
        fred_series=["DGS10"],
        allow_yfinance_move=False,
    )
    assert cfg.symbols["move"] == "__manual__"
