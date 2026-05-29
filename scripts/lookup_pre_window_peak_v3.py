#!/usr/bin/env python
"""One-time utility: look up the pre-window SPY peak for V3 crisis_regime seeding.

Queries yfinance for SPY adjusted close from 1999-01-01 to 2002-11-12 (dot-com peak),
finds the maximum, and prints values for config/v3/regimes.yaml.

Usage:
    python scripts/lookup_pre_window_peak_v3.py
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def main() -> None:
    import yfinance as yf  # noqa: PLC0415

    ticker = yf.Ticker("SPY")
    hist = ticker.history(start="1999-01-01", end="2002-11-13", auto_adjust=True)

    if hist.empty:
        print("ERROR: yfinance returned no data for SPY 1999-2002.")
        sys.exit(1)

    close = hist["Close"]
    peak_idx = close.idxmax()
    peak_value = float(close.max())
    peak_date = peak_idx.date() if hasattr(peak_idx, "date") else peak_idx
    today = date.today().isoformat()

    print(f"value: {peak_value:.4f}")
    print(f"peak_date: {peak_date}")
    print(f"lookup_date: {today}")
    print()
    print("Paste these into config/v3/regimes.yaml under crisis_regime.pre_window_peak_lookup:")
    print(f"  value: {peak_value:.4f}")
    print(f"  peak_date: {peak_date}")
    print(f"  lookup_date: {today}")


if __name__ == "__main__":
    main()
