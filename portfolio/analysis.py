"""Offline audit of Jorge's exploratory collection snapshots.

These files are separate from the frozen V2/V3 model inputs. No model is trained,
no external provider is contacted, and no protected holdout loader is called.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOTS = ROOT / "portfolio" / "data"
TARGET_COLUMNS = {"future_return_5d", "target_buy"}
FEATURE_GROUPS = {
    "SPY market observations": ["Close", "High", "Low", "Open", "Volume"],
    "Trend and volatility indicators": [
        "EMA9",
        "SMA20",
        "SMA40",
        "SMA100",
        "SMA200",
        "BB_upper",
        "BB_lower",
        "BB_middle",
        "BB_width",
        "BB_position",
    ],
    "Cross-asset observations": ["VIX", "QQQ", "TLT", "OIL", "MOVE"],
    "Trailing SPY returns": ["return_1d", "return_5d", "return_10d"],
    "Moving-average gaps": [
        "ema9_sma20_gap",
        "sma20_sma40_gap",
        "sma40_sma100_gap",
        "sma100_sma200_gap",
    ],
    "Trailing cross-asset returns": [
        "vix_return_1d",
        "move_return_1d",
        "oil_return_1d",
        "qqq_return_1d",
        "tlt_return_1d",
    ],
    "Moving-average states": [
        "ema9_above_sma20",
        "sma20_above_sma40",
        "sma40_above_sma100",
        "sma100_above_sma200",
    ],
    "Crossover events": ["ema9_cross_up_sma20", "ema9_cross_down_sma20"],
    "Interaction features": [
        "ema9_sma20_x_vix",
        "bb_width_x_vix",
        "bb_width_x_move",
        "return_5d_x_vix",
        "return_5d_x_move",
        "oil_x_vix",
        "qqq_x_vix",
        "tlt_x_move",
    ],
}
FEATURE_COLUMNS = [column for columns in FEATURE_GROUPS.values() for column in columns]


def load_snapshots():
    """Load supplied CSVs without filling gaps or overwriting source values."""
    names = [
        "SPY_2000_2026.csv",
        "SPY_with_Technical_Features.csv",
        "SPY_Master_Feature_Engineered.csv",
    ]
    return {name: pd.read_csv(SNAPSHOTS / name, parse_dates=["Date"]).set_index("Date") for name in names}


def snapshot_summary(snapshots):
    return pd.DataFrame(
        [
            {
                "Snapshot": name,
                "Rows": len(frame),
                "Columns excluding Date": len(frame.columns),
                "Start": str(frame.index.min().date()),
                "End": str(frame.index.max().date()),
                "Duplicate dates": int(frame.index.duplicated().sum()),
            }
            for name, frame in snapshots.items()
        ]
    ).set_index("Snapshot")


def coverage_table(frame, columns=None):
    if columns is None:
        columns = ["Close", "VIX", "QQQ", "TLT", "OIL", "MOVE", "SMA200"]
    return pd.DataFrame(
        [
            {
                "Series": column,
                "First observed": str(frame[column].first_valid_index().date()),
                "Last observed": str(frame[column].last_valid_index().date()),
                "Available rows": int(frame[column].notna().sum()),
                "Missing rows": int(frame[column].isna().sum()),
                "Coverage %": round(100 * frame[column].notna().mean(), 2),
            }
            for column in columns
        ]
    ).set_index("Series")


def feature_dictionary():
    return pd.DataFrame(
        [
            {"Feature": column, "Group": group, "Role": "Exploratory input candidate"}
            for group, columns in FEATURE_GROUPS.items()
            for column in columns
        ]
        + [
            {"Feature": "future_return_5d", "Group": "Forward outcome", "Role": "Target only; excluded"},
            {"Feature": "target_buy", "Group": "Forward outcome", "Role": "Target only; excluded"},
        ]
    )
