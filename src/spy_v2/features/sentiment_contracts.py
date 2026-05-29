"""Phase C reserves LagContract entries for Phase D sentiment features.

No functions are implemented here. Phase D adds implementations in
`src/spy_v2/features/sentiment.py`.
"""

from __future__ import annotations

from spy_v2.integrity import LagContract, register_contract

_TIMESTAMP_RULE = "news_published_at < market_close_t"

_PHASE_D_CONTRACTS = [
    ("sent_avg_lag1", "Daily mean FinBERT sentiment score — Phase D"),
    ("sent_std_lag1", "Daily std of FinBERT sentiment — Phase D"),
    ("sent_balance_lag1", "Bullish count minus bearish count — Phase D"),
    ("sent_bullish_ratio_lag1", "Bullish count / total count — Phase D"),
    ("sent_bearish_ratio_lag1", "Bearish count / total count — Phase D"),
    ("sent_news_count_lag1", "Total article count — Phase D"),
    ("sent_change_1d_lag1", "First difference of sent_avg — Phase D"),
    ("sent_ma3_lag1", "3-day rolling mean of sent_avg — Phase D"),
    ("sent_ma5_lag1", "5-day rolling mean of sent_avg — Phase D"),
    ("sent_vol_5_lag1", "5-day rolling std of sent_avg — Phase D"),
    ("sent_extreme_bullish_lag1", "Binary: sent_avg > 0.4 — Phase D"),
    ("sent_extreme_bearish_lag1", "Binary: sent_avg < -0.4 — Phase D"),
    ("sent_x_vix_z20_lag1", "Interaction: sent_avg × vix z-score — Phase D"),
    ("sent_x_move_z20_lag1", "Interaction: sent_avg × move z-score — Phase D"),
    ("sent_x_uso_z20_lag1", "Interaction: sent_avg × uso z-score — Phase D"),
    (
        "sent_bearish_ratio_x_vix_z20_lag1",
        "Interaction: sent_bearish_ratio × vix z-score — Phase D",
    ),
    (
        "sent_news_count_x_bollinger_width_lag1",
        "Interaction: sent_news_count × bollinger_width — Phase D",
    ),
]


def register_phase_d_contracts() -> None:
    for name, desc in _PHASE_D_CONTRACTS:
        register_contract(
            LagContract(
                feature=name,
                min_lag=1,
                source_columns=[],
                description=desc,
                source_timestamp_rule=_TIMESTAMP_RULE,
            )
        )


register_phase_d_contracts()
