"""Tests for C7: sentiment lag contract reservations."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import spy_v2.features.sentiment_contracts  # noqa: F401, E402 — triggers registration
from spy_v2.integrity import get_registered_contracts  # noqa: E402

_EXPECTED_SENT_NAMES = [
    "sent_avg_lag1",
    "sent_std_lag1",
    "sent_balance_lag1",
    "sent_bullish_ratio_lag1",
    "sent_bearish_ratio_lag1",
    "sent_news_count_lag1",
    "sent_change_1d_lag1",
    "sent_ma3_lag1",
    "sent_ma5_lag1",
    "sent_vol_5_lag1",
    "sent_extreme_bullish_lag1",
    "sent_extreme_bearish_lag1",
    "sent_x_vix_z20_lag1",
    "sent_x_move_z20_lag1",
    "sent_x_uso_z20_lag1",
    "sent_bearish_ratio_x_vix_z20_lag1",
    "sent_news_count_x_bollinger_width_lag1",
]


def test_exactly_17_sentiment_contracts():
    contracts = get_registered_contracts()
    sent = [n for n in contracts if n.startswith("sent_")]
    assert len(sent) == 17, f"Expected 17 sent_ contracts, got {len(sent)}: {sent}"


def test_all_expected_names_present():
    contracts = get_registered_contracts()
    for name in _EXPECTED_SENT_NAMES:
        assert name in contracts, f"Missing contract: '{name}'"


def test_all_sentiment_contracts_have_min_lag_1():
    contracts = get_registered_contracts()
    for name in _EXPECTED_SENT_NAMES:
        assert contracts[name].min_lag == 1, f"'{name}' must have min_lag=1"


def test_all_sentiment_contracts_have_source_timestamp_rule():
    contracts = get_registered_contracts()
    for name in _EXPECTED_SENT_NAMES:
        rule = contracts[name].source_timestamp_rule
        assert rule and len(rule) > 0, f"'{name}' must have non-empty source_timestamp_rule"


def test_sentiment_contracts_module_has_no_feature_functions():
    """Ensure no feature functions are defined (only imported) in sentiment_contracts.py."""
    import inspect

    import spy_v2.features.sentiment_contracts as sc

    fns = [
        name
        for name, obj in inspect.getmembers(sc, inspect.isfunction)
        if not name.startswith("_")
        and name != "register_phase_d_contracts"
        and getattr(obj, "__module__", "") == sc.__name__
    ]
    assert fns == [], f"sentiment_contracts.py must have no feature functions; found: {fns}"
