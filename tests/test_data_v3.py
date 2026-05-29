"""Tests for the V3 clean panel builder (data_v3.py)."""

from spy_v2.data_v3 import _V3_COLUMN_ORDER  # noqa: E402

_V3_COLUMNS = [
    "spy_open",
    "spy_high",
    "spy_low",
    "spy_close",
    "spy_volume",
    "vix_close",
    "qqq_close",
    "tlt_open",
    "tlt_high",
    "tlt_low",
    "tlt_close",
    "tlt_volume",
    "move_close",
    "oil_close",
    "dgs10",
]


def test_v3_column_order():
    """_V3_COLUMN_ORDER must match the expected 15-column list exactly."""
    assert _V3_COLUMN_ORDER == _V3_COLUMNS


def test_v3_no_uso_column():
    """V3 panel must NOT contain uso_close."""
    assert "uso_close" not in _V3_COLUMN_ORDER


def test_v3_has_qqq_and_oil():
    """V3 panel must contain qqq_close and oil_close."""
    assert "qqq_close" in _V3_COLUMN_ORDER
    assert "oil_close" in _V3_COLUMN_ORDER


def test_v3_has_move_column():
    """V3 panel must contain move_close."""
    assert "move_close" in _V3_COLUMN_ORDER


def test_v3_has_15_columns():
    """V3 panel must have exactly 15 columns."""
    assert len(_V3_COLUMN_ORDER) == 15
