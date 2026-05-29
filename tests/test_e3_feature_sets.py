"""Tests for E3-1: V3 feature-set column routing logic."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

_TECHNICAL_COLS_V3 = {
    "bb_position",
    "bearish_ma_stack",
    "bearish_ma_stack_v3",
    "bollinger_width",
    "bullish_ma_stack",
    "bullish_ma_stack_v3",
    "ema9_above_ma20",
    "ema9_cross_down_sma20",
    "ema9_cross_up_sma20",
    "ema9_ma20_gap",
    "ma100_above_ma200",
    "ma100_ma200_gap",
    "ma20_above_ma40",
    "ma20_ma40_gap",
    "ma40_above_ma100",
    "ma40_above_ma200",
    "ma40_ma100_gap",
    "ma40_ma200_gap",
    "price_ema9",
    "price_ma100",
    "price_ma20",
    "price_ma200",
    "price_ma40",
    "return_10d",
    "return_1d",
    "return_5d",
    "volume_ratio",
}

_RESERVED_COLS = {"target", "spy_open", "spy_close", "spy_volume"}


def _make_v3_feature_panel_cols():
    """Return the expected set of 69 feature columns in a V3 feature panel."""
    from spy_v2.pipeline_v3 import _ALL_SIMPLE_FNS_V3

    return set(_ALL_SIMPLE_FNS_V3.keys()) | {"crisis_regime"}


class TestV3TechnicalColCount:
    def test_technical_cols_v3_has_27_entries(self):
        assert len(_TECHNICAL_COLS_V3) == 27, f"Expected 27, got {len(_TECHNICAL_COLS_V3)}"

    def test_technical_cols_v3_no_uso(self):
        uso = {c for c in _TECHNICAL_COLS_V3 if "uso" in c}
        assert uso == set(), f"uso_ columns found in V3 technical set: {uso}"

    def test_technical_cols_v3_no_macro(self):
        macro = {
            c for c in _TECHNICAL_COLS_V3 if any(c.startswith(p) for p in ("vix_", "qqq_", "oil_", "move_", "tlt_"))
        }
        assert macro == set(), f"Macro columns found in technical set: {macro}"


class TestV3AllCols:
    def test_all_v3_feature_cols_has_69_entries(self):
        all_cols = _make_v3_feature_panel_cols()
        assert len(all_cols) == 69, f"Expected 69 V3 feature cols, got {len(all_cols)}"

    def test_technical_subset_of_all(self):
        all_cols = _make_v3_feature_panel_cols()
        missing = _TECHNICAL_COLS_V3 - all_cols
        assert missing == set(), f"Technical cols missing from all_v3: {missing}"

    def test_all_has_oil_cols(self):
        all_cols = _make_v3_feature_panel_cols()
        oil = {c for c in all_cols if c.startswith("oil_")}
        assert len(oil) == 6, f"Expected 6 oil_ cols, got {oil}"

    def test_all_has_qqq_cols(self):
        all_cols = _make_v3_feature_panel_cols()
        qqq = {c for c in all_cols if c.startswith("qqq_")}
        assert len(qqq) == 5, f"Expected 5 qqq_ cols, got {qqq}"

    def test_all_has_no_uso_cols(self):
        all_cols = _make_v3_feature_panel_cols()
        uso = {c for c in all_cols if "uso" in c}
        assert uso == set(), f"uso_ columns found: {uso}"


class TestFeatureSetSelection:
    """Verify the selection logic that will be added to run_walk_forward_predictions.py."""

    def _select_features_v3(self, feature_set: str, all_panel_cols: list[str]) -> list[str]:
        """Mirror the logic to be added in run_walk_forward_predictions.py."""
        reserved = {"target", "spy_open", "spy_close", "spy_volume"}
        all_feature_cols = [c for c in all_panel_cols if c not in reserved]

        if feature_set == "technical_v3":
            return [c for c in all_feature_cols if c in _TECHNICAL_COLS_V3]
        elif feature_set == "technical_macro_regime_v3":
            return all_feature_cols
        else:
            raise ValueError(f"Unknown V3 feature set: {feature_set!r}")

    def test_technical_v3_selects_only_technical(self):
        from spy_v2.pipeline_v3 import _ALL_SIMPLE_FNS_V3

        all_cols = list(_ALL_SIMPLE_FNS_V3.keys()) + ["crisis_regime", "target", "spy_open"]
        selected = self._select_features_v3("technical_v3", all_cols)
        assert set(selected) == _TECHNICAL_COLS_V3

    def test_technical_macro_regime_v3_selects_all_features(self):
        from spy_v2.pipeline_v3 import _ALL_SIMPLE_FNS_V3

        all_cols = list(_ALL_SIMPLE_FNS_V3.keys()) + ["crisis_regime", "target", "spy_open"]
        selected = self._select_features_v3("technical_macro_regime_v3", all_cols)
        expected = set(all_cols) - {"target", "spy_open"}
        assert set(selected) == expected

    def test_technical_v3_has_27_features(self):
        from spy_v2.pipeline_v3 import _ALL_SIMPLE_FNS_V3

        all_cols = list(_ALL_SIMPLE_FNS_V3.keys()) + ["crisis_regime", "target", "spy_open"]
        selected = self._select_features_v3("technical_v3", all_cols)
        assert len(selected) == 27, f"Expected 27, got {len(selected)}"

    def test_technical_macro_regime_v3_has_69_features(self):
        from spy_v2.pipeline_v3 import _ALL_SIMPLE_FNS_V3

        all_cols = list(_ALL_SIMPLE_FNS_V3.keys()) + ["crisis_regime", "target", "spy_open"]
        selected = self._select_features_v3("technical_macro_regime_v3", all_cols)
        assert len(selected) == 69, f"Expected 69, got {len(selected)}"
