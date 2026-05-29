"""Tests for D5: Loughran-McDonald 2020 lexical sentiment scorer."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.sentiment.lm import (  # noqa: E402
    LMConfig,
    load_lm_config,
    score_text,
)

# ---------------------------------------------------------------------------
# Mini lexicon for unit tests — avoids CSV dependency
# ---------------------------------------------------------------------------

_POSITIVE = {"improve", "growth", "profit", "achieve", "good", "strong", "gain", "benefit"}
_NEGATIVE = {"decline", "loss", "bad", "negative", "fail", "weak", "risk", "adverse"}
_NEGATION = {"not", "no", "never", "neither", "nor"}


def _score(text: str) -> dict:
    return score_text(text, _POSITIVE, _NEGATIVE, _NEGATION, "flip", 3)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_lm_config_loads():
    cfg = load_lm_config(REPO_ROOT / "config")
    assert isinstance(cfg, LMConfig)


def test_lexicon_version_is_2020():
    cfg = load_lm_config(REPO_ROOT / "config")
    assert cfg.lexicon_version == 2020


def test_negation_mode_is_flip():
    cfg = load_lm_config(REPO_ROOT / "config")
    assert cfg.negation_mode == "flip"


def test_negation_window_is_3():
    cfg = load_lm_config(REPO_ROOT / "config")
    assert cfg.negation_window_tokens == 3


# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------


def test_output_fields_present():
    r = _score("growth profit")
    for field_name in (
        "positive_count",
        "negative_count",
        "negation_adjusted_positive_count",
        "negation_adjusted_negative_count",
        "token_count",
        "lm_score",
    ):
        assert field_name in r, f"Missing field: {field_name}"


# ---------------------------------------------------------------------------
# Sentiment direction
# ---------------------------------------------------------------------------


def test_positive_sentence():
    r = _score("The company showed strong growth and profit.")
    assert r["lm_score"] > 0


def test_negative_sentence():
    r = _score("The firm reported a decline and loss.")
    assert r["lm_score"] < 0


def test_neutral_sentence():
    r = _score("The committee reviewed the quarterly report.")
    assert r["lm_score"] == 0.0


# ---------------------------------------------------------------------------
# Negation (flip mode, window=3)
# ---------------------------------------------------------------------------


def test_not_good_is_negative():
    r = _score("not good")
    assert r["lm_score"] < 0, f"'not good' should be negative, got {r['lm_score']}"


def test_not_very_good_is_negative():
    # "not" negates next 3 tokens: "very", "good" — "good" is at position 2
    r = _score("not very good")
    assert r["lm_score"] < 0, f"'not very good' should be negative, got {r['lm_score']}"


def test_not_expected_to_improve():
    # "not" negates next 3 tokens: "expected", "to", "improve"
    r = _score("not expected to improve")
    assert r["lm_score"] < 0, f"'not expected to improve' should be negative, got {r['lm_score']}"


def test_not_bad_is_positive():
    r = _score("not bad at all")
    assert r["lm_score"] > 0, f"'not bad' should be positive, got {r['lm_score']}"


def test_not_materially_negative():
    # "not" negates next 3 tokens: "materially", "negative" — "negative" at position 2
    r = _score("not materially negative results")
    assert r["lm_score"] > 0, f"'not materially negative' should be positive, got {r['lm_score']}"


# ---------------------------------------------------------------------------
# Formula
# ---------------------------------------------------------------------------


def test_formula_consistency():
    r = _score("strong growth but some decline")
    expected = (
        r["negation_adjusted_positive_count"] - r["negation_adjusted_negative_count"]
    ) / max(r["token_count"], 1)
    assert abs(r["lm_score"] - expected) < 1e-10


def test_raw_counts_not_adjusted():
    # "not good not bad": good is positive→flipped to adj_neg; bad is negative→flipped to adj_pos
    r = _score("not good not bad")
    assert r["positive_count"] == 1
    assert r["negative_count"] == 1
    assert r["negation_adjusted_positive_count"] == 1
    assert r["negation_adjusted_negative_count"] == 1
    assert r["lm_score"] == 0.0


def test_token_count_includes_all_words():
    r = _score("the company showed strong growth")
    assert r["token_count"] == 5


# ---------------------------------------------------------------------------
# No leakage
# ---------------------------------------------------------------------------


def test_lm_module_no_target_or_returns():
    import inspect

    from spy_v2.sentiment import lm as sc

    src = inspect.getsource(sc)
    for forbidden in ("target", "spy_return", "pct_change", "shift(-"):
        assert forbidden not in src, f"lm.py must not reference '{forbidden}'"
