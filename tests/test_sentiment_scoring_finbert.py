"""Tests for D4: FinBERT scoring pipeline with SHA pinning."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.sentiment.scoring import (  # noqa: E402
    FinBertConfig,
    load_finbert_config,
    score_texts,
)

# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def test_finbert_config_loads():
    cfg = load_finbert_config(REPO_ROOT / "config")
    assert isinstance(cfg, FinBertConfig)


def test_finbert_config_has_40char_sha():
    cfg = load_finbert_config(REPO_ROOT / "config")
    assert len(cfg.model_sha) == 40, f"model_sha must be 40 chars, got {len(cfg.model_sha)}"
    assert cfg.model_sha.isalnum(), "model_sha must be alphanumeric hex"


def test_finbert_config_has_model_id():
    cfg = load_finbert_config(REPO_ROOT / "config")
    assert cfg.model_id == "ProsusAI/finbert"


def test_finbert_config_has_seed():
    cfg = load_finbert_config(REPO_ROOT / "config")
    assert isinstance(cfg.seed, int)


# ---------------------------------------------------------------------------
# score_texts output schema
# ---------------------------------------------------------------------------


def test_score_texts_returns_required_fields():
    """score_texts on a short list returns all required output fields."""
    texts = ["Stocks rise on earnings beat.", "Market falls on recession fears."]
    results = score_texts(texts, batch_size=2)
    assert len(results) == 2
    for rec in results:
        assert "prob_positive" in rec
        assert "prob_neutral" in rec
        assert "prob_negative" in rec
        assert "sent_score" in rec


def test_sent_score_is_prob_pos_minus_prob_neg():
    texts = ["Earnings beat expectations."]
    results = score_texts(texts, batch_size=1)
    rec = results[0]
    expected = rec["prob_positive"] - rec["prob_negative"]
    assert abs(rec["sent_score"] - expected) < 1e-6


def test_probabilities_sum_to_one():
    texts = ["Interest rates remain unchanged."]
    results = score_texts(texts, batch_size=1)
    rec = results[0]
    total = rec["prob_positive"] + rec["prob_neutral"] + rec["prob_negative"]
    assert abs(total - 1.0) < 1e-5


def test_probabilities_in_unit_interval():
    texts = ["Fed raises rates by 50 bps."]
    results = score_texts(texts, batch_size=1)
    rec = results[0]
    for key in ("prob_positive", "prob_neutral", "prob_negative"):
        assert 0.0 <= rec[key] <= 1.0, f"{key} out of [0,1]: {rec[key]}"


def test_positive_text_has_positive_score():
    texts = ["Stock market surges to record highs on strong earnings."]
    results = score_texts(texts, batch_size=1)
    assert results[0]["prob_positive"] > results[0]["prob_negative"]


def test_negative_text_has_negative_score():
    texts = ["Market crashes amid recession fears and rising unemployment."]
    results = score_texts(texts, batch_size=1)
    assert results[0]["prob_negative"] > results[0]["prob_positive"]


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_score_texts_deterministic():
    """Same input twice gives identical outputs (epsilon = 1e-6)."""
    texts = ["SPY ETF gains 2% as investors cheer strong jobs report."]
    r1 = score_texts(texts, batch_size=1)
    r2 = score_texts(texts, batch_size=1)
    for key in ("prob_positive", "prob_neutral", "prob_negative", "sent_score"):
        assert abs(r1[0][key] - r2[0][key]) < 1e-6, f"{key} not deterministic"


# ---------------------------------------------------------------------------
# No target/returns access
# ---------------------------------------------------------------------------


def test_scoring_module_loads_no_target_or_returns():
    import inspect

    from spy_v2.sentiment import scoring as sc

    src = inspect.getsource(sc)
    for forbidden in ("target", "spy_return", "pct_change", "shift(-"):
        assert forbidden not in src, f"scoring.py must not reference '{forbidden}'"
