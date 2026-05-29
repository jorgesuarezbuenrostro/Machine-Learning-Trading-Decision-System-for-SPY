"""D5: Loughran-McDonald 2020 lexical sentiment scorer.

Lexicon: LM 2020 Master Dictionary (https://sraf.nd.edu/loughranmcdonald-master-dictionary/)
Negation: flip mode — negation word reverses sentiment of the next N tokens.
Formula: lm_score = (adj_positive - adj_negative) / max(token_count, 1)
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_TOKENIZER = re.compile(r"\b[a-z]+\b")


@dataclass
class LMConfig:
    lexicon_version: int
    lexicon_path: str
    negation_mode: str
    negation_window_tokens: int
    negation_words: list[str] = field(default_factory=list)


def load_lm_config(config_dir: Path) -> LMConfig:
    """Load LM scoring config from config/sentiment_scoring.yaml."""
    import yaml  # noqa: PLC0415

    cfg_path = config_dir / "sentiment_scoring.yaml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    lm = raw["lm"]
    return LMConfig(
        lexicon_version=lm["lexicon_version"],
        lexicon_path=lm["lexicon_path"],
        negation_mode=lm.get("negation_mode", "flip"),
        negation_window_tokens=lm.get("negation_window_tokens", 3),
        negation_words=[w.lower() for w in lm.get("negation_words", [])],
    )


def load_lm_dictionary(lexicon_path: Path) -> tuple[set[str], set[str], set[str]]:
    """Load LM 2020 CSV. Returns (positive_words, negative_words, negating_words).

    Words are lowercased. A word is positive/negative/negating if its
    corresponding column value != 0 in the master dictionary CSV.
    """
    import pandas as pd  # noqa: PLC0415

    if not lexicon_path.exists():
        raise FileNotFoundError(
            f"LM 2020 lexicon not found at: {lexicon_path}\n"
            "Download from: https://sraf.nd.edu/loughranmcdonald-master-dictionary/\n"
            "Save as: data/raw/lexicons/lm_2020_master_dict.csv"
        )

    df = pd.read_csv(lexicon_path)
    word_col = "Word" if "Word" in df.columns else df.columns[0]

    pos_col = next((c for c in df.columns if c.lower().startswith("positive")), None)
    neg_col = next((c for c in df.columns if c.lower().startswith("negative")), None)
    negating_col = next((c for c in df.columns if c.lower() == "negating"), None)

    words = df[word_col].str.lower()
    positive = set(words[df[pos_col] != 0].tolist()) if pos_col else set()
    negative = set(words[df[neg_col] != 0].tolist()) if neg_col else set()
    negating = set(words[df[negating_col] != 0].tolist()) if negating_col else set()

    logger.info(
        "LM dictionary loaded: %d positive, %d negative, %d negating words",
        len(positive),
        len(negative),
        len(negating),
    )
    return positive, negative, negating


def score_text(
    text: str,
    positive_words: set[str],
    negative_words: set[str],
    negation_words: set[str],
    negation_mode: str = "flip",
    negation_window: int = 3,
) -> dict[str, Any]:
    """Score a single text string using the LM lexicon.

    Returns dict with keys:
      positive_count, negative_count,
      negation_adjusted_positive_count, negation_adjusted_negative_count,
      token_count, lm_score
    """
    tokens = _TOKENIZER.findall(text.lower())

    pos_count = 0
    neg_count = 0
    adj_pos_count = 0
    adj_neg_count = 0
    negation_remaining = 0

    for token in tokens:
        if token in negation_words:
            negation_remaining = negation_window
            continue

        in_negation = negation_remaining > 0
        if negation_remaining > 0:
            negation_remaining -= 1

        if token in positive_words:
            pos_count += 1
            if in_negation and negation_mode == "flip":
                adj_neg_count += 1
            else:
                adj_pos_count += 1

        if token in negative_words:
            neg_count += 1
            if in_negation and negation_mode == "flip":
                adj_pos_count += 1
            else:
                adj_neg_count += 1

    token_count = len(tokens)
    lm_score = (adj_pos_count - adj_neg_count) / max(token_count, 1)

    return {
        "positive_count": pos_count,
        "negative_count": neg_count,
        "negation_adjusted_positive_count": adj_pos_count,
        "negation_adjusted_negative_count": adj_neg_count,
        "token_count": token_count,
        "lm_score": lm_score,
    }


def score_texts_lm(
    texts: list[str],
    cfg: LMConfig | None = None,
    config_dir: Path | None = None,
    positive_words: set[str] | None = None,
    negative_words: set[str] | None = None,
    negation_words: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Score a list of texts. Loads config and dictionary if not provided.

    For testing, pass positive_words, negative_words, negation_words directly.
    """
    if cfg is None:
        if config_dir is None:
            config_dir = Path(__file__).resolve().parent.parent.parent.parent / "config"
        cfg = load_lm_config(config_dir)

    if positive_words is None or negative_words is None:
        repo_root = Path(__file__).resolve().parent.parent.parent.parent
        lexicon_path = repo_root / cfg.lexicon_path
        loaded_pos, loaded_neg, loaded_neg_words = load_lm_dictionary(lexicon_path)
        if positive_words is None:
            positive_words = loaded_pos
        if negative_words is None:
            negative_words = loaded_neg
        if negation_words is None:
            negation_words = loaded_neg_words | set(cfg.negation_words)
    elif negation_words is None:
        negation_words = set(cfg.negation_words)

    return [
        score_text(
            text,
            positive_words,
            negative_words,
            negation_words,
            cfg.negation_mode,
            cfg.negation_window_tokens,
        )
        for text in texts
    ]
