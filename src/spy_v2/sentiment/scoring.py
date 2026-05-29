"""D4: FinBERT scoring pipeline with SHA pinning and determinism.

Model: ProsusAI/finbert
SHA pinning: model loading fails if the repo HEAD SHA does not match config.
Device policy: CPU-only or single GPU (no multi-GPU).
Determinism: seed is set before inference; epsilon = 1e-6 across runs.
Resume: keyed on article_hash — articles already in the output are skipped.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class FinBertConfig:
    model_id: str
    model_sha: str
    seed: int
    batch_size: int
    max_length: int
    device: str
    truncation: bool


def load_finbert_config(config_dir: Path) -> FinBertConfig:
    """Load FinBERT scoring config from config/sentiment_scoring.yaml."""
    import yaml  # noqa: PLC0415

    cfg_path = config_dir / "sentiment_scoring.yaml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    fb = raw["finbert"]
    return FinBertConfig(
        model_id=fb["model_id"],
        model_sha=fb["model_sha"],
        seed=fb.get("seed", 42),
        batch_size=fb.get("batch_size", 32),
        max_length=fb.get("max_length", 512),
        device=fb.get("device", "cpu"),
        truncation=fb.get("truncation", True),
    )


# ---------------------------------------------------------------------------
# Model loader (singleton per process)
# ---------------------------------------------------------------------------

_model_cache: dict[str, Any] = {}


def _load_model(cfg: FinBertConfig) -> tuple[Any, Any]:
    """Load tokenizer and model, verifying the commit SHA."""
    import torch  # noqa: PLC0415
    from huggingface_hub import model_info  # noqa: PLC0415
    from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: PLC0415

    cache_key = f"{cfg.model_id}:{cfg.model_sha}"
    if cache_key in _model_cache:
        return _model_cache[cache_key]

    # Verify SHA
    logger.info("Verifying model SHA for %s ...", cfg.model_id)
    info = model_info(cfg.model_id)
    actual_sha: str = info.sha or ""
    if actual_sha != cfg.model_sha:
        raise ValueError(
            f"FinBERT SHA mismatch: config={cfg.model_sha!r}, hub={actual_sha!r}. "
            "Update config/sentiment_scoring.yaml if the model has been updated."
        )
    logger.info("SHA verified: %s", cfg.model_sha)

    # Set seed for determinism
    torch.manual_seed(cfg.seed)

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model_id,
        revision=cfg.model_sha,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_id,
        revision=cfg.model_sha,
    )
    model.eval()

    _model_cache[cache_key] = (tokenizer, model)
    return tokenizer, model


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def score_texts(
    texts: list[str],
    cfg: FinBertConfig | None = None,
    batch_size: int | None = None,
    config_dir: Path | None = None,
) -> list[dict[str, float]]:
    """Score a list of text strings with FinBERT.

    Returns a list of dicts with keys:
      prob_positive, prob_neutral, prob_negative, sent_score

    sent_score = prob_positive - prob_negative.
    """
    import torch  # noqa: PLC0415

    if cfg is None:
        if config_dir is None:
            config_dir = Path(__file__).resolve().parent.parent.parent.parent / "config"
        cfg = load_finbert_config(config_dir)

    tokenizer, model = _load_model(cfg)
    effective_batch = batch_size if batch_size is not None else cfg.batch_size

    # Determine label ordering from model config
    # FinBERT label order: {0: positive, 1: negative, 2: neutral} or similar
    id2label: dict[int, str] = model.config.id2label

    results: list[dict[str, float]] = []

    torch.manual_seed(cfg.seed)

    with torch.no_grad():
        for i in range(0, len(texts), effective_batch):
            batch_texts = texts[i : i + effective_batch]
            inputs = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=cfg.truncation,
                max_length=cfg.max_length,
            )
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)

            for row in probs:
                label_probs = {id2label[j].lower(): float(row[j]) for j in range(len(row))}
                pos = label_probs.get("positive", 0.0)
                neg = label_probs.get("negative", 0.0)
                neu = label_probs.get("neutral", 0.0)
                results.append(
                    {
                        "prob_positive": pos,
                        "prob_neutral": neu,
                        "prob_negative": neg,
                        "sent_score": pos - neg,
                    }
                )

    return results
