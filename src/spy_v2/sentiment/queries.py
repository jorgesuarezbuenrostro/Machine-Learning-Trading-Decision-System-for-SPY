"""GDELT query construction for Phase D collection.

Query strategy:
  - Three broad financial/market terms covering SPY-relevant news.
  - One query per calendar month, collecting up to 250 articles per term.
  - Queries are read from config/sentiment_queries.yaml at runtime.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def load_query_config(config_dir: Path) -> dict:
    """Load sentiment_queries.yaml and return the gdelt sub-section."""
    import yaml  # noqa: PLC0415

    cfg_path = config_dir / "sentiment_queries.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return cfg


def query_hash(config: dict) -> str:
    """SHA-256 of the canonical JSON of the config dict (first 16 hex chars)."""
    canonical = json.dumps(config, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
