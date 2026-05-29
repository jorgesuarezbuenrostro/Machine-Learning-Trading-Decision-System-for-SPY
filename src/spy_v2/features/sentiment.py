"""D7: Join daily sentiment features into the Phase C feature panel.

Joins the daily sentiment panel (17 Phase C reserved contracts) into
the non-sentiment feature panel produced by Phase C. Only 17 registered
columns are added; any extra sent_* columns raise ValueError.

Leakage properties:
  - All 17 sentiment features are _lag1 by construction (eligible_signal_date
    is the close-cutoff date; position takes effect the following trading day).
  - Negative shifting is absent from this module.
  - No forward-looking labels or returns are accessed.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

from spy_v2.sentiment.aggregate import EXPECTED_SENTIMENT_FEATURES, load_registry


def join_sentiment_panel(
    feature_panel: pd.DataFrame,
    sentiment_daily: pd.DataFrame,
    config_dir: Path,
    scorer: str = "finbert",
    query_hash: str = "",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Join 17 sentiment features into the Phase C feature panel.

    Parameters
    ----------
    feature_panel:
        Phase C feature panel (non-sentiment features + target).
    sentiment_daily:
        Daily sentiment panel from D6 (17 columns, indexed by trading day).
    config_dir:
        Path to config/ directory (used to load and verify the registry).
    scorer:
        Which scorer was used ("finbert" or "lm") — recorded in metadata.
    query_hash:
        GDELT query hash — recorded in metadata.

    Returns
    -------
    (joined_panel, metadata)
        joined_panel: feature_panel with all 17 sentiment columns added.
        metadata: dict with source, scorer, registry_hash, etc.
    """
    registry = load_registry(config_dir)
    registry_path = config_dir / "feature_contracts" / "phase_c_lag_contract_registry.yaml"
    registry_hash = hashlib.sha256(registry_path.read_bytes()).hexdigest()

    sent_cols = [c for c in EXPECTED_SENTIMENT_FEATURES if c in sentiment_daily.columns]
    sent_subset = sentiment_daily[sent_cols].reindex(feature_panel.index)

    joined = pd.concat([feature_panel, sent_subset], axis=1)

    sent_in_panel = [c for c in joined.columns if c.startswith("sent_")]
    unregistered = set(sent_in_panel) - set(EXPECTED_SENTIMENT_FEATURES)
    if unregistered:
        raise ValueError(f"Unregistered sentiment columns in joined panel: {unregistered}")

    missing = set(EXPECTED_SENTIMENT_FEATURES) - set(joined.columns)
    if missing:
        raise ValueError(f"Missing sentiment columns in joined panel: {missing}")

    meta: dict[str, Any] = {
        "source": "gdelt",
        "scorer": scorer,
        "registry_hash": registry_hash,
        "query_hash": query_hash,
        "sentiment_columns": EXPECTED_SENTIMENT_FEATURES,
        "sentiment_column_count": len(EXPECTED_SENTIMENT_FEATURES),
        "registry_format_version": registry.get("registry_format_version", 1),
    }
    return joined, meta
