"""Feature engineering package for SPY V2.

Exports build_feature_panel() as the single entry point for computing
all registered non-sentiment features.
"""

from __future__ import annotations

# Import submodules to trigger LagContract registration at package import time.
from spy_v2.features import (  # noqa: F401
    cross_asset_v3,
    interactions,
    macro,
    regimes,
    sentiment_contracts,
    technical,
)


def build_feature_panel():
    """Build the full feature panel. Implemented in C9 pipeline.py."""
    raise NotImplementedError("build_feature_panel is implemented in pipeline.py (Phase C, C9)")
