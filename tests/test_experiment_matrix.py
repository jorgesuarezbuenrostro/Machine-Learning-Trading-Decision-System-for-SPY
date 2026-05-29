"""Tests for E7: experiment matrix structure and constraints."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


# ---------------------------------------------------------------------------
# Load experiment matrix
# ---------------------------------------------------------------------------


def _load_matrix() -> dict:
    em_path = REPO_ROOT / "config" / "experiment_matrix.yaml"
    assert em_path.exists(), "experiment_matrix.yaml not found — run generate_experiment_matrix.py"
    return yaml.safe_load(em_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Matrix structure tests
# ---------------------------------------------------------------------------


def test_matrix_has_required_keys():
    em = _load_matrix()
    required = {
        "_generated_by",
        "_do_not_edit_manually",
        "_sentiment_approved",
        "cells",
        "ablations",
    }
    missing = required - set(em.keys())
    assert not missing, f"Missing keys: {missing}"


def test_matrix_do_not_edit_marker():
    em = _load_matrix()
    assert em["_do_not_edit_manually"] is True


def test_no_reddit_in_active_headline_cells():
    """Reddit must not appear in any active headline cell (appendix-only constraint)."""
    em = _load_matrix()
    violations = [
        c for c in em["cells"] if "reddit" in c.get("feature_set", "").lower() and c.get("status") == "active"
    ]
    assert not violations, f"Reddit found in active cells: {violations}"


def test_active_headline_cell_count_when_sentiment_rejected():
    em = _load_matrix()
    if not em["_sentiment_approved"]:
        active = [c for c in em["cells"] if c["status"] == "active"]
        assert len(active) == 8, f"Expected 8 active cells when sentiment rejected, got {len(active)}"


def test_sentiment_cells_skipped_when_rejected():
    em = _load_matrix()
    if not em["_sentiment_approved"]:
        skipped = [c for c in em["cells"] if c.get("status") == "skipped_sentiment_not_approved"]
        assert len(skipped) == 3, f"Expected 3 skipped sentiment cells, got {len(skipped)}"


def test_all_cell_ids_unique():
    em = _load_matrix()
    cell_ids = [c["cell_id"] for c in em["cells"]]
    assert len(cell_ids) == len(set(cell_ids)), "Duplicate cell IDs found"


def test_null_cells_present():
    """Persistence and turnover-matched random null must be present."""
    em = _load_matrix()
    models = {c["model"] for c in em["cells"] if c["status"] == "active"}
    assert "persistence_null" in models
    assert "turnover_matched_random_null" in models


def test_ablation_a2a_active():
    """A2a (COVID include/exclude on best non-sentiment cell) must always be active."""
    em = _load_matrix()
    ablations = {a["cell_id"]: a for a in em.get("ablations", [])}
    assert "A2a" in ablations
    assert ablations["A2a"]["status"] == "active"


def test_ablation_a1_skipped_when_sentiment_rejected():
    """A1 (FinBERT vs LM) must be skipped when sentiment not approved."""
    em = _load_matrix()
    if not em["_sentiment_approved"]:
        ablations = {a["cell_id"]: a for a in em.get("ablations", [])}
        if "A1" in ablations:
            assert ablations["A1"]["status"] == "skipped_sentiment_not_approved"
