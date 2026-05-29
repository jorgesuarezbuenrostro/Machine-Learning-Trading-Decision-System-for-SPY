"""Tests for E3-0: V3 config files exist and parse correctly."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

V3_CONFIG_DIR = REPO_ROOT / "config" / "v3"


class TestV3ConfigFiles:
    def test_models_yaml_exists_and_has_three_families(self):
        path = V3_CONFIG_DIR / "models.yaml"
        assert path.exists(), "config/v3/models.yaml not found"
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert "logistic_regression" in data
        assert "random_forest" in data
        assert "lightgbm" in data

    def test_logistic_regression_has_15_combinations(self):
        data = yaml.safe_load((V3_CONFIG_DIR / "models.yaml").read_text(encoding="utf-8"))
        lr = data["logistic_regression"]["param_grid"]
        total = len(lr["C"]) * len(lr["l1_ratio"])
        assert total == 15, f"Expected 15 LR combinations, got {total}"

    def test_random_forest_has_18_combinations(self):
        data = yaml.safe_load((V3_CONFIG_DIR / "models.yaml").read_text(encoding="utf-8"))
        rf = data["random_forest"]["param_grid"]
        total = len(rf["n_estimators"]) * len(rf["max_depth"]) * len(rf["min_samples_leaf"])
        assert total == 18, f"Expected 18 RF combinations, got {total}"

    def test_lightgbm_has_24_combinations(self):
        data = yaml.safe_load((V3_CONFIG_DIR / "models.yaml").read_text(encoding="utf-8"))
        lgb = data["lightgbm"]["param_grid"]
        total = len(lgb["n_estimators"]) * len(lgb["num_leaves"]) * len(lgb["learning_rate"])
        assert total == 24, f"Expected 24 LightGBM combinations, got {total}"

    def test_thresholds_yaml(self):
        data = yaml.safe_load((V3_CONFIG_DIR / "thresholds.yaml").read_text(encoding="utf-8"))
        assert data["threshold_grid"] == [0.50, 0.525, 0.55, 0.575, 0.60]
        assert data["threshold_tuning_cost_bps"] == 10
        assert data["epsilon_sharpe_tie"] == 0.02

    def test_bootstrap_yaml(self):
        data = yaml.safe_load((V3_CONFIG_DIR / "bootstrap.yaml").read_text(encoding="utf-8"))
        assert data["n_resamples"] == 10000
        assert data["block_length"] == 10
        assert data["bootstrap_seed"] == 2026
        assert data["n_random_paths"] == 5000

    def test_validation_yaml(self):
        data = yaml.safe_load((V3_CONFIG_DIR / "validation.yaml").read_text(encoding="utf-8"))
        assert data["inner_cv_folds"] == 5

    def test_interpretation_yaml(self):
        data = yaml.safe_load((V3_CONFIG_DIR / "interpretation.yaml").read_text(encoding="utf-8"))
        assert "permutation_importance" in data

    def test_experiment_matrix_v3_exists(self):
        path = V3_CONFIG_DIR / "experiment_matrix_v3.yaml"
        assert path.exists(), "config/v3/experiment_matrix_v3.yaml not found"

    def test_experiment_matrix_v3_has_8_active_headline_cells(self):
        data = yaml.safe_load((V3_CONFIG_DIR / "experiment_matrix_v3.yaml").read_text(encoding="utf-8"))
        active = [c for c in data["cells"] if c["status"] == "active"]
        assert len(active) == 8, f"Expected 8 active cells, got {len(active)}: {[c['cell_id'] for c in active]}"

    def test_experiment_matrix_v3_has_no_sentiment_cells(self):
        data = yaml.safe_load((V3_CONFIG_DIR / "experiment_matrix_v3.yaml").read_text(encoding="utf-8"))
        for c in data["cells"]:
            assert "sentiment" not in c.get("feature_set", ""), f"Sentiment in cell {c['cell_id']}"

    def test_experiment_matrix_v3_feature_sets(self):
        data = yaml.safe_load((V3_CONFIG_DIR / "experiment_matrix_v3.yaml").read_text(encoding="utf-8"))
        ml_cells = [
            c for c in data["cells"] if c.get("model") not in ("persistence_null", "turnover_matched_random_null")
        ]
        feature_sets = {c["feature_set"] for c in ml_cells}
        assert feature_sets == {"technical_v3", "technical_macro_regime_v3"}, f"Unexpected feature sets: {feature_sets}"

    def test_experiment_matrix_v3_not_hand_edited(self):
        data = yaml.safe_load((V3_CONFIG_DIR / "experiment_matrix_v3.yaml").read_text(encoding="utf-8"))
        assert data.get("_do_not_edit_manually") is True
