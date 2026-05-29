"""E3: Model wrappers and hyperparameter grids.

All models expose a common interface:
    fit(X, y) → self
    predict_proba(X) → np.ndarray of shape (n, 2) with probabilities in [0, 1]

Grid enumeration helpers produce the exact number of combinations required:
    - Logistic Regression elastic-net: 15
    - Random Forest: 18
    - LightGBM: 24
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_MODELS_CONFIG = _REPO_ROOT / "config" / "models.yaml"


# ---------------------------------------------------------------------------
# Common interface
# ---------------------------------------------------------------------------


class BaseModel:
    """Common interface for all Phase E models."""

    model_id: str = "base"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> BaseModel:
        raise NotImplementedError

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return (n, 2) array of [P(down), P(up)]."""
        raise NotImplementedError

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        proba = self.predict_proba(X)
        return (proba[:, 1] >= threshold).astype(int)


# ---------------------------------------------------------------------------
# Logistic Regression wrapper
# ---------------------------------------------------------------------------


@dataclass
class LogisticRegressionModel(BaseModel):
    """Elastic-net logistic regression (saga solver)."""

    C: float = 1.0
    l1_ratio: float = 0.5
    max_iter: int = 1000
    random_state: int = 2026

    def __post_init__(self) -> None:
        self.model_id = f"lr_C{self.C}_l1r{self.l1_ratio}"
        self._clf = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> LogisticRegressionModel:
        from sklearn.linear_model import LogisticRegression  # noqa: PLC0415

        self._clf = LogisticRegression(
            solver="saga",
            C=self.C,
            l1_ratio=self.l1_ratio,
            max_iter=self.max_iter,
            class_weight="balanced",
            random_state=self.random_state,
        )
        self._clf.fit(X, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self._clf is None:
            raise RuntimeError("Model not fitted — call fit() first.")
        proba = self._clf.predict_proba(X)
        return np.clip(proba, 0.0, 1.0)

    @property
    def coef_(self) -> np.ndarray | None:
        return getattr(self._clf, "coef_", None)

    def complexity_score(self) -> int:
        """Number of non-zero elastic-net coefficients."""
        if self._clf is None:
            return 0
        coef = self._clf.coef_
        return int(np.sum(coef != 0))


# ---------------------------------------------------------------------------
# Random Forest wrapper
# ---------------------------------------------------------------------------


@dataclass
class RandomForestModel(BaseModel):
    """Random Forest classifier."""

    n_estimators: int = 100
    max_depth: int | None = None
    min_samples_leaf: int = 1
    random_state: int = 2026

    def __post_init__(self) -> None:
        self.model_id = f"rf_n{self.n_estimators}_d{self.max_depth}_l{self.min_samples_leaf}"
        self._clf = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> RandomForestModel:
        from sklearn.ensemble import RandomForestClassifier  # noqa: PLC0415

        self._clf = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            class_weight="balanced",
            random_state=self.random_state,
            n_jobs=1,
        )
        self._clf.fit(X, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self._clf is None:
            raise RuntimeError("Model not fitted — call fit() first.")
        proba = self._clf.predict_proba(X)
        return np.clip(proba, 0.0, 1.0)

    def complexity_score(self) -> int:
        """n_estimators × max_depth_effective (None → 30)."""
        depth = self.max_depth if self.max_depth is not None else 30
        return self.n_estimators * depth


# ---------------------------------------------------------------------------
# LightGBM wrapper
# ---------------------------------------------------------------------------


@dataclass
class LightGBMModel(BaseModel):
    """LightGBM classifier."""

    n_estimators: int = 100
    num_leaves: int = 31
    learning_rate: float = 0.1
    random_state: int = 2026

    def __post_init__(self) -> None:
        self.model_id = f"lgb_n{self.n_estimators}_nl{self.num_leaves}_lr{self.learning_rate}"
        self._clf = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> LightGBMModel:
        from lightgbm import LGBMClassifier  # noqa: PLC0415

        self._clf = LGBMClassifier(
            n_estimators=self.n_estimators,
            num_leaves=self.num_leaves,
            learning_rate=self.learning_rate,
            class_weight="balanced",
            random_state=self.random_state,
            n_jobs=1,
            verbose=-1,
        )
        self._clf.fit(X, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self._clf is None:
            raise RuntimeError("Model not fitted — call fit() first.")
        proba = self._clf.predict_proba(X)
        return np.clip(proba, 0.0, 1.0)

    def complexity_score(self) -> int:
        """num_leaves × n_estimators."""
        return self.num_leaves * self.n_estimators


# ---------------------------------------------------------------------------
# Grid enumeration
# ---------------------------------------------------------------------------


def _load_models_config() -> dict[str, Any]:
    return yaml.safe_load(_MODELS_CONFIG.read_text(encoding="utf-8"))


def enumerate_lr_grid(cfg: dict | None = None) -> list[dict]:
    """Return list of hyperparameter dicts for all 15 LR combinations."""
    if cfg is None:
        cfg = _load_models_config()
    grid = cfg["logistic_regression"]["param_grid"]
    combos = []
    for vals in itertools.product(*[grid[k] for k in sorted(grid)]):
        params = dict(zip(sorted(grid), vals))
        combos.append(params)
    return combos


def enumerate_rf_grid(cfg: dict | None = None) -> list[dict]:
    """Return list of hyperparameter dicts for all 18 RF combinations."""
    if cfg is None:
        cfg = _load_models_config()
    grid = cfg["random_forest"]["param_grid"]
    combos = []
    for vals in itertools.product(*[grid[k] for k in sorted(grid)]):
        params = dict(zip(sorted(grid), vals))
        combos.append(params)
    return combos


def enumerate_lgb_grid(cfg: dict | None = None) -> list[dict]:
    """Return list of hyperparameter dicts for all 24 LGB combinations."""
    if cfg is None:
        cfg = _load_models_config()
    grid = cfg["lightgbm"]["param_grid"]
    combos = []
    for vals in itertools.product(*[grid[k] for k in sorted(grid)]):
        params = dict(zip(sorted(grid), vals))
        combos.append(params)
    return combos


def build_model(model_type: str, params: dict) -> BaseModel:
    """Instantiate a model from type string and parameter dict."""
    if model_type == "logistic_regression":
        return LogisticRegressionModel(**params)
    elif model_type == "random_forest":
        return RandomForestModel(**params)
    elif model_type == "lightgbm":
        return LightGBMModel(**params)
    else:
        raise ValueError(f"Unknown model_type: {model_type!r}")
