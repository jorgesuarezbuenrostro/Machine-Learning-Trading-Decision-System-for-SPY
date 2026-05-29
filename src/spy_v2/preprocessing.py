"""E2: Fold-safe feature preprocessing.

All transformers (scaler, imputer) are fit exclusively on the outer training
fold data and then applied to the test fold. This prevents any look-ahead
leakage from held-out rows influencing feature scales or fill values.

Design:
- FoldPreprocessor is the public entry point.
- fit(X_train) → fits scaler and imputer on train rows only.
- transform(X)  → applies fitted transformers to any DataFrame.
- Categorical regime columns are label-encoded from train values only;
  unknown test categories are mapped to -1 (deterministic).
- Feature order is fixed at fit-time and validated on transform.
- Target column must NOT be present in X (enforced).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

logger = logging.getLogger(__name__)

_TARGET_COL = "target"


@dataclass
class FoldPreprocessor:
    """Fit-on-train-only preprocessing pipeline.

    Attributes
    ----------
    feature_order : list[str]
        Fixed column order established at fit-time.
    numeric_cols : list[str]
        Columns processed by scaler + imputer.
    categorical_cols : list[str]
        Columns processed by label encoder.
    _col_means : dict[str, float]
        Train-set means used for missing-value imputation.
    _col_scales : dict[str, float]
        Train-set std (ddof=1) used for standardisation; 1.0 if std==0.
    _label_maps : dict[str, dict]
        Mapping from category string to integer, learned from train only.
    """

    feature_order: list[str] = field(default_factory=list)
    numeric_cols: list[str] = field(default_factory=list)
    categorical_cols: list[str] = field(default_factory=list)
    _col_means: dict[str, float] = field(default_factory=dict)
    _col_scales: dict[str, float] = field(default_factory=dict)
    _label_maps: dict[str, dict] = field(default_factory=dict)
    _fitted: bool = False

    def fit(self, X_train: pd.DataFrame) -> FoldPreprocessor:
        """Learn all statistics from X_train only.

        Parameters
        ----------
        X_train : pd.DataFrame
            Training features. Must not contain the target column.
        """
        if _TARGET_COL in X_train.columns:
            raise ValueError(f"Target column '{_TARGET_COL}' must not be in X_train passed to FoldPreprocessor.")

        self.feature_order = list(X_train.columns)

        # Detect categoricals by dtype: object, string, or pandas StringDtype
        def _is_categorical(col: str) -> bool:
            dtype = X_train[col].dtype
            return pd.api.types.is_string_dtype(dtype) or pd.api.types.is_object_dtype(dtype)

        self.categorical_cols = [c for c in self.feature_order if _is_categorical(c)]
        self.numeric_cols = [c for c in self.feature_order if not _is_categorical(c)]

        # Numeric: mean and std from training rows (ignore NaN)
        for col in self.numeric_cols:
            series = X_train[col].dropna()
            self._col_means[col] = float(series.mean()) if len(series) > 0 else 0.0
            std = float(series.std(ddof=1)) if len(series) > 1 else 0.0
            self._col_scales[col] = std if std > 0 else 1.0

        # Categorical: label map from unique training values
        for col in self.categorical_cols:
            unique_vals = sorted(X_train[col].dropna().unique().tolist())
            self._label_maps[col] = {v: i for i, v in enumerate(unique_vals)}

        self._fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted transformations to X.

        Column order is reindexed to match feature_order (missing columns → NaN,
        extra columns → dropped). Unknown categories → -1.
        """
        if not self._fitted:
            raise RuntimeError("FoldPreprocessor.fit() must be called before transform().")

        # Align columns to fixed order
        X = X.reindex(columns=self.feature_order)

        out = X.copy()

        # Impute then standardise numeric columns
        for col in self.numeric_cols:
            out[col] = out[col].fillna(self._col_means[col])
            out[col] = (out[col] - self._col_means[col]) / self._col_scales[col]

        # Label-encode categorical columns (unknown → -1)
        for col in self.categorical_cols:
            label_map = self._label_maps[col]
            out[col] = out[col].map(label_map).fillna(-1).astype(int)

        return out

    def fit_transform(self, X_train: pd.DataFrame) -> pd.DataFrame:
        """Fit on X_train then transform it (convenience method)."""
        self.fit(X_train)
        return self.transform(X_train)
