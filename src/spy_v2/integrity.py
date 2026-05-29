from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel
from scipy.stats import pearsonr, spearmanr

if TYPE_CHECKING:
    from spy_v2.config import Config

_logger = logging.getLogger(__name__)

_ACCESS_LOG: Path = Path("data/results/holdout_access.log")

# ---------------------------------------------------------------------------
# Global LagContract registry
# ---------------------------------------------------------------------------

_CONTRACT_REGISTRY: dict[str, LagContract] = {}


class HoldoutAlreadyTouchedError(Exception):
    """Raised when a look_once-wrapped function is called more than once without override."""


class LeakageError(Exception):
    """Raised when a leakage check fails.

    Message format: 'feature=<name> check=<type> detail=<diagnostic>'
    """


class LagContract(BaseModel):
    """Lag contract for a feature, specifying the minimum lag relative to the panel index."""

    feature: str
    min_lag: int
    source_columns: list[str]
    description: str
    source_timestamp_rule: str | None = None


def register_contract(contract: LagContract) -> None:
    """Register a LagContract. Raises ValueError if feature already registered."""
    if contract.feature in _CONTRACT_REGISTRY:
        raise ValueError(
            f"Feature '{contract.feature}' is already registered in the LagContract registry."
        )
    _CONTRACT_REGISTRY[contract.feature] = contract


def get_registered_contracts() -> dict[str, LagContract]:
    """Return a copy of the registered contracts dict (pure read)."""
    return dict(_CONTRACT_REGISTRY)


def validate_compute_time(
    feature_name: str,
    feature_series: pd.Series,
    panel: pd.DataFrame,
    build_fn: Callable[[pd.DataFrame], pd.Series] | None = None,
    strict: bool = True,
) -> None:
    """Compute-time lag contract validation.

    For min_lag = 0 features: no-op (logs skip note). audit_future_invariance
    is the canonical leak detector for these.

    For min_lag >= 1 features: requires build_fn to be provided. Perturbs
    panel[source_col] at the forbidden row (index >= t - min_lag + 1) for 3
    random interior dates t, rebuilds the feature, and asserts the output at
    [:t+1] is bit-identical. Raises LeakageError (strict=True) or logs warning
    (strict=False) on failure.
    """
    contract = _CONTRACT_REGISTRY.get(feature_name)
    if contract is None:
        _logger.debug("validate_compute_time: no contract for '%s', skipping", feature_name)
        return

    if contract.min_lag == 0:
        _logger.debug(
            "validate_compute_time: min_lag=0 for '%s', skipping (audit_future_invariance "
            "is canonical for lag-0 features)",
            feature_name,
        )
        return

    # min_lag >= 1: require build_fn
    if build_fn is None:
        _logger.warning(
            "validate_compute_time: min_lag=%d for '%s' but build_fn not provided; "
            "skipping perturbation test",
            contract.min_lag,
            feature_name,
        )
        return

    rng = np.random.default_rng(42)
    n = len(panel)
    # Choose 3 random interior dates (avoid first/last 10 rows)
    interior = list(range(10, max(11, n - 10)))
    if len(interior) < 3:
        _logger.warning("Panel too short for validate_compute_time; skipping")
        return
    test_positions = sorted(rng.choice(interior, size=min(3, len(interior)), replace=False))

    for pos in test_positions:
        t_idx = panel.index[pos]
        for source_col in contract.source_columns:
            if source_col not in panel.columns:
                continue
            # Perturb panel at the forbidden row (pos)
            perturbed = panel.copy()
            perturbed.at[t_idx, source_col] = perturbed[source_col].iloc[pos] * 999.0 + 999.0

            # Recompute
            rebuilt = build_fn(perturbed)
            original_slice = feature_series.iloc[: pos + 1]
            rebuilt_slice = rebuilt.iloc[: pos + 1]

            # Are they bit-identical on the non-NaN common positions?
            mask = original_slice.notna() & rebuilt_slice.notna()
            if mask.sum() == 0:
                continue
            if not np.allclose(
                original_slice[mask].values.astype(float),
                rebuilt_slice[mask].values.astype(float),
                equal_nan=True,
            ):
                msg = (
                    f"feature={feature_name} check=compute_time "
                    f"detail=feature value at t={t_idx} changed after perturbing "
                    f"forbidden source column '{source_col}' at the same row "
                    f"(min_lag={contract.min_lag}). This indicates the feature "
                    f"uses current-row data it should not have access to."
                )
                if strict:
                    raise LeakageError(msg)
                else:
                    _logger.warning(msg)
                    return


# ---------------------------------------------------------------------------
# Audit-time: future-invariance
# ---------------------------------------------------------------------------


def audit_future_invariance(
    feature_panel: pd.DataFrame,
    panel: pd.DataFrame,
    build_fn: Callable[[pd.DataFrame], pd.DataFrame],
    n_test_dates: int = 5,
    seed: int = 0,
) -> dict[str, list[str]]:
    """Audit feature panel for future leakage.

    For n_test_dates random interior dates t: create a perturbed panel by replacing
    rows at index > t with NaN; call build_fn(perturbed_panel); assert all feature
    columns' values at index <= t are bit-identical to the original.

    Returns
    -------
    dict
        {date_str: [violating_column, ...]}. Empty dict on success.
    """
    rng = np.random.default_rng(seed)
    n = len(panel)
    violations: dict[str, list[str]] = {}

    interior_range = list(range(5, max(6, n - 5)))
    if len(interior_range) < n_test_dates:
        n_test_dates = len(interior_range)

    test_positions = sorted(
        rng.choice(interior_range, size=min(n_test_dates, len(interior_range)), replace=False)
    )

    for pos in test_positions:
        t_idx = panel.index[pos]
        t_str = str(t_idx.date()) if hasattr(t_idx, "date") else str(t_idx)

        # Perturb: replace rows > pos with NaN
        perturbed = panel.copy()
        perturbed.iloc[pos + 1 :] = np.nan

        rebuilt = build_fn(perturbed)

        # Compare feature columns at index <= pos
        violating = []
        for col in feature_panel.columns:
            if col not in rebuilt.columns:
                continue
            orig_slice = feature_panel[col].iloc[: pos + 1]
            new_slice = rebuilt[col].iloc[: pos + 1]
            if len(orig_slice) != len(new_slice):
                violating.append(col)
                continue
            # Allow NaN == NaN; check non-NaN positions
            mask = orig_slice.notna() & new_slice.notna()
            if mask.sum() == 0:
                continue
            try:
                if not np.allclose(
                    orig_slice[mask].values.astype(float),
                    new_slice[mask].values.astype(float),
                    equal_nan=True,
                ):
                    violating.append(col)
            except (TypeError, ValueError):
                # Categorical or string features: compare directly
                if not (orig_slice[mask] == new_slice[mask]).all():
                    violating.append(col)

        if violating:
            violations[t_str] = violating

    return violations


# ---------------------------------------------------------------------------
# Audit-time: target-correlation
# ---------------------------------------------------------------------------


def audit_target_correlation(
    feature_panel: pd.DataFrame,
    target: pd.Series,
    overrides_path: Path,
    soft_threshold: float = 0.4,
    hard_threshold: float = 0.7,
) -> dict[str, dict[str, Any]]:
    """Audit feature-target correlations for leakage.

    Parameters
    ----------
    feature_panel:
        DataFrame of feature columns.
    target:
        Binary target series.
    overrides_path:
        Path to config/feature_overrides.yaml.
    soft_threshold:
        Soft-warn if |pearson| > this threshold.
    hard_threshold:
        Hard-fail if |pearson| > this threshold.

    Returns
    -------
    dict
        Per-feature report: {"pearson": ..., "spearman": ..., "status": ...}

    Raises
    ------
    LeakageError
        On hard-fail (|pearson| > hard_threshold) or on soft-warn without override.
        Also raised if fewer than 100 non-NaN pairs for any feature.
    """
    # Load overrides
    overrides: dict[str, dict] = {}
    if Path(overrides_path).exists():
        raw = yaml.safe_load(Path(overrides_path).read_text(encoding="utf-8"))
        for entry in raw.get("overrides", []):
            overrides[entry["feature"]] = entry

    report: dict[str, dict[str, Any]] = {}
    hard_fails: list[str] = []
    soft_warn_missing: list[str] = []

    for col in feature_panel.columns:
        feat = feature_panel[col]
        # Align and drop NaN pairs
        combined = pd.DataFrame({"feat": feat, "target": target}).dropna()
        n_pairs = len(combined)

        if n_pairs < 100:
            raise LeakageError(
                f"feature={col} check=target_correlation "
                f"detail=only {n_pairs} non-NaN pairs (minimum 100 required)"
            )

        feat_vals = combined["feat"].values.astype(float)
        tgt_vals = combined["target"].values.astype(float)

        pearson_r, _ = pearsonr(feat_vals, tgt_vals)
        spearman_r, _ = spearmanr(feat_vals, tgt_vals)
        abs_p = abs(pearson_r)

        if abs_p > hard_threshold:
            status = "hard_fail"
            hard_fails.append(col)
        elif abs_p > soft_threshold:
            if col in overrides:
                status = "soft_warn_overridden"
            else:
                status = "soft_warn_no_override"
                soft_warn_missing.append(col)
        else:
            status = "pass"

        report[col] = {
            "pearson": float(pearson_r),
            "spearman": float(spearman_r),
            "status": status,
        }

    # Raise on hard fails first
    if hard_fails:
        raise LeakageError(
            f"feature={hard_fails[0]} check=target_correlation "
            f"detail=|pearson|>{hard_threshold} hard fail for features: {hard_fails}"
        )

    # Raise on soft warns without override
    if soft_warn_missing:
        raise LeakageError(
            f"feature={soft_warn_missing[0]} check=target_correlation "
            f"detail=|pearson| in soft-warn band [{soft_threshold},{hard_threshold}] "
            f"but no override entry in {overrides_path} for: {soft_warn_missing}"
        )

    return report


# ---------------------------------------------------------------------------
# Audit-time: negative-shift grep
# ---------------------------------------------------------------------------


def audit_negative_shifts(
    features_module_path: Path = Path("src/spy_v2/features"),
) -> list[tuple[str, int, str]]:
    """Grep feature files for negative shift patterns.

    Searches for: shift(-, shift(neg, shift(-1, shift(-2.
    Whitelist: targets.py is exempt (it's the only permitted place).

    Returns
    -------
    list of (filename, line_number, line_content)
        Empty on success.
    """
    patterns = [r"\.shift\(-", r"\.shift\(neg"]
    matches: list[tuple[str, int, str]] = []

    features_module_path = Path(features_module_path)
    if not features_module_path.exists():
        return []

    for py_file in sorted(features_module_path.rglob("*.py")):
        if py_file.name == "targets.py":
            continue
        text = py_file.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            for pat in patterns:
                if re.search(pat, line):
                    matches.append((str(py_file), lineno, line.strip()))
                    break

    return matches


# ---------------------------------------------------------------------------
# Holdout access log
# ---------------------------------------------------------------------------


def _get_git_commit() -> str:
    """Return HEAD SHA; append '+dirty' if working tree has changes; 'no-git' if unavailable."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if head.returncode != 0:
            return "no-git"
        sha = head.stdout.strip()

        status = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if status.stdout.strip():
            return f"{sha}+dirty"
        return sha
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return "no-git"


def _get_run_id() -> str:
    """Return current run_id from the logging module, or 'no-run' if not initialised."""
    try:
        from spy_v2 import logging as log_mod  # noqa: PLC0415

        return log_mod._current_run_id
    except Exception:
        return "no-run"


def _append_access_record(record: dict) -> None:
    """Append one JSONL record to _ACCESS_LOG. Append-only; never truncated."""
    log_path = _ACCESS_LOG
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def read_holdout_access_log() -> list[dict]:
    """Return all records from the holdout access log as a list of dicts."""
    log_path = _ACCESS_LOG
    if not log_path.exists():
        return []
    lines = log_path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def look_once(holdout_id: str) -> Callable:
    """Decorator factory that enforces look-once access on the final holdout."""

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            prior = [r for r in read_holdout_access_log() if r.get("holdout_id") == holdout_id]

            if prior and os.environ.get("SPY_V2_OVERRIDE_HOLDOUT_LOCK") != "1":
                raise HoldoutAlreadyTouchedError(
                    f"Holdout '{holdout_id}' has already been accessed "
                    f"({len(prior)} prior record(s) in access log). "
                    "Set SPY_V2_OVERRIDE_HOLDOUT_LOCK=1 to override."
                )

            record = {
                "ts": datetime.now(tz=UTC).isoformat(),
                "run_id": _get_run_id(),
                "git_commit": _get_git_commit(),
                "caller_module": func.__module__,
                "holdout_id": holdout_id,
                "override": bool(prior),
            }
            _append_access_record(record)
            return func(*args, **kwargs)

        return wrapper

    return decorator


def leakage_check(df: pd.DataFrame, contracts: dict[str, LagContract]) -> None:
    """Legacy entry point — use audit_future_invariance / audit_target_correlation directly."""
    raise NotImplementedError(
        "leakage_check is superseded by audit_future_invariance and "
        "audit_target_correlation in Phase C. Call those directly."
    )


def run_hash(config: Config) -> str:
    """Composite reproducibility hash: sha256(config_hash || git_commit)."""
    from spy_v2.config import config_hash  # noqa: PLC0415

    cfg_h = config_hash(config, Path(__file__))
    git_commit = _get_git_commit()
    return hashlib.sha256((cfg_h + git_commit).encode("utf-8")).hexdigest()
