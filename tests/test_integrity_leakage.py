"""Tests for C2: leakage harness body."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.integrity import (  # noqa: E402
    LagContract,
    LeakageError,
    audit_future_invariance,
    audit_negative_shifts,
    audit_target_correlation,
    get_registered_contracts,
    register_contract,
    validate_compute_time,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_panel(n: int = 100, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-02", periods=n, freq="B")
    spy_close = 300.0 * np.cumprod(1 + rng.normal(0, 0.01, n))
    sent_avg = rng.normal(0, 0.1, n)
    return pd.DataFrame({"spy_close": spy_close, "sent_avg": sent_avg}, index=dates)


def _clean_registry():
    """Remove any test contracts from the registry (avoids cross-test pollution)."""
    from spy_v2.integrity import _CONTRACT_REGISTRY  # noqa: PLC2701

    for key in list(_CONTRACT_REGISTRY.keys()):
        if key.startswith("_test_"):
            del _CONTRACT_REGISTRY[key]


# ---------------------------------------------------------------------------
# AC: LagContract registration — duplicate raises
# ---------------------------------------------------------------------------


def test_register_contract_duplicate_raises():
    _clean_registry()
    c = LagContract(
        feature="_test_dup",
        min_lag=1,
        source_columns=["spy_close"],
        description="test",
    )
    register_contract(c)
    with pytest.raises(ValueError, match="_test_dup"):
        register_contract(c)
    _clean_registry()


# ---------------------------------------------------------------------------
# AC: get_registered_contracts is pure read
# ---------------------------------------------------------------------------


def test_get_registered_contracts_returns_dict():
    result = get_registered_contracts()
    assert isinstance(result, dict)


# ---------------------------------------------------------------------------
# AC: validate_compute_time is no-op for min_lag=0
# ---------------------------------------------------------------------------


def test_validate_compute_time_noop_for_min_lag_zero():
    _clean_registry()
    c = LagContract(
        feature="_test_lag0",
        min_lag=0,
        source_columns=["spy_close"],
        description="test",
    )
    register_contract(c)
    panel = _make_panel()
    # Build a deliberately "leaky" feature (uses current row) — no error for lag=0
    feature_series = panel["spy_close"]  # exact mirror — would be leaky with lag=1
    # Should not raise
    validate_compute_time("_test_lag0", feature_series, panel)
    _clean_registry()


# ---------------------------------------------------------------------------
# AC: validate_compute_time detects leaky min_lag=1 feature
# ---------------------------------------------------------------------------


def test_validate_compute_time_detects_leaky_feature():
    """A feature that uses panel['sent_avg'][t] (current row) but claims min_lag=1."""
    _clean_registry()
    c = LagContract(
        feature="_test_leaky",
        min_lag=1,
        source_columns=["sent_avg"],
        description="deliberately leaky test",
    )
    register_contract(c)
    panel = _make_panel()

    def leaky_build(p: pd.DataFrame) -> pd.Series:
        return p["sent_avg"].copy()

    leaky_feature = leaky_build(panel)
    with pytest.raises(LeakageError, match="_test_leaky"):
        validate_compute_time("_test_leaky", leaky_feature, panel, build_fn=leaky_build)
    _clean_registry()


# ---------------------------------------------------------------------------
# AC: validate_compute_time passes correctly-lagged min_lag=1 feature
# ---------------------------------------------------------------------------


def test_validate_compute_time_passes_correctly_lagged():
    _clean_registry()
    c = LagContract(
        feature="_test_lagged",
        min_lag=1,
        source_columns=["sent_avg"],
        description="correctly lagged",
    )
    register_contract(c)
    panel = _make_panel()

    def lagged_build(p: pd.DataFrame) -> pd.Series:
        return p["sent_avg"].shift(1)

    lagged_feature = lagged_build(panel)
    # Should not raise
    validate_compute_time("_test_lagged", lagged_feature, panel, build_fn=lagged_build)
    _clean_registry()


# ---------------------------------------------------------------------------
# AC: audit_future_invariance — clean function returns empty dict
# ---------------------------------------------------------------------------


def test_audit_future_invariance_clean_function():
    panel = _make_panel(n=60)

    def clean_build(p: pd.DataFrame) -> pd.DataFrame:
        """Only uses current-and-past rows: rolling mean."""
        return pd.DataFrame({"ma10": p["spy_close"].rolling(10).mean()}, index=p.index)

    feature_panel = clean_build(panel)
    result = audit_future_invariance(feature_panel, panel, clean_build, n_test_dates=3, seed=0)
    assert result == {}, f"expected no violations, got {result}"


# ---------------------------------------------------------------------------
# AC: audit_future_invariance detects leaky feature
# ---------------------------------------------------------------------------


def test_audit_future_invariance_detects_leak():
    panel = _make_panel(n=60)

    def leaky_build(p: pd.DataFrame) -> pd.DataFrame:
        """Leaky: uses the full-series mean (depends on future)."""
        return pd.DataFrame({"leak_feat": p["spy_close"] / p["spy_close"].mean()}, index=p.index)

    feature_panel = leaky_build(panel)
    result = audit_future_invariance(feature_panel, panel, leaky_build, n_test_dates=3, seed=0)
    assert len(result) > 0, "leaky function should produce violations"


# ---------------------------------------------------------------------------
# AC: audit_target_correlation hard-fails when feature IS target
# ---------------------------------------------------------------------------


def test_audit_target_correlation_hard_fail():
    n = 200
    rng = np.random.default_rng(1)
    dates = pd.date_range("2020-01-02", periods=n, freq="B")
    target = pd.Series(rng.integers(0, 2, n).astype(float), index=dates)
    # Feature that is identical to target → correlation = 1.0
    feature_panel = pd.DataFrame({"identical_to_target": target.values.copy()}, index=dates)

    overrides_path = Path(REPO_ROOT / "config" / "feature_overrides.yaml")
    with pytest.raises(LeakageError, match="identical_to_target"):
        audit_target_correlation(feature_panel, target, overrides_path)


# ---------------------------------------------------------------------------
# AC: audit_target_correlation soft-warns at 0.5 without override
# ---------------------------------------------------------------------------


def test_audit_target_correlation_soft_warn_no_override():
    n = 300
    rng = np.random.default_rng(2)
    dates = pd.date_range("2020-01-02", periods=n, freq="B")
    target = pd.Series(rng.integers(0, 2, n).astype(float), index=dates)
    # Construct a feature with exactly ~0.5 correlation to target
    noise = rng.normal(0, 1, n)
    correlated = target.values.astype(float) * 3.0 + noise
    feature_panel = pd.DataFrame({"high_corr_feature": correlated}, index=dates)

    with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
        f.write("overrides: []\n")
        tmp_overrides = Path(f.name)

    try:
        with pytest.raises(LeakageError):
            audit_target_correlation(feature_panel, target, tmp_overrides, soft_threshold=0.4)
    finally:
        tmp_overrides.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# AC: audit_target_correlation passes with matching override entry
# ---------------------------------------------------------------------------


def test_audit_target_correlation_soft_warn_with_override():
    n = 300
    rng = np.random.default_rng(99)
    dates = pd.date_range("2020-01-02", periods=n, freq="B")
    target = pd.Series(rng.integers(0, 2, n).astype(float), index=dates)
    # Build feature with correlation between 0.4 and 0.7
    noise = rng.normal(0, 2, n)
    corr_feat = target.values.astype(float) * 1.5 + noise
    feature_panel = pd.DataFrame({"soft_warn_feat": corr_feat}, index=dates)

    # Check if it actually falls in soft-warn band
    from scipy.stats import pearsonr

    r, _ = pearsonr(corr_feat, target.values)
    if abs(r) <= 0.4 or abs(r) > 0.7:
        pytest.skip(f"Correlation {r:.3f} not in soft-warn band; skipping override test")

    override_yaml = f"""
overrides:
  - feature: soft_warn_feat
    correlation_observed: {abs(r):.4f}
    correlation_threshold: 0.4
    justification: "Test justification for soft_warn_feat"
    approved_by: Test Reviewer
    approved_on: "2026-01-01"
"""
    with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
        f.write(override_yaml)
        tmp_overrides = Path(f.name)

    try:
        result = audit_target_correlation(feature_panel, target, tmp_overrides)
        assert result["soft_warn_feat"]["status"] == "soft_warn_overridden"
    finally:
        tmp_overrides.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# AC: audit_target_correlation returns full report dict with Spearman
# ---------------------------------------------------------------------------


def test_audit_target_correlation_returns_full_report():
    n = 200
    rng = np.random.default_rng(3)
    dates = pd.date_range("2020-01-02", periods=n, freq="B")
    target = pd.Series(rng.integers(0, 2, n).astype(float), index=dates)
    feature = pd.Series(rng.normal(0, 1, n), index=dates)
    feature_panel = pd.DataFrame({"safe_feature": feature}, index=dates)

    with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
        f.write("overrides: []\n")
        tmp_overrides = Path(f.name)

    try:
        result = audit_target_correlation(feature_panel, target, tmp_overrides)
        assert "safe_feature" in result
        r = result["safe_feature"]
        assert "pearson" in r
        assert "spearman" in r
        assert "status" in r
        assert r["status"] == "pass"
    finally:
        tmp_overrides.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# AC: audit_target_correlation raises if fewer than 100 non-NaN pairs
# ---------------------------------------------------------------------------


def test_audit_target_correlation_raises_on_insufficient_pairs():
    n = 50  # less than 100
    rng = np.random.default_rng(4)
    dates = pd.date_range("2020-01-02", periods=n, freq="B")
    target = pd.Series(rng.integers(0, 2, n).astype(float), index=dates)
    feature = pd.Series(rng.normal(0, 1, n), index=dates)
    feature_panel = pd.DataFrame({"small_feature": feature}, index=dates)

    with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
        f.write("overrides: []\n")
        tmp_overrides = Path(f.name)

    try:
        with pytest.raises(LeakageError, match="100"):
            audit_target_correlation(feature_panel, target, tmp_overrides)
    finally:
        tmp_overrides.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# AC: audit_negative_shifts returns matches; empty for clean code
# ---------------------------------------------------------------------------


def test_audit_negative_shifts_returns_matches():
    """Test that a file with shift(- is detected."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmppath = Path(tmpdir)
        bad_file = tmppath / "bad_feature.py"
        bad_file.write_text("x = df.shift(-1)\n", encoding="utf-8")
        matches = audit_negative_shifts(tmppath)
        assert len(matches) == 1
        fname, lineno, content = matches[0]
        assert "bad_feature.py" in fname
        assert lineno == 1
        assert "shift(-1)" in content


def test_audit_negative_shifts_clean_code():
    """Clean features directory returns empty list."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmppath = Path(tmpdir)
        clean_file = tmppath / "clean.py"
        clean_file.write_text("x = df.shift(1)\ny = df.rolling(20).mean()\n", encoding="utf-8")
        matches = audit_negative_shifts(tmppath)
        assert matches == []


# ---------------------------------------------------------------------------
# AC: LeakageError messages include feature name and check type
# ---------------------------------------------------------------------------


def test_leakage_error_message_content():
    err = LeakageError("feature=my_feat check=future_invariance detail=foo")
    assert "my_feat" in str(err)
    assert "future_invariance" in str(err)


# ---------------------------------------------------------------------------
# AC: feature_overrides.yaml contains expected soft-warn entries
# ---------------------------------------------------------------------------


def test_feature_overrides_yaml_has_expected_entries():
    overrides_path = REPO_ROOT / "config" / "feature_overrides.yaml"
    assert overrides_path.exists(), "config/feature_overrides.yaml must exist"
    import yaml

    data = yaml.safe_load(overrides_path.read_text(encoding="utf-8"))
    assert "overrides" in data
    features = {e["feature"] for e in data["overrides"]}
    for expected in ["return_1d", "return_5d", "ema9_above_ma20", "bullish_ma_stack"]:
        assert expected in features, f"Expected override entry for '{expected}' missing"


# ---------------------------------------------------------------------------
# AC: real_panel_slice fixture loads without error
# ---------------------------------------------------------------------------


def test_real_panel_slice_fixture_exists():
    fixture_path = REPO_ROOT / "tests" / "fixtures" / "real_panel_slice.parquet"
    assert fixture_path.exists(), (
        "tests/fixtures/real_panel_slice.parquet missing. "
        "Run: python scripts/_generate_test_fixture.py"
    )
    df = pd.read_parquet(fixture_path)
    assert len(df) > 0
    assert "spy_open" in df.columns or "spy_close" in df.columns
