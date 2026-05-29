#!/usr/bin/env python
"""Phase A verification script.

Usage:
    python scripts/verify_phase.py --task A1
    python scripts/verify_phase.py --phase A

Exit 0 on success; non-zero if any FAIL result.
A6/A7 artifact checks (raw snapshots, clean panel) are WARN when pipeline
hasn't been run — script still exits 0 in a fresh checkout.
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

# ---------------------------------------------------------------------------
# Result tracking
# ---------------------------------------------------------------------------

_results: list[dict] = []
_current_task: str = ""


def _record(
    label: str,
    status: Literal["PASS", "FAIL", "WARN"],
    detail: str = "",
) -> None:
    _results.append(
        {
            "task": _current_task,
            "label": label,
            "status": status,
            "detail": detail,
            "ts": datetime.now(UTC).isoformat(timespec="seconds"),
        }
    )
    icon = {"PASS": "[PASS]", "FAIL": "[FAIL]", "WARN": "[WARN]"}[status]
    line = f"  {icon} {label}"
    if detail:
        line += f": {detail}"
    print(line)


def _fail(label: str, detail: str = "") -> None:
    _record(label, "FAIL", detail)


def _pass(label: str, detail: str = "") -> None:
    _record(label, "PASS", detail)


def _warn(label: str, detail: str = "") -> None:
    _record(label, "WARN", detail)


def _has_failures() -> bool:
    return any(r["status"] == "FAIL" for r in _results)


# ---------------------------------------------------------------------------
# Static checks (shared across multiple tasks)
# ---------------------------------------------------------------------------


def _check_no_yfinance_outside_ingest() -> None:
    """No file outside ingest.py may import yfinance or fredapi."""
    pattern = re.compile(r"^\s*(import|from)\s+(yfinance|fredapi)")
    violations = []
    for py in (REPO_ROOT / "src" / "spy_v2").rglob("*.py"):
        if py.name == "ingest.py":
            continue
        for line in py.read_text(encoding="utf-8").splitlines():
            if pattern.match(line):
                violations.append(f"{py.relative_to(REPO_ROOT)}: {line.strip()}")
    if violations:
        _fail("no-yfinance-outside-ingest", "; ".join(violations))
    else:
        _pass("no-yfinance-outside-ingest")


def _check_no_move_yfinance_ticker() -> None:
    """^MOVE must not be used as a yfinance ticker in source code.

    Skips comment lines (# ...) and lines containing 'forbidden' — those are
    legitimate enforcement/documentation references. Also skips this script.
    """
    _this = Path(__file__).resolve()
    violations = []
    for py in list((REPO_ROOT / "src" / "spy_v2").rglob("*.py")) + list(REPO_ROOT.glob("scripts/*.py")):
        if py.resolve() == _this:
            continue
        for line in py.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if "forbidden" in stripped.lower():
                continue
            if "^MOVE" in stripped:
                violations.append(f"{py.relative_to(REPO_ROOT)}: {stripped[:80]}")
    if violations:
        _fail("no-move-yfinance-ticker", "; ".join(violations))
    else:
        _pass("no-move-yfinance-ticker")


def _check_no_shift_outside_targets() -> None:
    """shift(-n) must not appear outside targets.py."""
    violations = []
    for py in (REPO_ROOT / "src" / "spy_v2").rglob("*.py"):
        if py.name == "targets.py":
            continue
        text = py.read_text(encoding="utf-8")
        if re.search(r"\.shift\s*\(-", text):
            violations.append(str(py.relative_to(REPO_ROOT)))
    if violations:
        _fail("no-shift-minus-outside-targets", "; ".join(violations))
    else:
        _pass("no-shift-minus-outside-targets")


def _check_stubs_raise() -> None:
    """Modules not yet implemented must raise NotImplementedError on import.

    Phase C implemented features and targets; models is implemented in Phase E (E3).
    All previously-stub modules are now implemented — stubs list is empty from Phase E onward.
    """
    stubs: list[str] = []
    for name in stubs:
        try:
            if name in sys.modules:
                del sys.modules[name]
            mod_name = f"spy_v2.{name}"
            if mod_name in sys.modules:
                del sys.modules[mod_name]
            importlib.import_module(mod_name)
            _fail(f"stub-{name}-raises-NotImplementedError", "module did not raise")
        except NotImplementedError:
            _pass(f"stub-{name}-raises-NotImplementedError")
        except Exception as exc:
            _fail(f"stub-{name}-raises-NotImplementedError", f"unexpected: {exc}")


# ---------------------------------------------------------------------------
# Task verifiers
# ---------------------------------------------------------------------------


def verify_a1() -> None:
    global _current_task
    _current_task = "A1"
    print("\n=== Task A1: Repository scaffold and tooling ===")

    # pyproject.toml exists
    if (REPO_ROOT / "pyproject.toml").exists():
        _pass("pyproject.toml-exists")
    else:
        _fail("pyproject.toml-exists")

    # .env.example exists and is committed
    if (REPO_ROOT / ".env.example").exists():
        _pass(".env.example-exists")
    else:
        _fail(".env.example-exists")

    # .pre-commit-config.yaml exists
    if (REPO_ROOT / ".pre-commit-config.yaml").exists():
        _pass(".pre-commit-config.yaml-exists")
    else:
        _fail(".pre-commit-config.yaml-exists")

    # Makefile exists
    if (REPO_ROOT / "Makefile").exists():
        _pass("Makefile-exists")
    else:
        _fail("Makefile-exists")

    # data/results/ exists with gitkeep
    results_dir = REPO_ROOT / "data" / "results"
    if results_dir.exists():
        _pass("data-results-dir-exists")
    else:
        _fail("data-results-dir-exists")

    # reports/.gitkeep exists
    if (REPO_ROOT / "reports" / ".gitkeep").exists():
        _pass("reports-gitkeep-exists")
    else:
        _fail("reports-gitkeep-exists")

    # spy_v2 is importable
    try:
        import spy_v2  # noqa: F401

        _pass("spy_v2-importable")
    except Exception as exc:
        _fail("spy_v2-importable", str(exc))

    # Stub modules raise NotImplementedError
    _check_stubs_raise()

    # Python version
    major, minor = sys.version_info[:2]
    if (major, minor) == (3, 11):
        _pass(f"python-version-3.11 (actual {major}.{minor})")
    else:
        _warn("python-version-3.11", f"expected 3.11, got {major}.{minor}")


def verify_a2() -> None:
    global _current_task
    _current_task = "A2"
    print("\n=== Task A2: Config system ===")

    config_dir = REPO_ROOT / "config"

    # Required YAML files
    for fname in ("data.yaml", "splits.yaml", "costs.yaml"):
        if (config_dir / fname).exists():
            _pass(f"config-{fname}-exists")
        else:
            _fail(f"config-{fname}-exists")

    # Config loads without errors
    try:
        from spy_v2.config import load_config

        cfg = load_config(config_dir)
        _pass("config-loads")
    except Exception as exc:
        _fail("config-loads", str(exc))
        return

    # move sentinel
    if cfg.data.symbols.get("move") == "__manual__":
        _pass("config-move-is-manual-sentinel")
    else:
        _fail("config-move-is-manual-sentinel", f"got: {cfg.data.symbols.get('move')}")

    # holdout boundary ordering
    if cfg.data.window_start < cfg.data.holdout_start <= cfg.data.window_end:
        _pass("config-date-ordering")
    else:
        _fail(
            "config-date-ordering",
            f"window_start={cfg.data.window_start}, holdout_start={cfg.data.holdout_start}, "
            f"window_end={cfg.data.window_end}",
        )

    # config_hash determinism (two calls in same process)
    try:
        from spy_v2.config import config_hash

        data_module = REPO_ROOT / "src" / "spy_v2" / "data.py"
        h1 = config_hash(cfg, data_module)
        h2 = config_hash(cfg, data_module)
        if h1 == h2:
            _pass("config-hash-deterministic")
        else:
            _fail("config-hash-deterministic", f"h1={h1}, h2={h2}")
        if "dirty" in h1:
            _warn("config-hash-dirty", "module has uncommitted changes; hash includes 'dirty'")
    except Exception as exc:
        _fail("config-hash-deterministic", str(exc))

    # test suite
    _run_pytest("tests/test_config.py", min_passed=8, label="test-config")


def verify_a3() -> None:
    global _current_task
    _current_task = "A3"
    print("\n=== Task A3: Logging system ===")

    # logging module importable
    try:
        from spy_v2.logging import finalize_run, get_logger, init_run  # noqa: F401

        _pass("logging-importable")
    except Exception as exc:
        _fail("logging-importable", str(exc))
        return

    # test suite
    _run_pytest("tests/test_logging.py", min_passed=5, label="test-logging")


def verify_a4() -> None:
    global _current_task
    _current_task = "A4"
    print("\n=== Task A4: Integrity module ===")

    # Imports
    try:
        from spy_v2.integrity import (
            HoldoutAlreadyTouchedError,  # noqa: F401
            LagContract,  # noqa: F401
            leakage_check,
            look_once,  # noqa: F401
            read_holdout_access_log,  # noqa: F401
            run_hash,  # noqa: F401
        )

        _pass("integrity-imports-ok")
    except Exception as exc:
        _fail("integrity-imports-ok", str(exc))
        return

    # leakage_check raises NotImplementedError with Phase C message
    try:
        leakage_check(None, {})  # type: ignore[arg-type]
        _fail("leakage-check-raises-NotImplementedError")
    except NotImplementedError as exc:
        if "Phase C" in str(exc) or "phase c" in str(exc).lower():
            _pass("leakage-check-raises-NotImplementedError")
        else:
            _warn(
                "leakage-check-raises-NotImplementedError",
                f"raises but message lacks Phase-C reference: {exc}",
            )
    except Exception as exc:
        _fail("leakage-check-raises-NotImplementedError", f"unexpected: {exc}")

    # look_once wrapper is introspectable
    try:
        from spy_v2.data import load_final_holdout_panel

        if hasattr(load_final_holdout_panel, "__wrapped__"):
            _pass("load-final-holdout-panel-has-look-once")
        else:
            _fail("load-final-holdout-panel-has-look-once", "__wrapped__ attribute missing")
    except Exception as exc:
        _fail("load-final-holdout-panel-has-look-once", str(exc))

    # Access log untouched for final_holdout_panel
    _check_holdout_log_empty()

    # test suite
    _run_pytest("tests/test_integrity.py", min_passed=7, label="test-integrity")


def verify_a5() -> None:
    global _current_task
    _current_task = "A5"
    print("\n=== Task A5: Walk-forward splits module ===")

    # imports
    try:
        from spy_v2.config import load_config
        from spy_v2.splits import Fold, generate_walk_forward_folds  # noqa: F401

        _pass("splits-imports-ok")
    except Exception as exc:
        _fail("splits-imports-ok", str(exc))
        return

    # fold count for locked config
    try:
        cfg = load_config(REPO_ROOT / "config")
        folds = generate_walk_forward_folds(cfg.splits, cfg.data.window_start, cfg.data.holdout_start)
        n = len(folds)
        if 12 <= n <= 24:
            _pass(f"fold-count-12-to-24 (got {n})")
        else:
            _fail("fold-count-12-to-24", f"got {n} folds")

        # No fold crosses holdout boundary
        import pandas as pd

        holdout_ts = pd.Timestamp(cfg.data.holdout_start)
        bad = [f for f in folds if pd.Timestamp(f.test_end) >= holdout_ts]
        if bad:
            _fail("no-fold-crosses-holdout", f"{len(bad)} fold(s) cross holdout boundary")
        else:
            _pass("no-fold-crosses-holdout")

        # Non-overlapping test ranges
        for i in range(1, len(folds)):
            prev_end = pd.Timestamp(folds[i - 1].test_end)
            cur_start = pd.Timestamp(folds[i].test_start)
            if cur_start <= prev_end:
                _fail("folds-non-overlapping", f"fold {i} overlaps fold {i - 1}")
                break
        else:
            _pass("folds-non-overlapping")
    except Exception as exc:
        _fail("folds-generated-ok", str(exc))

    # build_splits.py exists
    if (REPO_ROOT / "scripts" / "build_splits.py").exists():
        _pass("build-splits-script-exists")
    else:
        _fail("build-splits-script-exists")

    # test suite
    _run_pytest("tests/test_splits.py", min_passed=8, label="test-splits")


def verify_a6() -> None:
    global _current_task
    _current_task = "A6"
    print("\n=== Task A6: Raw ingestion ===")

    # Static checks
    _check_no_yfinance_outside_ingest()
    _check_no_move_yfinance_ticker()

    # ingest.py importable
    try:
        from spy_v2.ingest import fetch_fred, fetch_yfinance, load_raw, snapshot_raw  # noqa: F401

        _pass("ingest-imports-ok")
    except Exception as exc:
        _fail("ingest-imports-ok", str(exc))

    # Manual data files (WARN if missing — pipeline may not have been run)
    manual_dir = REPO_ROOT / "data" / "raw" / "manual"
    if (manual_dir / "move.parquet").exists():
        _pass("move-index-parquet-exists")
    else:
        _warn(
            "move-index-parquet-exists",
            "run: python scripts/_migrate_move_from_v1.py --placeholder",
        )

    if (manual_dir / "MOVE_provenance.md").exists():
        _pass("MOVE-provenance-md-exists")
    else:
        _warn("MOVE-provenance-md-exists", "missing data/raw/manual/MOVE_provenance.md")

    # MOVE provenance TBD flag
    prov_path = manual_dir / "MOVE_provenance.md"
    if prov_path.exists():
        prov = prov_path.read_text(encoding="utf-8")
        if "TBD" in prov or "PLACEHOLDER" in prov:
            _warn(
                "move-provenance-confirmed",
                "MOVE_provenance.md still contains 'TBD' or 'PLACEHOLDER'",
            )
        else:
            _pass("move-provenance-confirmed")

    # yfinance manifests (WARN if missing)
    yf_dir = REPO_ROOT / "data" / "raw" / "yfinance"
    for sym in ("SPY", "^VIX", "USO", "TLT"):
        manifest = yf_dir / sym / "manifest.json"
        if manifest.exists():
            _pass(f"yfinance-manifest-{sym}")
        else:
            _warn(f"yfinance-manifest-{sym}", "run: python scripts/ingest_raw.py")

    # FRED manifest (WARN if missing)
    fred_manifest = REPO_ROOT / "data" / "raw" / "fred" / "DGS10" / "manifest.json"
    if fred_manifest.exists():
        _pass("fred-manifest-DGS10")
    else:
        _warn("fred-manifest-DGS10", "run: python scripts/ingest_raw.py")

    # ingest_raw.py script exists
    if (REPO_ROOT / "scripts" / "ingest_raw.py").exists():
        _pass("ingest-raw-script-exists")
    else:
        _fail("ingest-raw-script-exists")

    # _migrate_move_from_v1.py exists
    if (REPO_ROOT / "scripts" / "_migrate_move_from_v1.py").exists():
        _pass("migrate-move-script-exists")
    else:
        _fail("migrate-move-script-exists")

    # test suite
    _run_pytest("tests/test_ingest.py", min_passed=10, label="test-ingest")


def verify_a7() -> None:
    global _current_task
    _current_task = "A7"
    print("\n=== Task A7: Data cleaning ===")

    # Imports
    try:
        from spy_v2.data import (
            build_clean_panel,  # noqa: F401
            load_clean_panel,  # noqa: F401
            load_final_holdout_panel,
            write_clean_panel,  # noqa: F401
        )

        _pass("data-imports-ok")
    except Exception as exc:
        _fail("data-imports-ok", str(exc))
        return

    # look_once on holdout loader
    from spy_v2.data import load_final_holdout_panel

    if hasattr(load_final_holdout_panel, "__wrapped__"):
        _pass("load-final-holdout-panel-has-look-once")
    else:
        _fail("load-final-holdout-panel-has-look-once", "__wrapped__ attribute missing")

    # Holdout access log empty for final_holdout_panel
    _check_holdout_log_empty()

    # build_clean.py script exists
    if (REPO_ROOT / "scripts" / "build_clean.py").exists():
        _pass("build-clean-script-exists")
    else:
        _fail("build-clean-script-exists")

    # Clean panel artifact (WARN if not run yet)
    clean_dir = REPO_ROOT / "data" / "clean"
    panels = list(clean_dir.glob("panel_*.parquet")) if clean_dir.exists() else []
    if panels:
        _pass(f"clean-panel-parquet-exists ({panels[0].name})")
        # Check sidecar JSON
        for p in panels:
            sidecar = p.with_suffix(".json")
            if sidecar.exists():
                try:
                    meta = json.loads(sidecar.read_text(encoding="utf-8"))
                    for field in ("row_count", "first_date", "last_date", "missing_pre_fill"):
                        if field not in meta:
                            _fail(f"sidecar-json-field-{field}", f"missing in {sidecar.name}")
                            break
                    else:
                        _pass(f"sidecar-json-valid ({sidecar.name})")
                except Exception as exc:
                    _fail("sidecar-json-valid", str(exc))
            else:
                _warn("sidecar-json-exists", "run: python scripts/build_clean.py")
    else:
        _warn("clean-panel-parquet-exists", "run: python scripts/build_clean.py")

    # test suite
    _run_pytest("tests/test_data.py", min_passed=12, label="test-data")


def verify_a8() -> None:
    global _current_task
    _current_task = "A8"
    print("\n=== Task A8: Phase A verification script ===")

    # verify_phase.py is the script being run — existence is self-evident
    _pass("verify-phase-script-exists")

    # Script does not import yfinance or fredapi
    script_text = Path(__file__).read_text(encoding="utf-8")
    if re.search(r"^\s*(import|from)\s+(yfinance|fredapi)", script_text, re.MULTILINE):
        _fail("verify-script-no-yfinance-fredapi")
    else:
        _pass("verify-script-no-yfinance-fredapi")

    # Holdout untouched after this run
    _check_holdout_log_empty()


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _check_holdout_log_empty() -> None:
    access_log = REPO_ROOT / "data" / "results" / "holdout_access.log"
    if not access_log.exists():
        _pass("holdout-access-log-empty-for-final-holdout")
        return
    text = access_log.read_text(encoding="utf-8").strip()
    if not text:
        _pass("holdout-access-log-empty-for-final-holdout")
        return
    records = [json.loads(line) for line in text.splitlines() if line.strip()]
    holdout_records = [r for r in records if r.get("holdout_id") == "final_holdout_panel"]
    if holdout_records:
        _fail(
            "holdout-access-log-empty-for-final-holdout",
            f"{len(holdout_records)} access record(s) found — holdout was accessed",
        )
    else:
        _pass("holdout-access-log-empty-for-final-holdout")


def _run_pytest(test_path: str, min_passed: int, label: str) -> None:
    """Run pytest on test_path; PASS if exit 0 and ≥ min_passed tests collected."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", test_path, "--tb=no", "-q"],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    if result.returncode == 0:
        # Parse passed count from summary line
        m = re.search(r"(\d+) passed", result.stdout)
        passed = int(m.group(1)) if m else 0
        if passed >= min_passed:
            _pass(f"{label} ({passed} passed >= {min_passed})")
        else:
            _fail(f"{label}", f"only {passed} passed (need >= {min_passed})")
    else:
        # Summarise failures
        lines = [ln for ln in result.stdout.splitlines() if "FAILED" in ln or "ERROR" in ln]
        summary = "; ".join(lines[:3]) or result.stdout[-200:]
        _fail(f"{label}", summary)


# ---------------------------------------------------------------------------
# Phase B report helpers
# ---------------------------------------------------------------------------


def _add_phase_b_sections(lines: list) -> None:
    """Append Phase B specific quantitative snapshot to report lines."""
    results_dir = REPO_ROOT / "data" / "results"
    artifact_dirs = sorted(results_dir.glob("null_benchmarks_*/"))
    if not artifact_dirs:
        lines += [
            "## Phase B Quantitative Snapshot",
            "",
            "*Run `run_null_benchmarks.py` first.*",
            "",
        ]
        return

    art_dir = artifact_dirs[-1]
    lines += [f"## Phase B Quantitative Snapshot ({art_dir.name})", ""]

    try:
        from spy_v2.evaluation import StrategyComparison

        comp = StrategyComparison.from_json(art_dir / "comparison.json")
        bm = comp.benchmark_metrics
        lines += [
            "### Benchmark: vol-targeted BH",
            f"- Sharpe: {bm.sharpe:.3f}",
            f"- Ann. Return: {bm.ann_return:.2%}",
            f"- Ann. Vol: {bm.ann_vol:.2%}",
            f"- Max DD: {bm.max_drawdown:.2%}",
            f"- Ann. Turnover: {bm.ann_turnover:.2f}",
            "",
            "### Challengers",
        ]
        for ch in comp.challengers:
            mp = ch.metrics
            pd_val, lo, hi, p = ch.sharpe_difference_ci
            lines += [
                f"**{ch.label}**",
                f"- Sharpe: {mp.sharpe:.3f}",
                f"- Sharpe diff: {pd_val:.3f} (CI [{lo:.3f}, {hi:.3f}], p={p:.3f})",
                f"- Ann. Turnover: {mp.ann_turnover:.2f}",
                "",
            ]
        _, bm_lo, bm_hi = comp.benchmark_sharpe_ci
        lines += [
            f"### Benchmark Sharpe CI: [{bm_lo:.3f}, {bm_hi:.3f}]",
            "",
        ]
    except Exception as exc:
        lines += [f"*Error loading comparison: {exc}*", ""]

    # Dependency versions
    lines += ["## Dependency Versions (Phase B)", ""]
    for pkg in ("matplotlib", "scikit-learn", "numpy", "pandas"):
        try:
            mod = importlib.import_module(pkg.replace("-", "_"))
            ver = getattr(mod, "__version__", "unknown")
        except Exception:
            ver = "not installed"
        lines.append(f"- `{pkg}`: {ver}")
    lines.append("")


# ---------------------------------------------------------------------------
# Phase C report helper
# ---------------------------------------------------------------------------


def _add_phase_c_sections(lines: list) -> None:
    """Append Phase C quantitative snapshot and manual review questions."""
    import yaml

    lines += ["## Phase C Quantitative Snapshot", ""]

    # LagContract registry summary
    try:
        import spy_v2.features  # noqa: F401 — triggers all submodule contract registrations
        from spy_v2.integrity import get_registered_contracts

        contracts = get_registered_contracts()
        non_sent = [n for n in contracts if not n.startswith("sent_")]
        sent = [n for n in contracts if n.startswith("sent_")]
        lines += [
            f"- Non-sentiment contracts registered: {len(non_sent)}",
            f"- Sentiment reservation contracts: {len(sent)}",
            f"- Total contracts: {len(contracts)}",
            "",
        ]
    except Exception as exc:
        lines += [f"*Error reading registry: {exc}*", ""]

    # regimes.yaml peak
    regimes_yaml = REPO_ROOT / "config" / "regimes.yaml"
    if regimes_yaml.exists():
        try:
            data = yaml.safe_load(regimes_yaml.read_text(encoding="utf-8"))
            peak = data["crisis_regime"]["pre_window_peak_lookup"]
            lines += [
                "### Crisis Regime Config",
                f"- pre_window_peak value: {peak.get('value')}",
                f"- lookup_date: {peak.get('lookup_date')}",
                "",
            ]
        except Exception as exc:
            lines += [f"*Error reading regimes.yaml: {exc}*", ""]

    # Feature overrides summary
    overrides_path = REPO_ROOT / "config" / "feature_overrides.yaml"
    if overrides_path.exists():
        try:
            data = yaml.safe_load(overrides_path.read_text(encoding="utf-8"))
            entries = data.get("overrides", [])
            lines += [
                "### Feature Overrides",
                f"- Entries in config/feature_overrides.yaml: {len(entries)}",
            ]
            for e in entries:
                lines.append(f"  - `{e.get('feature')}` (approved by: {e.get('approved_by')})")
            lines.append("")
        except Exception as exc:
            lines += [f"*Error reading feature_overrides.yaml: {exc}*", ""]

    # Feature panel snapshot (if built)
    clean_dir = REPO_ROOT / "data" / "clean"
    jsons = sorted(clean_dir.glob("panel_*.json")) if clean_dir.exists() else []
    if jsons:
        try:
            meta = json.loads(max(jsons, key=lambda p: p.stat().st_mtime).read_text())
            config_hash = meta.get("config_hash", "")
            feat_meta_path = REPO_ROOT / "data" / "features" / f"features_{config_hash}.meta.json"
            if feat_meta_path.exists():
                feat_meta = json.loads(feat_meta_path.read_text(encoding="utf-8"))
                lines += [
                    "### Feature Panel",
                    f"- Rows: {feat_meta.get('row_count')}",
                    f"- Features (excl. target): {feat_meta.get('feature_count')}",
                    f"- Date range: {feat_meta.get('date_start')} to {feat_meta.get('date_end')}",
                    "",
                ]
            else:
                lines += [
                    "*Feature panel not built yet — run `python scripts/build_features.py`*",
                    "",
                ]
        except Exception as exc:
            lines += [f"*Error reading feature panel metadata: {exc}*", ""]

    # Dependency versions
    lines += ["## Dependency Versions (Phase C)", ""]
    for pkg in ("pandas", "numpy", "scikit-learn", "pyarrow", "pydantic", "lightgbm"):
        try:
            mod = importlib.import_module(pkg.replace("-", "_"))
            ver = getattr(mod, "__version__", "unknown")
        except Exception:
            ver = "not installed"
        lines.append(f"- `{pkg}`: {ver}")
    lines.append("")

    lines += [
        "## Manual Review Questions (Phase C)",
        "",
        "1. **Crisis algorithm validation:** Did the crisis algorithm produce exactly one episode "
        "in the trainable window? Does the start date match the COVID drawdown (early 2020)?",
        "",
        "2. **Target-correlation flags:** Were any features in the 0.4–0.7 soft-warn band "
        "beyond the pre-registered list (return_1d, return_5d, ema9_above_ma20, bullish_ma_stack, "
        "possibly ema9_ma20_x_vix)? If so, are the override justifications defensible?",
        "",
        "3. **Hard-correlation failures:** Were any features at >0.7 Pearson with target? "
        "(Target: 0. If non-zero, the feature is leaky — fix or remove.)",
        "",
        "4. **Feature count:** Non-sentiment feature count should be 35–55. Is it in range?",
        "",
        "5. **Compute budget:** Did `build_features.py` complete in under 30 seconds?",
        "",
        "6. **Phase A/B integrity:** Were any Phase A or Phase B modules modified during Phase C "
        "(other than the _placeholder_regimes deletion in evaluation.py)?",
        "",
        "7. **Override justifications:** For every entry in config/feature_overrides.yaml, "
        "are `approved_by` and `approved_on` populated by a real human?",
        "",
        "8. **Sentiment reservations:** All 17 sentiment contract reservations in registry?",
        "",
        "9. **Negative-shift grep:** Does `audit_negative_shifts` return empty for features/?",
        "",
        "10. **Determinism:** Two builds of the feature panel produce bit-identical parquet?",
        "",
    ]


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------


def _generate_report(phase: str) -> None:
    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)
    report_path = reports_dir / f"phase_{phase.lower()}_report.md"

    now = datetime.now(UTC).isoformat(timespec="seconds")

    lines = [
        f"# Phase {phase} Verification Report",
        "",
        f"**Generated:** {now}",
        f"**Python:** {sys.version}",
        "",
    ]

    # Dependency versions
    lines += ["## Key Dependency Versions", ""]
    for pkg in ("pandas", "numpy", "pyarrow", "pydantic", "pandas_market_calendars"):
        try:
            mod = importlib.import_module(pkg.replace("-", "_"))
            ver = getattr(mod, "__version__", "unknown")
        except Exception:
            ver = "not installed"
        lines.append(f"- `{pkg}`: {ver}")
    lines.append("")

    # Results table
    lines += ["## Check Results", ""]
    lines += ["| Task | Label | Status | Detail |", "|------|-------|--------|--------|"]
    for r in _results:
        detail = r["detail"].replace("|", "\\|")
        lines.append(f"| {r['task']} | {r['label']} | {r['status']} | {detail} |")
    lines.append("")

    # Summary
    passed = sum(1 for r in _results if r["status"] == "PASS")
    failed = sum(1 for r in _results if r["status"] == "FAIL")
    warned = sum(1 for r in _results if r["status"] == "WARN")
    lines += [
        "## Summary",
        "",
        f"- PASS: {passed}",
        f"- WARN: {warned}",
        f"- FAIL: {failed}",
        "",
    ]

    # Data summary (if clean panel exists)
    clean_dir = REPO_ROOT / "data" / "clean"
    panels = list(clean_dir.glob("panel_*.json")) if clean_dir.exists() else []
    if panels:
        lines += ["## Data Summary", ""]
        for sj in panels:
            try:
                meta = json.loads(sj.read_text(encoding="utf-8"))
                lines.append(f"**{sj.name}**")
                lines.append(f"- Rows: {meta.get('row_count')}")
                lines.append(f"- Date range: {meta.get('first_date')} to {meta.get('last_date')}")
                lines.append("")
            except Exception:
                pass

    # Split summary (if splits exist)
    splits_dir = REPO_ROOT / "data" / "splits"
    if splits_dir.exists() and list(splits_dir.glob("splits_*.json")):
        lines += ["## Splits Summary", ""]
        for sj in splits_dir.glob("splits_*.json"):
            try:
                meta = json.loads(sj.read_text(encoding="utf-8"))
                n = meta.get("fold_count", "?")
                lines.append(f"- Fold count: {n}")
            except Exception:
                pass
        lines.append("")

    # Integrity summary
    lines += ["## Integrity Summary", ""]
    access_log = REPO_ROOT / "data" / "results" / "holdout_access.log"
    if access_log.exists() and access_log.read_text(encoding="utf-8").strip():
        lines.append("**holdout_access.log** (non-empty — review required):")
        for line in access_log.read_text(encoding="utf-8").strip().splitlines()[-5:]:
            lines.append(f"    {line}")
    else:
        lines.append("**holdout_access.log**: empty (correct for Phase A)")
    lines.append("")

    audit = REPO_ROOT / "state" / "audit.jsonl"
    if audit.exists():
        tail = audit.read_text(encoding="utf-8").strip().splitlines()[-20:]
        lines.append(f"**audit.jsonl tail** (last {len(tail)} events):")
        lines.append("```")
        lines.extend(tail)
        lines.append("```")
    else:
        lines.append("**audit.jsonl**: not found (run pipeline to populate)")
    lines.append("")

    # Phase-specific sections
    if phase == "B":
        _add_phase_b_sections(lines)
    elif phase == "C":
        _add_phase_c_sections(lines)

    # Manual review questions
    if phase == "A":
        lines += [
            "## Manual Review Questions",
            "",
            "1. **MOVE provenance confirmed with teammates?**",
            "   `MOVE_provenance.md` — has the data source been confirmed? (Replace 'TBD'.)",
            "",
            "2. **Any `yfinance_retroactive_change` events in `state/audit.jsonl`?**",
            "   If yes, has the decision been recorded in the master decision log?",
            "",
            "3. **Split count within 12–24 and consistent with the decision log's" " '~12–18 folds' expectation?**",
            "",
            "4. **Leakage harness skeleton left as `NotImplementedError` (Phase C)?**",
            "   Confirm the docstring references Phase C.",
            "",
            "5. **Any modules dirty in git?**",
            "   Dirty modules invalidate config hash reproducibility at the phase boundary.",
            "",
        ]
    elif phase == "C":
        pass  # already added by _add_phase_c_sections above
    elif phase == "B":
        lines += [
            "## Manual Review Questions (Phase B)",
            "",
            "1. Does vol-targeted BH realized vol land near 0.15?",
            "2. Does vol-targeted BH have meaningfully lower realized vol than unleveraged BH?",
            "3. Does vol-targeted BH beat unleveraged BH on Sharpe over the trainable period?",
            "   If not, explain: cold-start drag, exposure profile, or genuine non-improvement.",
            "4. Is the persistence vs vol-targeted BH Sharpe-diff CI wide enough to overlap 0?",
            "5. Is the cost sensitivity for vol-targeted BH modest at 25 bps?",
            "6. Confirm: turnover-matched random was not exercised in Phase B.",
            "7. Confirm: calibration diagram was not exercised in Phase B.",
            "8. Confirm: regime breakdown is the sentinel placeholder.",
            "9. Confirm: comparison_note is rendered in section 6 of the null benchmarks report.",
            "10. Any modules dirty in git?",
            "",
        ]

    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport written to: {report_path.relative_to(REPO_ROOT)}")


# ---------------------------------------------------------------------------
# Phase runners
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Phase B task verifiers
# ---------------------------------------------------------------------------


def _check_b_stubs_raise() -> None:
    """features, targets, models still raise NotImplementedError."""
    for name in ("features", "targets", "models"):
        try:
            mod_name = f"spy_v2.{name}"
            if mod_name in sys.modules:
                del sys.modules[mod_name]
            importlib.import_module(mod_name)
            _fail(f"stub-{name}-raises-NotImplementedError", "module did not raise")
        except NotImplementedError:
            _pass(f"stub-{name}-raises-NotImplementedError")
        except Exception as exc:
            _fail(f"stub-{name}-raises-NotImplementedError", f"unexpected: {exc}")


def verify_b1() -> None:
    global _current_task
    _current_task = "B1"
    print("\n=== Task B1: Strategy module — weight construction ===")

    try:
        from spy_v2.strategy import signal_to_weight  # noqa: F401

        _pass("signal-to-weight-importable")
    except Exception as exc:
        _fail("signal-to-weight-importable", str(exc))
        return

    # Docstring contains required alignment text
    import inspect

    try:
        from spy_v2.strategy import signal_to_weight

        doc = inspect.getdoc(signal_to_weight) or ""
        if "NO .shift() is applied" in doc:
            _pass("signal-to-weight-docstring-no-shift-clause")
        else:
            _fail("signal-to-weight-docstring-no-shift-clause", "docstring missing required text")
        if "Timestamp alignment" in doc:
            _pass("signal-to-weight-docstring-timestamp-alignment")
        else:
            _fail("signal-to-weight-docstring-timestamp-alignment")
    except Exception as exc:
        _fail("signal-to-weight-docstring-check", str(exc))

    _run_pytest("tests/test_strategy_weights.py", min_passed=12, label="test-strategy-weights")


def verify_b2() -> None:
    global _current_task
    _current_task = "B2"
    print("\n=== Task B2: Strategy module — backtest engine ===")

    try:
        from spy_v2.strategy import BacktestResult, backtest, backtest_from_weights  # noqa: F401

        _pass("backtest-imports-ok")
    except Exception as exc:
        _fail("backtest-imports-ok", str(exc))
        return

    # BacktestResult has to_parquet / from_parquet
    from spy_v2.strategy import BacktestResult

    if hasattr(BacktestResult, "to_parquet") and hasattr(BacktestResult, "from_parquet"):
        _pass("BacktestResult-has-serialization-methods")
    else:
        _fail("BacktestResult-has-serialization-methods")

    _run_pytest("tests/test_strategy_backtest.py", min_passed=16, label="test-strategy-backtest")


def verify_b3() -> None:
    global _current_task
    _current_task = "B3"
    print("\n=== Task B3: Evaluation module ===")

    try:
        from spy_v2.evaluation import (  # noqa: F401
            StrategyComparison,
            brier_score,
            compare_against_benchmark,
            compute_metrics,
            expected_calibration_error,
            isotonic_recalibrate,
            reliability_curve,
        )

        _pass("evaluation-imports-ok")
    except Exception as exc:
        _fail("evaluation-imports-ok", str(exc))
        return

    # StrategyComparison has to_json / from_json
    from spy_v2.evaluation import StrategyComparison

    if hasattr(StrategyComparison, "to_json") and hasattr(StrategyComparison, "from_json"):
        _pass("StrategyComparison-has-serialization-methods")
    else:
        _fail("StrategyComparison-has-serialization-methods")

    # Phase C: _placeholder_regimes must NOT exist in evaluation (deleted per C5)
    try:
        from spy_v2.evaluation import _placeholder_regimes as _pr  # noqa: F401

        _fail(
            "placeholder-regimes-deleted",
            "_placeholder_regimes still exists in evaluation.py — delete it (Phase C C5)",
        )
    except ImportError:
        _pass("placeholder-regimes-deleted")

    _run_pytest("tests/test_evaluation.py", min_passed=30, label="test-evaluation")


def verify_b4() -> None:
    global _current_task
    _current_task = "B4"
    print("\n=== Task B4: Null models ===")

    try:
        from spy_v2.nulls import (  # noqa: F401
            null_buy_and_hold,
            null_persistence,
            null_turnover_matched_random,
            null_vol_targeted_buy_and_hold,
        )

        _pass("nulls-imports-ok")
    except Exception as exc:
        _fail("nulls-imports-ok", str(exc))
        return

    # Docstring check
    import inspect

    from spy_v2.nulls import null_turnover_matched_random

    doc = inspect.getdoc(null_turnover_matched_random) or ""
    if "Phase E consumes it" in doc:
        _pass("null-turnover-matched-random-docstring-phase-e")
    else:
        _fail("null-turnover-matched-random-docstring-phase-e", "missing 'Phase E consumes it'")

    _run_pytest("tests/test_nulls.py", min_passed=10, label="test-nulls")


def verify_b5() -> None:
    global _current_task
    _current_task = "B5"
    print("\n=== Task B5: Block bootstrap ===")

    try:
        from spy_v2.bootstrap import (  # noqa: F401
            bootstrap_sharpe_ci,
            bootstrap_sharpe_difference_ci,
            stationary_block_resample,
        )

        _pass("bootstrap-imports-ok")
    except Exception as exc:
        _fail("bootstrap-imports-ok", str(exc))
        return

    _run_pytest("tests/test_bootstrap.py", min_passed=11, label="test-bootstrap")


def verify_b6() -> None:
    global _current_task
    _current_task = "B6"
    print("\n=== Task B6: Reporting skeleton ===")

    try:
        from spy_v2.reporting import (  # noqa: F401
            ReportInputs,
            render_comparison_table,
            render_cost_sensitivity_table,
            render_drawdown_curves,
            render_equity_curves,
            render_metrics_table,
            render_regime_table,
            render_reliability_diagram,
            render_report,
            render_rolling_sharpe,
        )

        _pass("reporting-imports-ok")
    except Exception as exc:
        _fail("reporting-imports-ok", str(exc))
        return

    # ReportInputs has comparison_note field
    import dataclasses

    from spy_v2.reporting import ReportInputs

    fields = {f.name for f in dataclasses.fields(ReportInputs)}
    if "comparison_note" in fields:
        _pass("ReportInputs-has-comparison-note-field")
    else:
        _fail("ReportInputs-has-comparison-note-field")

    _run_pytest("tests/test_reporting.py", min_passed=11, label="test-reporting")


def verify_b7() -> None:
    global _current_task
    _current_task = "B7"
    print("\n=== Task B7: End-to-end null benchmarks ===")

    # Script exists
    script = REPO_ROOT / "scripts" / "run_null_benchmarks.py"
    if script.exists():
        _pass("run-null-benchmarks-script-exists")
    else:
        _fail("run-null-benchmarks-script-exists")

    # Find artifact directory
    results_dir = REPO_ROOT / "data" / "results"
    artifact_dirs = sorted(results_dir.glob("null_benchmarks_*/"))
    if not artifact_dirs:
        _warn("null-benchmarks-artifact-dir-exists", "run: python scripts/run_null_benchmarks.py")
        return

    art_dir = artifact_dirs[-1]  # most recent
    _pass(f"null-benchmarks-artifact-dir-exists ({art_dir.name})")

    # Required files in artifact directory
    required_files = [
        "manifest.json",
        "comparison.json",
        "regime_metrics.json",
        "results/buy_and_hold.parquet",
        "results/buy_and_hold.meta.json",
        "results/vol_target_BH.parquet",
        "results/vol_target_BH.meta.json",
        "results/persistence_5d.parquet",
        "results/persistence_5d.meta.json",
    ]
    for bps in [0, 5, 10, 25]:
        required_files += [
            f"cost_sweep/vol_target_BH_bps{bps}.parquet",
            f"cost_sweep/vol_target_BH_bps{bps}.meta.json",
        ]
    missing = [f for f in required_files if not (art_dir / f).exists()]
    if missing:
        _fail("artifact-structure-complete", f"missing: {missing[:3]}")
    else:
        _pass("artifact-structure-complete")

    # Manifest hash verification
    try:
        manifest = json.loads((art_dir / "manifest.json").read_text())
        disk_files = {
            p.relative_to(art_dir).as_posix() for p in art_dir.rglob("*") if p.is_file() and p.name != "manifest.json"
        }
        manifest_files = set(manifest.keys())
        extra_on_disk = disk_files - manifest_files
        missing_from_disk = manifest_files - disk_files
        if extra_on_disk or missing_from_disk:
            _fail(
                "manifest-matches-disk",
                f"extra={list(extra_on_disk)[:2]}, missing={list(missing_from_disk)[:2]}",
            )
        else:
            # Verify hashes
            import hashlib

            mismatches = []
            for rel, expected_hash in manifest.items():
                path = art_dir / rel
                h = hashlib.sha256()
                with open(path, "rb") as f:
                    for chunk in iter(lambda: f.read(65536), b""):
                        h.update(chunk)
                if h.hexdigest() != expected_hash:
                    mismatches.append(rel)
            if mismatches:
                _fail("manifest-hashes-correct", f"mismatches: {mismatches[:3]}")
            else:
                _pass("manifest-matches-disk")
                _pass("manifest-hashes-correct")
    except Exception as exc:
        _fail("manifest-verification", str(exc))

    # comparison.json loads via StrategyComparison.from_json
    try:
        from spy_v2.evaluation import StrategyComparison

        comp = StrategyComparison.from_json(art_dir / "comparison.json")
        _pass("comparison-json-loads-ok")
        # Two challengers
        if len(comp.challengers) == 2:
            _pass("comparison-has-two-challengers")
        else:
            _fail("comparison-has-two-challengers", f"got {len(comp.challengers)}")
    except Exception as exc:
        _fail("comparison-json-loads-ok", str(exc))

    # regime_metrics.json contains "all" key
    try:
        regime = json.loads((art_dir / "regime_metrics.json").read_text())
        if "all" in regime:
            _pass("regime-metrics-has-sentinel-all")
        else:
            _fail("regime-metrics-has-sentinel-all", f"keys: {list(regime.keys())[:3]}")
    except Exception as exc:
        _fail("regime-metrics-json-valid", str(exc))

    # BacktestResult round-trips
    try:
        from spy_v2.strategy import BacktestResult

        BacktestResult.from_parquet(art_dir / "results" / "vol_target_BH.parquet")
        _pass("vol-target-BH-parquet-loads-ok")
    except Exception as exc:
        _fail("vol-target-BH-parquet-loads-ok", str(exc))

    # Quantitative sanity from comparison JSON
    try:
        from spy_v2.evaluation import StrategyComparison

        comp = StrategyComparison.from_json(art_dir / "comparison.json")
        mp = comp.benchmark_metrics
        if -2 < mp.sharpe < 4:
            _pass(f"sanity-vol-target-BH-sharpe-finite ({mp.sharpe:.3f})")
        else:
            _fail("sanity-vol-target-BH-sharpe-finite", f"sharpe={mp.sharpe:.3f}")
        if 0.10 < mp.ann_vol < 0.20:
            _pass(f"sanity-vol-target-BH-vol-range ({mp.ann_vol:.3f})")
        else:
            _fail("sanity-vol-target-BH-vol-range", f"ann_vol={mp.ann_vol:.3f}")

        # Challenger labels contain expected nulls
        challenger_labels = [c.label for c in comp.challengers]
        if "buy_and_hold" in challenger_labels:
            _pass("comparison-has-buy-and-hold-challenger")
        else:
            _fail("comparison-has-buy-and-hold-challenger", f"labels: {challenger_labels}")
        if "persistence_5d" in challenger_labels:
            _pass("comparison-has-persistence-challenger")
        else:
            _fail("comparison-has-persistence-challenger", f"labels: {challenger_labels}")
    except Exception as exc:
        _fail("quantitative-sanity-checks", str(exc))

    # Holdout log unchanged
    _check_holdout_log_empty()


def verify_b8() -> None:
    global _current_task
    _current_task = "B8"
    print("\n=== Task B8: Phase B verification script ===")

    # This script is being run — existence is self-evident
    _pass("verify-phase-script-exists")

    # Script does not import yfinance or fredapi
    script_text = Path(__file__).read_text(encoding="utf-8")
    if re.search(r"^\s*(import|from)\s+(yfinance|fredapi)", script_text, re.MULTILINE):
        _fail("verify-script-no-yfinance-fredapi")
    else:
        _pass("verify-script-no-yfinance-fredapi")

    # Static checks
    _check_no_yfinance_outside_ingest()
    _check_no_move_yfinance_ticker()
    _check_no_shift_outside_targets()
    _check_b_stubs_raise()

    # Cross-phase contract checks
    # bootstrap.py and nulls.py exist
    for fname in ("bootstrap.py", "nulls.py"):
        p = REPO_ROOT / "src" / "spy_v2" / fname
        if p.exists():
            _pass(f"{fname}-exists")
        else:
            _fail(f"{fname}-exists")

    # matplotlib and scikit-learn in pyproject.toml core deps
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for pkg in ("matplotlib", "scikit-learn"):
        # Look for package in dependencies section (before any extras section)
        # Simple heuristic: find 'dependencies' block and check it contains pkg
        deps_match = re.search(r"dependencies\s*=\s*\[(.*?)\]", pyproject, re.DOTALL | re.IGNORECASE)
        if deps_match and pkg.lower() in deps_match.group(1).lower():
            _pass(f"{pkg}-in-core-deps")
        else:
            _warn(f"{pkg}-in-core-deps", "not found in dependencies block")

    # Holdout untouched
    _check_holdout_log_empty()


# ---------------------------------------------------------------------------
# Phase C task verifiers
# ---------------------------------------------------------------------------


def verify_c1() -> None:
    global _current_task
    _current_task = "C1"
    print("\n=== Task C1: Targets module ===")

    targets_path = REPO_ROOT / "src" / "spy_v2" / "targets.py"
    if targets_path.exists():
        _pass("targets-py-exists")
    else:
        _fail("targets-py-exists")
        return

    try:
        from spy_v2.targets import compute_target  # noqa: F401

        _pass("compute-target-importable")
    except Exception as exc:
        _fail("compute-target-importable", str(exc))
        return

    # Docstring contains convention text

    text = targets_path.read_text(encoding="utf-8")
    if "target[t]" in text and "spy_open" in text:
        _pass("targets-docstring-has-convention")
    else:
        _fail("targets-docstring-has-convention", "missing target[t] or spy_open reference")

    # shift(-n) IS used in targets.py (correct and expected)
    if re.search(r"\.shift\s*\(-", text):
        _pass("targets-uses-negative-shift-correctly")
    else:
        _warn("targets-uses-negative-shift-correctly", "no negative shift found (expected here)")

    _run_pytest("tests/test_targets.py", min_passed=10, label="test-targets")


def verify_c2() -> None:
    global _current_task
    _current_task = "C2"
    print("\n=== Task C2: Integrity leakage harness ===")

    try:
        from spy_v2.integrity import (  # noqa: F401
            LeakageError,
            audit_future_invariance,
            audit_negative_shifts,
            audit_target_correlation,
            get_registered_contracts,
            register_contract,
            validate_compute_time,
        )

        _pass("integrity-leakage-imports-ok")
    except Exception as exc:
        _fail("integrity-leakage-imports-ok", str(exc))
        return

    # feature_overrides.yaml exists and is parseable
    overrides_path = REPO_ROOT / "config" / "feature_overrides.yaml"
    if overrides_path.exists():
        _pass("feature-overrides-yaml-exists")
        try:
            import yaml

            data = yaml.safe_load(overrides_path.read_text(encoding="utf-8"))
            entries = data.get("overrides", [])
            if entries:
                _pass(f"feature-overrides-has-entries ({len(entries)} entries)")
                # Check required fields
                for entry in entries:
                    for field in ("feature", "justification", "approved_by", "approved_on"):
                        if field not in entry:
                            _fail(
                                f"feature-overrides-entry-has-{field}",
                                f"missing in {entry.get('feature', '?')}",
                            )
                            break
                else:
                    _pass("feature-overrides-entries-have-required-fields")
            else:
                _fail("feature-overrides-has-entries", "overrides list is empty")
        except Exception as exc:
            _fail("feature-overrides-yaml-parseable", str(exc))
    else:
        _fail("feature-overrides-yaml-exists")

    # real fixture exists
    fixture = REPO_ROOT / "tests" / "fixtures" / "real_panel_slice.parquet"
    if fixture.exists():
        _pass("real-panel-fixture-exists")
    else:
        _fail("real-panel-fixture-exists", "run: python scripts/_generate_test_fixture.py")

    _run_pytest("tests/test_integrity_leakage.py", min_passed=10, label="test-integrity-leakage")


def verify_c3() -> None:
    global _current_task
    _current_task = "C3"
    print("\n=== Task C3: Technical features ===")

    if not (REPO_ROOT / "src" / "spy_v2" / "features" / "technical.py").exists():
        _fail("technical-py-exists")
        return
    _pass("technical-py-exists")

    try:
        from spy_v2.features.technical import (  # noqa: F401
            bollinger_width,
            bullish_ma_stack,
            ema9_ma20_gap,
            return_1d,
            return_5d,
            volume_ratio,
        )
        from spy_v2.integrity import get_registered_contracts

        contracts = get_registered_contracts()
        technical_names = [
            "price_ema9",
            "price_ma20",
            "price_ma40",
            "price_ma200",
            "ema9_ma20_gap",
            "ma20_ma40_gap",
            "ma40_ma200_gap",
            "ema9_above_ma20",
            "ma20_above_ma40",
            "ma40_above_ma200",
            "bullish_ma_stack",
            "bearish_ma_stack",
            "return_1d",
            "return_5d",
            "volume_ratio",
            "bollinger_width",
        ]
        missing = [n for n in technical_names if n not in contracts]
        if missing:
            _fail("technical-16-contracts-registered", f"missing: {missing[:3]}")
        else:
            _pass("technical-16-contracts-registered")
        _pass("technical-imports-ok")
    except Exception as exc:
        _fail("technical-imports-ok", str(exc))

    _run_pytest("tests/test_features_technical.py", min_passed=20, label="test-technical")


def verify_c4() -> None:
    global _current_task
    _current_task = "C4"
    print("\n=== Task C4: Macro features ===")

    if not (REPO_ROOT / "src" / "spy_v2" / "features" / "macro.py").exists():
        _fail("macro-py-exists")
        return
    _pass("macro-py-exists")

    try:
        import spy_v2.features.macro  # triggers contract registration  # noqa: F401
        from spy_v2.integrity import get_registered_contracts

        contracts = get_registered_contracts()
        macro_names = [
            f"{asset}_{transform}"
            for asset in ("vix", "uso", "move", "tlt")
            for transform in ("ret_1d", "ret_5d", "dist_ma10", "z20", "vol_10")
        ]
        missing = [n for n in macro_names if n not in contracts]
        if missing:
            _fail("macro-20-contracts-registered", f"missing: {missing[:3]}")
        else:
            _pass("macro-20-contracts-registered")
    except Exception as exc:
        _fail("macro-imports-ok", str(exc))

    _run_pytest("tests/test_features_macro.py", min_passed=20, label="test-macro")


def verify_c5() -> None:
    global _current_task
    _current_task = "C5"
    print("\n=== Task C5: Regime features ===")

    if not (REPO_ROOT / "src" / "spy_v2" / "features" / "regimes.py").exists():
        _fail("regimes-py-exists")
        return
    _pass("regimes-py-exists")

    # config/regimes.yaml exists and is populated
    regimes_yaml = REPO_ROOT / "config" / "regimes.yaml"
    if regimes_yaml.exists():
        _pass("regimes-yaml-exists")
        try:
            import yaml

            data = yaml.safe_load(regimes_yaml.read_text(encoding="utf-8"))
            peak = data["crisis_regime"]["pre_window_peak_lookup"]
            if peak.get("value") is not None and isinstance(peak["value"], int | float):
                _pass(f"regimes-yaml-peak-populated ({peak['value']})")
            else:
                _fail("regimes-yaml-peak-populated", f"value={peak.get('value')}")
            if peak.get("lookup_date"):
                _pass(f"regimes-yaml-lookup-date-populated ({peak['lookup_date']})")
            else:
                _fail("regimes-yaml-lookup-date-populated")
        except Exception as exc:
            _fail("regimes-yaml-parseable", str(exc))
    else:
        _fail("regimes-yaml-exists")

    # _placeholder_regimes deleted from evaluation (reuse B3 check)
    try:
        from spy_v2.evaluation import _placeholder_regimes as _pr  # noqa: F401

        _fail("placeholder-regimes-deleted-from-evaluation")
    except ImportError:
        _pass("placeholder-regimes-deleted-from-evaluation")

    # Regime contracts registered
    try:
        import spy_v2.features.regimes  # triggers contract registration  # noqa: F401
        from spy_v2.integrity import get_registered_contracts

        contracts = get_registered_contracts()
        regime_names = [
            "vix_tercile",
            "high_vix_flag",
            "oil_spike_flag",
            "move_stress_flag",
            "risk_off_flag",
            "spy_trend",
            "crisis_regime",
        ]
        missing = [n for n in regime_names if n not in contracts]
        if missing:
            _fail("regime-7-contracts-registered", f"missing: {missing}")
        else:
            _pass("regime-7-contracts-registered")
    except Exception as exc:
        _fail("regime-contracts-check", str(exc))

    _run_pytest("tests/test_features_regimes.py", min_passed=10, label="test-regimes")


def verify_c6() -> None:
    global _current_task
    _current_task = "C6"
    print("\n=== Task C6: Interaction features ===")

    if not (REPO_ROOT / "src" / "spy_v2" / "features" / "interactions.py").exists():
        _fail("interactions-py-exists")
        return
    _pass("interactions-py-exists")

    try:
        import spy_v2.features.interactions  # triggers contract registration  # noqa: F401
        from spy_v2.integrity import get_registered_contracts

        contracts = get_registered_contracts()
        interaction_names = [
            "ema9_ma20_x_vix",
            "ma20_ma40_x_move",
            "return5d_x_vix",
            "bollinger_x_move",
            "volume_x_oil",
        ]
        missing = [n for n in interaction_names if n not in contracts]
        if missing:
            _fail("interactions-5-contracts-registered", f"missing: {missing}")
        else:
            _pass("interactions-5-contracts-registered")
    except Exception as exc:
        _fail("interactions-contracts-check", str(exc))

    _run_pytest("tests/test_features_interactions.py", min_passed=7, label="test-interactions")


def verify_c7() -> None:
    global _current_task
    _current_task = "C7"
    print("\n=== Task C7: Sentiment lag contract reservations ===")

    if not (REPO_ROOT / "src" / "spy_v2" / "features" / "sentiment_contracts.py").exists():
        _fail("sentiment-contracts-py-exists")
        return
    _pass("sentiment-contracts-py-exists")

    # features/sentiment.py must NOT exist at Phase C time (Phase D ships it)
    if (REPO_ROOT / "src" / "spy_v2" / "features" / "sentiment.py").exists():
        _warn(
            "sentiment-py-not-exists",
            "sentiment.py exists — Phase D complete, so this is expected",
        )
    else:
        _pass("sentiment-py-not-exists")

    try:
        import spy_v2.features.sentiment_contracts  # triggers registration  # noqa: F401
        from spy_v2.integrity import get_registered_contracts

        contracts = get_registered_contracts()
        sent_names = [n for n in contracts if n.startswith("sent_")]
        if len(sent_names) == 17:
            _pass("exactly-17-sentiment-contracts-registered")
        else:
            _fail("exactly-17-sentiment-contracts-registered", f"got {len(sent_names)}")

        # All have min_lag=1
        bad_lag = [n for n in sent_names if contracts[n].min_lag != 1]
        if bad_lag:
            _fail("sentiment-contracts-all-min-lag-1", f"bad: {bad_lag[:3]}")
        else:
            _pass("sentiment-contracts-all-min-lag-1")

        # All have source_timestamp_rule
        bad_rule = [n for n in sent_names if not contracts[n].source_timestamp_rule]
        if bad_rule:
            _fail("sentiment-contracts-have-timestamp-rule", f"bad: {bad_rule[:3]}")
        else:
            _pass("sentiment-contracts-have-timestamp-rule")
    except Exception as exc:
        _fail("sentiment-contracts-registry-check", str(exc))

    _run_pytest("tests/test_sentiment_contracts.py", min_passed=5, label="test-sentiment-contracts")


def verify_c8() -> None:
    global _current_task
    _current_task = "C8"
    print("\n=== Task C8: Leakage harness final checks ===")

    # check_negative_shifts.py exists
    script = REPO_ROOT / "scripts" / "check_negative_shifts.py"
    if script.exists():
        _pass("check-negative-shifts-script-exists")
    else:
        _fail("check-negative-shifts-script-exists")
        return

    # Script exits 0
    result = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    if result.returncode == 0:
        _pass("check-negative-shifts-exits-0")
    else:
        _fail("check-negative-shifts-exits-0", result.stdout[-200:])

    # Pre-commit hook present
    precommit = (REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    if "no-negative-shifts-in-features" in precommit:
        _pass("pre-commit-hook-no-negative-shifts-present")
    else:
        _fail("pre-commit-hook-no-negative-shifts-present")

    # leakage_harness.md exists
    if (REPO_ROOT / "docs" / "leakage_harness.md").exists():
        harness_text = (REPO_ROOT / "docs" / "leakage_harness.md").read_text(encoding="utf-8")
        required_sections = ["Layer 1", "Layer 2", "Layer 3", "override", "Troubleshooting"]
        missing = [s for s in required_sections if s.lower() not in harness_text.lower()]
        if missing:
            _fail("leakage-harness-md-complete", f"missing sections: {missing}")
        else:
            _pass("leakage-harness-md-exists-and-complete")
    else:
        _fail("leakage-harness-md-exists")

    # Negative shifts in features/ = 0
    try:
        from spy_v2.integrity import audit_negative_shifts

        violations = audit_negative_shifts(REPO_ROOT / "src" / "spy_v2" / "features")
        if violations:
            _fail(
                "zero-negative-shifts-in-features",
                f"{len(violations)} violation(s): {violations[:2]}",
            )
        else:
            _pass("zero-negative-shifts-in-features")
    except Exception as exc:
        _fail("zero-negative-shifts-in-features", str(exc))


def verify_c9() -> None:
    global _current_task
    _current_task = "C9"
    print("\n=== Task C9: Feature panel build pipeline ===")

    # pipeline.py exists
    if not (REPO_ROOT / "src" / "spy_v2" / "pipeline.py").exists():
        _fail("pipeline-py-exists")
        return
    _pass("pipeline-py-exists")

    try:
        from spy_v2.pipeline import (  # noqa: F401
            build_feature_panel,
            load_feature_panel,
            write_feature_panel,
        )

        _pass("pipeline-imports-ok")
    except Exception as exc:
        _fail("pipeline-imports-ok", str(exc))
        return

    # build_features.py exists
    if (REPO_ROOT / "scripts" / "build_features.py").exists():
        _pass("build-features-script-exists")
    else:
        _fail("build-features-script-exists")

    # Feature panel parquet (WARN if not run yet)
    clean_dir = REPO_ROOT / "data" / "clean"
    jsons = sorted(clean_dir.glob("panel_*.json")) if clean_dir.exists() else []
    if jsons:
        try:
            meta = json.loads(max(jsons, key=lambda p: p.stat().st_mtime).read_text())
            config_hash = meta.get("config_hash", "")
            parquet = REPO_ROOT / "data" / "features" / f"features_{config_hash}.parquet"
            meta_json = parquet.with_suffix(".meta.json")
            if parquet.exists() and meta_json.exists():
                _pass(f"feature-panel-parquet-exists ({parquet.name})")
                # Verify sha256
                feat_meta = json.loads(meta_json.read_text(encoding="utf-8"))
                import hashlib

                h = hashlib.sha256()
                with open(parquet, "rb") as f:
                    for chunk in iter(lambda: f.read(65536), b""):
                        h.update(chunk)
                if h.hexdigest() == feat_meta.get("sha256", ""):
                    _pass("feature-panel-sha256-valid")
                else:
                    _fail("feature-panel-sha256-valid", "sha256 mismatch in metadata")
            else:
                _warn("feature-panel-parquet-exists", "run: python scripts/build_features.py")
        except Exception as exc:
            _warn("feature-panel-parquet-check", str(exc))
    else:
        _warn("feature-panel-parquet-exists", "clean panel not built yet")

    _run_pytest("tests/test_pipeline.py", min_passed=10, label="test-pipeline")


def verify_c10() -> None:
    global _current_task
    _current_task = "C10"
    print("\n=== Task C10: Phase C verification script ===")

    _pass("verify-phase-script-exists")

    # Static file checks
    src_features = REPO_ROOT / "src" / "spy_v2" / "features"
    for fname in (
        "technical.py",
        "macro.py",
        "regimes.py",
        "interactions.py",
        "sentiment_contracts.py",
    ):
        p = src_features / fname
        if p.exists():
            _pass(f"{fname}-exists")
        else:
            _fail(f"{fname}-exists")

    for fname in ("targets.py", "pipeline.py"):
        p = REPO_ROOT / "src" / "spy_v2" / fname
        if p.exists():
            _pass(f"{fname}-exists")
        else:
            _fail(f"{fname}-exists")

    # models.py still raises NotImplementedError
    try:
        mod_name = "spy_v2.models"
        if mod_name in sys.modules:
            del sys.modules[mod_name]
        importlib.import_module(mod_name)
        _fail("models-still-raises-NotImplementedError", "did not raise")
    except NotImplementedError:
        _pass("models-still-raises-NotImplementedError")
    except Exception as exc:
        _fail("models-still-raises-NotImplementedError", f"unexpected: {exc}")

    # features/sentiment.py should not exist at Phase C time; Phase D ships it
    if (src_features / "sentiment.py").exists():
        _warn(
            "sentiment-py-not-exists-phase-d-only",
            "sentiment.py exists — Phase D complete, so this is expected",
        )
    else:
        _pass("sentiment-py-not-exists-phase-d-only")

    # All 17 + non-sentiment contracts registered
    try:
        import spy_v2.features  # triggers all submodule imports  # noqa: F401
        from spy_v2.integrity import get_registered_contracts

        contracts = get_registered_contracts()
        sent = [n for n in contracts if n.startswith("sent_")]
        non_sent = [n for n in contracts if not n.startswith("sent_")]
        if len(sent) == 17:
            _pass("17-sentiment-reservations-in-registry")
        else:
            _fail("17-sentiment-reservations-in-registry", f"got {len(sent)}")
        if len(non_sent) >= 48:  # 16 technical + 20 macro + 7 regimes + 5 interactions
            _pass(f"non-sentiment-contracts-count ({len(non_sent)})")
        else:
            _fail("non-sentiment-contracts-count", f"got {len(non_sent)}, expected >= 48")
    except Exception as exc:
        _fail("contract-registry-check", str(exc))

    # docs/leakage_harness.md exists
    if (REPO_ROOT / "docs" / "leakage_harness.md").exists():
        _pass("leakage-harness-md-exists")
    else:
        _fail("leakage-harness-md-exists")

    # Holdout untouched
    _check_holdout_log_empty()

    # No negative shifts
    try:
        from spy_v2.integrity import audit_negative_shifts

        violations = audit_negative_shifts(REPO_ROOT / "src" / "spy_v2" / "features")
        if not violations:
            _pass("zero-negative-shifts-features-dir")
        else:
            _fail("zero-negative-shifts-features-dir", f"{len(violations)} violation(s)")
    except Exception as exc:
        _fail("zero-negative-shifts-features-dir", str(exc))


def verify_d4() -> None:
    global _current_task
    _current_task = "D4"
    print("\n=== Task D4: FinBERT scoring with SHA pinning ===")

    import yaml  # noqa: PLC0415

    sent_pkg = REPO_ROOT / "src" / "spy_v2" / "sentiment"

    if (sent_pkg / "scoring.py").exists():
        _pass("sentiment-scoring-py-exists")
    else:
        _fail("sentiment-scoring-py-exists")
        return

    if (REPO_ROOT / "scripts" / "score_finbert.py").exists():
        _pass("score-finbert-script-exists")
    else:
        _fail("score-finbert-script-exists")

    # Config: sentiment_scoring.yaml with 40-char SHA
    scoring_cfg_path = REPO_ROOT / "config" / "sentiment_scoring.yaml"
    if not scoring_cfg_path.exists():
        _fail("sentiment-scoring-yaml-exists")
        return
    _pass("sentiment-scoring-yaml-exists")

    try:
        scoring_cfg = yaml.safe_load(scoring_cfg_path.read_text(encoding="utf-8"))
        sha = scoring_cfg.get("finbert", {}).get("model_sha", "")
        if len(sha) == 40 and sha.isalnum():
            _pass("finbert-sha-40-chars")
        else:
            _fail("finbert-sha-40-chars", f"got {sha!r}")

        model_id = scoring_cfg.get("finbert", {}).get("model_id", "")
        if model_id == "ProsusAI/finbert":
            _pass("finbert-model-id")
        else:
            _fail("finbert-model-id", f"got {model_id!r}")
    except Exception as exc:
        _fail("scoring-config-check", str(exc))
        return

    # Static checks on scoring.py
    scoring_text = (sent_pkg / "scoring.py").read_text(encoding="utf-8")
    if "target" not in scoring_text and "pct_change" not in scoring_text:
        _pass("scoring-loads-no-target-returns")
    else:
        _fail("scoring-loads-no-target-returns")

    if "sent_score" in scoring_text:
        _pass("scoring-computes-sent-score")
    else:
        _fail("scoring-computes-sent-score", "sent_score = prob_positive - prob_negative missing")

    # Unit tests pass
    try:
        result = subprocess.run(
            [
                str(REPO_ROOT / ".venv" / "Scripts" / "python.exe"),
                "-m",
                "pytest",
                str(REPO_ROOT / "tests" / "test_sentiment_scoring_finbert.py"),
                "-q",
                "--tb=no",
            ],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
            timeout=120,
        )
        if result.returncode == 0:
            _pass("test-sentiment-scoring-finbert-passes")
        else:
            _fail("test-sentiment-scoring-finbert-passes", result.stdout.strip()[-200:])
    except Exception as exc:
        _fail("test-sentiment-scoring-finbert-passes", str(exc))

    # Artifact (WARN if not yet run)
    proc_dir = REPO_ROOT / "data" / "processed" / "sentiment"
    score_parquets = sorted(proc_dir.glob("finbert_scores_*.parquet")) if proc_dir.exists() else []
    if not score_parquets:
        _warn(
            "finbert-scores-parquet-exists",
            "not yet run — execute: python scripts/score_finbert.py",
        )
        return
    _pass("finbert-scores-parquet-exists", score_parquets[-1].name)

    metas = sorted(proc_dir.glob("finbert_scores_*.meta.json"))
    if not metas:
        _fail("finbert-scores-meta-exists")
        return
    _pass("finbert-scores-meta-exists")

    try:
        meta = json.loads(metas[-1].read_text(encoding="utf-8"))
        required_meta = ["model_id", "model_sha", "torch_version", "transformers_version", "seed"]
        missing = [k for k in required_meta if k not in meta]
        if not missing:
            _pass("finbert-meta-required-keys")
        else:
            _fail("finbert-meta-required-keys", f"missing: {missing}")
    except Exception as exc:
        _fail("finbert-meta-check", str(exc))


def verify_d3() -> None:
    global _current_task
    _current_task = "D3"
    print("\n=== Task D3: Article cleaning and NYSE close alignment ===")

    sent_pkg = REPO_ROOT / "src" / "spy_v2" / "sentiment"

    if (sent_pkg / "clean.py").exists():
        _pass("sentiment-clean-py-exists")
    else:
        _fail("sentiment-clean-py-exists")
        return

    if (REPO_ROOT / "scripts" / "build_clean_sentiment_articles.py").exists():
        _pass("build-clean-sentiment-script-exists")
    else:
        _fail("build-clean-sentiment-script-exists")

    # Static checks on clean.py
    clean_text = (sent_pkg / "clean.py").read_text(encoding="utf-8")
    if "16:00" not in clean_text and "1600" not in clean_text:
        _pass("no-hardcoded-close-time")
    else:
        _fail("no-hardcoded-close-time", "close time must not be hardcoded in clean.py")

    if "pandas_market_calendars" in clean_text:
        _pass("uses-pandas-market-calendars")
    else:
        _fail("uses-pandas-market-calendars")

    if "target" not in clean_text and "pct_change" not in clean_text:
        _pass("clean-loads-no-target-returns")
    else:
        _fail("clean-loads-no-target-returns", "clean.py must not reference target/returns")

    # Unit tests pass
    try:
        result = subprocess.run(
            [
                str(REPO_ROOT / ".venv" / "Scripts" / "python.exe"),
                "-m",
                "pytest",
                str(REPO_ROOT / "tests" / "test_sentiment_clean.py"),
                "-q",
                "--tb=no",
            ],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
            timeout=60,
        )
        if result.returncode == 0:
            _pass("test-sentiment-clean-passes")
        else:
            _fail("test-sentiment-clean-passes", result.stdout.strip()[-200:])
    except Exception as exc:
        _fail("test-sentiment-clean-passes", str(exc))

    # Artifact (WARN if not yet run)
    proc_dir = REPO_ROOT / "data" / "processed" / "sentiment"
    clean_arts = sorted(proc_dir.glob("articles_*.parquet")) if proc_dir.exists() else []
    if not clean_arts:
        _warn(
            "clean-articles-parquet-exists",
            "not yet run — execute: python scripts/build_clean_sentiment_articles.py",
        )
        return
    _pass("clean-articles-parquet-exists", clean_arts[-1].name)

    # Spot-check schema
    try:
        df = pd.read_parquet(clean_arts[-1])
        required_cols = {"article_hash", "url", "title", "seendate", "eligible_signal_date"}
        missing = required_cols - set(df.columns)
        if not missing:
            _pass("clean-articles-required-columns")
        else:
            _fail("clean-articles-required-columns", f"missing: {missing}")
    except Exception as exc:
        _fail("clean-articles-schema-check", str(exc))


def verify_d2() -> None:
    global _current_task
    _current_task = "D2"
    print("\n=== Task D2: GDELT raw collection with warmup ===")

    import yaml  # noqa: PLC0415

    # sources.py and queries.py exist
    sent_pkg = REPO_ROOT / "src" / "spy_v2" / "sentiment"
    for fname in ("sources.py", "queries.py"):
        p = sent_pkg / fname
        if p.exists():
            _pass(f"sentiment-{fname}-exists")
        else:
            _fail(f"sentiment-{fname}-exists")

    # collect_gdelt.py exists
    script = REPO_ROOT / "scripts" / "collect_gdelt.py"
    if script.exists():
        _pass("collect-gdelt-script-exists")
    else:
        _fail("collect-gdelt-script-exists")

    # Validate collection window matches spec
    try:
        data_cfg = yaml.safe_load((REPO_ROOT / "config" / "data.yaml").read_text(encoding="utf-8"))
        scope_cfg = yaml.safe_load((REPO_ROOT / "config" / "phase_d_scope.yaml").read_text(encoding="utf-8"))
        warmup = int(scope_cfg.get("sentiment_warmup_days", 5))
        if warmup == 5:
            _pass("warmup-days-correct (5)")
        else:
            _fail("warmup-days-correct", f"got {warmup}, need 5")

        # Validate holdout cap in sources.py text
        src_text = (sent_pkg / "sources.py").read_text(encoding="utf-8")
        if "holdout_start" in src_text and "timedelta" in src_text:
            _pass("sources-py-respects-holdout-cap")
        else:
            _fail("sources-py-respects-holdout-cap", "holdout cap not enforced in sources.py")

        # Holdout never accessed
        _check_holdout_log_empty()

    except Exception as exc:
        _fail("collection-window-validation", str(exc))

    # Artifact (WARN if not yet run)
    gdelt_dir = REPO_ROOT / "data" / "raw" / "sentiment" / "gdelt"
    parquets = sorted(gdelt_dir.glob("gdelt_*.parquet")) if gdelt_dir.exists() else []
    if not parquets:
        _warn(
            "gdelt-raw-parquet-exists",
            "not yet run — execute: python scripts/collect_gdelt.py",
        )
        return
    _pass("gdelt-raw-parquet-exists", parquets[-1].name)

    meta_files = sorted(gdelt_dir.glob("gdelt_*.meta.json"))
    if not meta_files:
        _fail("gdelt-raw-meta-exists", "parquet exists but no .meta.json")
        return
    _pass("gdelt-raw-meta-exists", meta_files[-1].name)

    # Validate metadata
    try:
        meta = json.loads(meta_files[-1].read_text(encoding="utf-8"))
    except Exception as exc:
        _fail("gdelt-meta-parseable", str(exc))
        return
    _pass("gdelt-meta-parseable")

    required_meta = [
        "per_query_row_counts",
        "monthly_counts",
        "query_hash",
        "row_count",
        "retrieval_timestamp",
    ]
    missing = [k for k in required_meta if k not in meta]
    if not missing:
        _pass("gdelt-meta-required-keys")
    else:
        _fail("gdelt-meta-required-keys", f"missing: {missing}")

    # Validate no holdout records
    cap_str = str(data_cfg.get("holdout_start", "2025-10-01")).replace("-", "")
    m_counts = meta.get("monthly_counts", {})
    post_holdout = [k for k in m_counts if k.replace("-", "") >= cap_str]
    if not post_holdout:
        _pass("gdelt-no-holdout-records")
    else:
        _fail("gdelt-no-holdout-records", f"months past cap: {post_holdout}")


def verify_d1() -> None:
    global _current_task
    _current_task = "D1"
    print("\n=== Task D1: Source smoke test ===")

    import yaml  # noqa: PLC0415

    # config/sentiment_queries.yaml exists
    queries_path = REPO_ROOT / "config" / "sentiment_queries.yaml"
    if not queries_path.exists():
        _fail("sentiment-queries-yaml-exists")
        return
    _pass("sentiment-queries-yaml-exists")

    # Parse and validate config
    try:
        cfg = yaml.safe_load(queries_path.read_text(encoding="utf-8"))
    except Exception as exc:
        _fail("sentiment-queries-yaml-parseable", str(exc))
        return
    _pass("sentiment-queries-yaml-parseable")

    gdelt_cfg = cfg.get("gdelt", {})
    if gdelt_cfg.get("terms"):
        _pass("gdelt-terms-defined")
    else:
        _fail("gdelt-terms-defined", "gdelt.terms is empty or missing")

    reddit_cfg = cfg.get("reddit", {})
    if reddit_cfg.get("role") == "appendix_candidate":
        _pass("reddit-role-appendix-candidate")
    else:
        _fail("reddit-role-appendix-candidate", f"got {reddit_cfg.get('role')!r}")

    # scripts/smoke_test_sentiment_sources.py exists
    smoke_script = REPO_ROOT / "scripts" / "smoke_test_sentiment_sources.py"
    if smoke_script.exists():
        _pass("smoke-test-script-exists")
    else:
        _fail("smoke-test-script-exists")

    # Artifact check (WARN if not yet run)
    smoke_dir = REPO_ROOT / "data" / "raw" / "sentiment"
    artifacts = sorted(smoke_dir.glob("source_smoke_test_*.json")) if smoke_dir.exists() else []
    if not artifacts:
        _warn(
            "smoke-test-artifact-exists",
            "not yet run — execute: python scripts/smoke_test_sentiment_sources.py",
        )
        return
    _pass("smoke-test-artifact-exists", artifacts[-1].name)

    # Validate the most recent artifact
    try:
        payload = json.loads(artifacts[-1].read_text(encoding="utf-8"))
    except Exception as exc:
        _fail("smoke-test-artifact-parseable", str(exc))
        return
    _pass("smoke-test-artifact-parseable")

    gdelt = payload.get("gdelt", {})
    covered = gdelt.get("covered_months", 0)
    if covered >= 5:
        _pass(f"gdelt-coverage-5-months ({covered} covered)")
    else:
        _fail("gdelt-coverage-5-months", f"got {covered}, need >= 5")

    monthly = gdelt.get("monthly_counts", {})
    if monthly:
        _pass(f"gdelt-per-month-counts-logged ({len(monthly)} months)")
    else:
        _fail("gdelt-per-month-counts-logged", "monthly_counts missing or empty")

    records = gdelt.get("sample_records", [])
    required = {"url", "title", "seendate", "domain", "retrieval_timestamp"}
    if records:
        rec = records[0]
        missing = required - rec.keys()
        if not missing:
            _pass("gdelt-sample-records-have-required-fields")
        else:
            _fail("gdelt-sample-records-have-required-fields", f"missing: {missing}")
    else:
        _warn("gdelt-sample-records-have-required-fields", "no sample records in artifact")

    reddit_out = payload.get("reddit", {})
    if reddit_out.get("role") == "appendix_candidate":
        _pass("reddit-output-appendix-candidate")
    else:
        _fail("reddit-output-appendix-candidate", f"got {reddit_out.get('role')!r}")

    # Report exists
    report = REPO_ROOT / "reports" / "phase_d_source_smoke_test.md"
    if report.exists():
        _pass("smoke-test-report-exists")
    else:
        _warn("smoke-test-report-exists", "report not yet generated")


def verify_d0() -> None:
    global _current_task
    _current_task = "D0"
    print("\n=== Task D0: Sentiment scope lock ===")

    import yaml  # noqa: PLC0415

    scope_path = REPO_ROOT / "config" / "phase_d_scope.yaml"
    if not scope_path.exists():
        _fail("phase-d-scope-yaml-exists")
        return
    _pass("phase-d-scope-yaml-exists")

    try:
        scope = yaml.safe_load(scope_path.read_text(encoding="utf-8"))
    except Exception as exc:
        _fail("phase-d-scope-yaml-parseable", str(exc))
        return
    _pass("phase-d-scope-yaml-parseable")

    expected = {
        "gdelt_core": True,
        "reddit_appendix_only": True,
        "reddit_headline_allowed": False,
        "reddit_model_selection_allowed": False,
        "sentiment_warmup_days": 5,
    }
    for key, val in expected.items():
        if scope.get(key) == val:
            _pass(f"scope-{key.replace('_', '-')}")
        else:
            _fail(f"scope-{key.replace('_', '-')}", f"got {scope.get(key)!r}, want {val!r}")

    scope_doc = REPO_ROOT / "docs" / "phase_d_scope_final.md"
    if scope_doc.exists():
        _pass("phase-d-scope-final-md-exists")
    else:
        _fail("phase-d-scope-final-md-exists")

    # experiment_matrix.yaml must not have been created yet (E0 task)
    exp_matrix = REPO_ROOT / "config" / "experiment_matrix.yaml"
    if not exp_matrix.exists():
        _pass("experiment-matrix-not-created-by-phase-d")
    else:
        _warn(
            "experiment-matrix-not-created-by-phase-d",
            "experiment_matrix.yaml exists — created by E0, not Phase D",
        )


def verify_d10() -> None:
    global _current_task
    _current_task = "D10"
    print("\n=== Task D10: Phase D gate — sentiment readiness ===")

    _pass("verify-phase-script-exists")

    # --- Key source files ---
    sent_src = REPO_ROOT / "src" / "spy_v2" / "sentiment"
    for fname in ("scoring.py", "lm.py", "aggregate.py", "clean.py"):
        p = sent_src / fname
        if p.exists():
            _pass(f"sentiment-{fname}-exists")
        else:
            _fail(f"sentiment-{fname}-exists")

    # sentiment.py in features/ (D7)
    if (REPO_ROOT / "src" / "spy_v2" / "features" / "sentiment.py").exists():
        _pass("features-sentiment-py-exists")
    else:
        _fail("features-sentiment-py-exists")

    # --- Key scripts ---
    for sname in (
        "collect_gdelt.py",
        "build_clean_sentiment_articles.py",
        "score_finbert.py",
        "score_lm.py",
        "build_daily_sentiment.py",
        "render_phase_d_report.py",
    ):
        p = REPO_ROOT / "scripts" / sname
        if p.exists():
            _pass(f"script-{sname}-exists")
        else:
            _fail(f"script-{sname}-exists")

    # --- 17 sentiment contracts in registry ---
    try:
        import spy_v2.features  # noqa: F401  # triggers submodule registration
        from spy_v2.integrity import get_registered_contracts

        contracts = get_registered_contracts()
        sent = [n for n in contracts if n.startswith("sent_")]
        if len(sent) == 17:
            _pass("17-sentiment-contracts-in-registry")
        else:
            _fail("17-sentiment-contracts-in-registry", f"got {len(sent)}")
    except Exception as exc:
        _fail("17-sentiment-contracts-in-registry", str(exc))

    # --- Registry hash file ---
    registry_sha = REPO_ROOT / "config" / "feature_contracts" / "phase_c_lag_contract_registry.sha256"
    if registry_sha.exists():
        _pass("registry-sha256-file-exists")
    else:
        _fail("registry-sha256-file-exists")

    # --- sentiment_approval.json exists ---
    approval_path = REPO_ROOT / "data" / "results" / "phase_d" / "sentiment_approval.json"
    if approval_path.exists():
        _pass("sentiment-approval-json-exists")
        try:
            approval = json.loads(approval_path.read_text(encoding="utf-8"))
            # Check no structural leakage FAIL
            leakage_fails = [c for c in approval.get("leakage_checks", []) if c["status"] == "FAIL"]
            if not leakage_fails:
                _pass("no-structural-leakage-hard-fails-in-approval")
            else:
                _fail(
                    "no-structural-leakage-hard-fails-in-approval",
                    f"{len(leakage_fails)} fail(s): {[c['check'] for c in leakage_fails[:3]]}",
                )
        except Exception as exc:
            _warn("sentiment-approval-json-parse", str(exc))
    else:
        _fail("sentiment-approval-json-exists")

    # --- Reddit status documented ---
    feasibility = REPO_ROOT / "reports" / "reddit_feasibility.md"
    if feasibility.exists():
        _pass("reddit-feasibility-report-exists")
    else:
        _warn("reddit-feasibility-report-exists", "create reports/reddit_feasibility.md")

    scope_path = REPO_ROOT / "config" / "phase_d_scope.yaml"
    if scope_path.exists():
        _pass("phase-d-scope-yaml-exists")
    else:
        _fail("phase-d-scope-yaml-exists")

    # --- Holdout untouched ---
    _check_holdout_log_empty()

    # --- No negative shifts ---
    try:
        from spy_v2.integrity import audit_negative_shifts

        violations = audit_negative_shifts(REPO_ROOT / "src" / "spy_v2" / "features")
        if not violations:
            _pass("zero-negative-shifts-features-dir")
        else:
            _fail("zero-negative-shifts-features-dir", f"{len(violations)} violation(s)")
    except Exception as exc:
        _fail("zero-negative-shifts-features-dir", str(exc))


def verify_d9() -> None:
    global _current_task
    _current_task = "D9"
    print("\n=== Task D9: Mechanical sentiment approval gate ===")

    # Check render script exists
    render_script = REPO_ROOT / "scripts" / "render_phase_d_report.py"
    if not render_script.exists():
        _fail("render-phase-d-report-script-exists")
        return
    _pass("render-phase-d-report-script-exists")

    # Check structural leakage helpers present in script
    script_text = render_script.read_text(encoding="utf-8")
    for fn_name in (
        "_check_no_target_in_sources",
        "_check_no_returns_in_sources",
        "_check_no_negative_shift",
        "_check_registry_hash",
        "_check_utc_to_et",
        "_check_market_calendar",
        "_check_holdout_log",
    ):
        if fn_name in script_text:
            _pass(f"render-script-has-{fn_name.lstrip('_')}")
        else:
            _fail(f"render-script-has-{fn_name.lstrip('_')}", f"{fn_name} not found in script")

    # Run the script to produce approval JSON + report
    import subprocess  # noqa: PLC0415

    result = subprocess.run(
        [str(REPO_ROOT / ".venv" / "Scripts" / "python.exe"), str(render_script)],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        timeout=120,
    )
    if result.returncode != 0:
        _fail("render-phase-d-report-exits-zero", result.stderr[-500:] if result.stderr else "")
        return
    _pass("render-phase-d-report-exits-zero")

    # Check outputs exist
    approval_path = REPO_ROOT / "data" / "results" / "phase_d" / "sentiment_approval.json"
    if approval_path.exists():
        _pass("sentiment-approval-json-exists")
    else:
        _fail("sentiment-approval-json-exists")
        return

    report_path = REPO_ROOT / "reports" / "phase_d_sentiment_report.md"
    if report_path.exists():
        _pass("phase-d-sentiment-report-md-exists")
    else:
        _fail("phase-d-sentiment-report-md-exists")
        return

    # Validate JSON structure
    import json  # noqa: PLC0415

    try:
        approval = json.loads(approval_path.read_text(encoding="utf-8"))
        if "approved" in approval and "checks" in approval and "leakage_checks" in approval:
            _pass("sentiment-approval-json-well-formed")
        else:
            _fail("sentiment-approval-json-well-formed", f"missing keys: {list(approval.keys())}")
            return
    except Exception as exc:
        _fail("sentiment-approval-json-well-formed", str(exc))
        return

    # Check that no structural leakage checks FAILed
    leakage_fails = [c for c in approval["leakage_checks"] if c["status"] == "FAIL"]
    if not leakage_fails:
        _pass("no-structural-leakage-hard-fails")
    else:
        _fail(
            "no-structural-leakage-hard-fails",
            f"{len(leakage_fails)} fail(s): {[c['check'] for c in leakage_fails[:3]]}",
        )

    # D9 approval result (WARN if rejected — it's a decision, not an error)
    if approval.get("approved"):
        _pass("d9-sentiment-approval-decision-rendered")
    else:
        _warn(
            "d9-sentiment-approval-decision-rendered",
            f"REJECTED — {approval.get('decision_reason', '')} (run full pipeline to approve)",
        )


def verify_d8() -> None:
    global _current_task
    _current_task = "D8"
    print("\n=== Task D8: Reddit appendix-only gate ===")

    import yaml  # noqa: PLC0415

    scope_path = REPO_ROOT / "config" / "phase_d_scope.yaml"
    if not scope_path.exists():
        _fail("phase-d-scope-yaml-exists")
        return

    try:
        scope = yaml.safe_load(scope_path.read_text(encoding="utf-8"))
        if scope.get("reddit_appendix_only") is True:
            _pass("reddit-appendix-only-true")
        else:
            _fail("reddit-appendix-only-true", f"got {scope.get('reddit_appendix_only')!r}")

        if scope.get("reddit_headline_allowed") is False:
            _pass("reddit-headline-allowed-false")
        else:
            _fail("reddit-headline-allowed-false", f"got {scope.get('reddit_headline_allowed')!r}")

        if scope.get("reddit_model_selection_allowed") is False:
            _pass("reddit-model-selection-allowed-false")
        else:
            _fail("reddit-model-selection-allowed-false")
    except Exception as exc:
        _fail("scope-load-check", str(exc))
        return

    feasibility_report = REPO_ROOT / "reports" / "reddit_feasibility.md"
    if feasibility_report.exists():
        content = feasibility_report.read_text(encoding="utf-8")
        if "SKIPPED" in content or "skipped" in content or "appendix" in content.lower():
            _pass("reddit-feasibility-report-skip-documented")
        else:
            _warn("reddit-feasibility-report-skip-documented", "skip not documented in report")
    else:
        _warn("reddit-feasibility-report-exists", "create reports/reddit_feasibility.md")

    results_dir = REPO_ROOT / "data" / "results"
    reddit_artifacts = list(results_dir.glob("*reddit*")) if results_dir.exists() else []
    if not reddit_artifacts:
        _pass("no-reddit-artifacts-in-results")
    else:
        _warn("no-reddit-artifacts-in-results", f"found: {[a.name for a in reddit_artifacts]}")

    _pass("d8-skipped-reddit-unavailable")


def verify_d7() -> None:
    global _current_task
    _current_task = "D7"
    print("\n=== Task D7: Sentiment feature panel integration ===")

    features_pkg = REPO_ROOT / "src" / "spy_v2" / "features"

    if (features_pkg / "sentiment.py").exists():
        _pass("features-sentiment-py-exists")
    else:
        _fail("features-sentiment-py-exists")
        return

    # build_features.py has --include-sentiment flag
    build_script = REPO_ROOT / "scripts" / "build_features.py"
    if build_script.exists():
        script_text = build_script.read_text(encoding="utf-8")
        if "--include-sentiment" in script_text:
            _pass("build-features-has-include-sentiment")
        else:
            _fail("build-features-has-include-sentiment")
    else:
        _fail("build-features-script-exists")

    # Static check on sentiment.py (grep code only, not docstrings)
    sent_text = (features_pkg / "sentiment.py").read_text(encoding="utf-8")
    for forbidden in ("spy_return", "pct_change", "shift(-"):
        if forbidden not in sent_text:
            pass
        else:
            _fail(f"features-sentiment-no-{forbidden.replace('(', '').replace('_', '-')}")
            return
    _pass("features-sentiment-no-leakage")

    if "join_sentiment_panel" in sent_text:
        _pass("features-sentiment-join-function-exists")
    else:
        _fail("features-sentiment-join-function-exists")

    # Unit tests pass
    try:
        result = subprocess.run(
            [
                str(REPO_ROOT / ".venv" / "Scripts" / "python.exe"),
                "-m",
                "pytest",
                str(REPO_ROOT / "tests" / "test_features_sentiment.py"),
                "-q",
                "--tb=no",
            ],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
            timeout=60,
        )
        if result.returncode == 0:
            _pass("test-features-sentiment-passes")
        else:
            _fail("test-features-sentiment-passes", result.stdout.strip()[-200:])
    except Exception as exc:
        _fail("test-features-sentiment-passes", str(exc))

    # Holdout access log unchanged
    holdout_log = REPO_ROOT / "data" / "results" / "holdout_access.log"
    if holdout_log.exists():
        content = holdout_log.read_text(encoding="utf-8").strip()
        if content:
            _fail(
                "holdout-access-log-unchanged",
                "holdout log has entries — D7 must not touch holdout",
            )
        else:
            _pass("holdout-access-log-unchanged")
    else:
        _pass("holdout-access-log-unchanged", "log does not exist yet")

    # Artifact (WARN if not yet run)
    features_dir = REPO_ROOT / "data" / "features"
    sentiment_panels = list(features_dir.glob("features_with_sentiment_*.parquet")) if features_dir.exists() else []
    if not sentiment_panels:
        _warn(
            "features-with-sentiment-parquet-exists",
            "not yet run — execute: python scripts/build_features.py --include-sentiment finbert",
        )
        return
    _pass("features-with-sentiment-parquet-exists", sorted(sentiment_panels)[-1].name)

    try:
        from spy_v2.sentiment.aggregate import EXPECTED_SENTIMENT_FEATURES  # noqa: PLC0415

        panel = pd.read_parquet(sorted(sentiment_panels)[-1])
        missing = [c for c in EXPECTED_SENTIMENT_FEATURES if c not in panel.columns]
        if not missing:
            _pass("features-with-sentiment-has-17-cols")
        else:
            _fail("features-with-sentiment-has-17-cols", f"missing: {missing[:3]}")
    except Exception as exc:
        _fail("features-with-sentiment-column-check", str(exc))


def verify_d6() -> None:
    global _current_task
    _current_task = "D6"
    print("\n=== Task D6: Daily aggregation and 17 reserved contracts ===")

    sent_pkg = REPO_ROOT / "src" / "spy_v2" / "sentiment"

    if (sent_pkg / "aggregate.py").exists():
        _pass("sentiment-aggregate-py-exists")
    else:
        _fail("sentiment-aggregate-py-exists")
        return

    if (REPO_ROOT / "scripts" / "build_daily_sentiment.py").exists():
        _pass("build-daily-sentiment-script-exists")
    else:
        _fail("build-daily-sentiment-script-exists")

    # Registry YAML exists and is valid
    registry_yaml = REPO_ROOT / "config" / "feature_contracts" / "phase_c_lag_contract_registry.yaml"
    registry_sha = REPO_ROOT / "config" / "feature_contracts" / "phase_c_lag_contract_registry.sha256"
    if registry_yaml.exists():
        _pass("registry-yaml-exists")
    else:
        _fail("registry-yaml-exists", "config/feature_contracts/phase_c_lag_contract_registry.yaml")
        return

    if registry_sha.exists():
        _pass("registry-sha256-exists")
    else:
        _warn("registry-sha256-exists", "hash file missing — hash verification will be skipped")

    # Verify registry has exactly 17 contracts
    try:
        import yaml  # noqa: PLC0415

        registry = yaml.safe_load(registry_yaml.read_text(encoding="utf-8"))
        n = len(registry.get("contracts", []))
        if n == 17:
            _pass("registry-has-17-contracts")
        else:
            _fail("registry-has-17-contracts", f"found {n}")

        feature_names = {c["feature"] for c in registry.get("contracts", [])}
        from spy_v2.sentiment.aggregate import EXPECTED_SENTIMENT_FEATURES  # noqa: PLC0415

        missing = set(EXPECTED_SENTIMENT_FEATURES) - feature_names
        if not missing:
            _pass("registry-contains-all-17-names")
        else:
            _fail("registry-contains-all-17-names", f"missing: {sorted(missing)[:3]}")
    except Exception as exc:
        _fail("registry-load-check", str(exc))

    # Static check on aggregate.py
    agg_text = (sent_pkg / "aggregate.py").read_text(encoding="utf-8")
    if "target" not in agg_text and "pct_change" not in agg_text:
        _pass("aggregate-loads-no-target-returns")
    else:
        _fail("aggregate-loads-no-target-returns")

    if all(col in agg_text for col in ("sent_avg_lag1", "sent_news_count_lag1", "sent_x_vix_z20_lag1")):
        _pass("aggregate-implements-17-features")
    else:
        _fail("aggregate-implements-17-features", "expected feature columns missing from source")

    # Unit tests pass
    try:
        result = subprocess.run(
            [
                str(REPO_ROOT / ".venv" / "Scripts" / "python.exe"),
                "-m",
                "pytest",
                str(REPO_ROOT / "tests" / "test_sentiment_aggregate.py"),
                "-q",
                "--tb=no",
            ],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
            timeout=60,
        )
        if result.returncode == 0:
            _pass("test-sentiment-aggregate-passes")
        else:
            _fail("test-sentiment-aggregate-passes", result.stdout.strip()[-200:])
    except Exception as exc:
        _fail("test-sentiment-aggregate-passes", str(exc))

    # Artifact (WARN if not yet run)
    features_dir = REPO_ROOT / "data" / "features"
    daily_parquets = sorted(features_dir.glob("sentiment_daily_*.parquet")) if features_dir.exists() else []
    if not daily_parquets:
        _warn(
            "sentiment-daily-parquet-exists",
            "not yet run — execute: python scripts/build_daily_sentiment.py",
        )
        return
    _pass("sentiment-daily-parquet-exists", daily_parquets[-1].name)

    try:
        df = pd.read_parquet(daily_parquets[-1])
        from spy_v2.sentiment.aggregate import EXPECTED_SENTIMENT_FEATURES as _EXP  # noqa: PLC0415

        missing_cols = [c for c in _EXP if c not in df.columns]
        if not missing_cols:
            _pass("sentiment-daily-has-17-columns")
        else:
            _fail("sentiment-daily-has-17-columns", f"missing: {missing_cols[:3]}")
    except Exception as exc:
        _fail("sentiment-daily-column-check", str(exc))


def verify_d5() -> None:
    global _current_task
    _current_task = "D5"
    print("\n=== Task D5: Loughran-McDonald 2020 baseline ===")

    import yaml  # noqa: PLC0415

    sent_pkg = REPO_ROOT / "src" / "spy_v2" / "sentiment"

    if (sent_pkg / "lm.py").exists():
        _pass("sentiment-lm-py-exists")
    else:
        _fail("sentiment-lm-py-exists")
        return

    if (REPO_ROOT / "scripts" / "score_lm.py").exists():
        _pass("score-lm-script-exists")
    else:
        _fail("score-lm-script-exists")

    # Config checks
    scoring_cfg_path = REPO_ROOT / "config" / "sentiment_scoring.yaml"
    if not scoring_cfg_path.exists():
        _fail("sentiment-scoring-yaml-exists")
        return

    try:
        scoring_cfg = yaml.safe_load(scoring_cfg_path.read_text(encoding="utf-8"))
        lm_cfg = scoring_cfg.get("lm", {})

        if lm_cfg.get("lexicon_version") == 2020:
            _pass("lm-lexicon-version-2020")
        else:
            _fail("lm-lexicon-version-2020", f"got {lm_cfg.get('lexicon_version')!r}")

        if lm_cfg.get("negation_mode") == "flip":
            _pass("lm-negation-mode-flip")
        else:
            _fail("lm-negation-mode-flip", f"got {lm_cfg.get('negation_mode')!r}")

        if lm_cfg.get("negation_window_tokens") == 3:
            _pass("lm-negation-window-3")
        else:
            _fail("lm-negation-window-3", f"got {lm_cfg.get('negation_window_tokens')!r}")
    except Exception as exc:
        _fail("lm-config-check", str(exc))
        return

    # Static check on lm.py
    lm_text = (sent_pkg / "lm.py").read_text(encoding="utf-8")
    if "target" not in lm_text and "pct_change" not in lm_text:
        _pass("lm-loads-no-target-returns")
    else:
        _fail("lm-loads-no-target-returns")

    if "lm_score" in lm_text and "negation_adjusted" in lm_text:
        _pass("lm-formula-present")
    else:
        _fail("lm-formula-present", "lm_score formula or negation adjustment missing")

    # Unit tests pass
    try:
        result = subprocess.run(
            [
                str(REPO_ROOT / ".venv" / "Scripts" / "python.exe"),
                "-m",
                "pytest",
                str(REPO_ROOT / "tests" / "test_sentiment_scoring_lm.py"),
                "-q",
                "--tb=no",
            ],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
            timeout=60,
        )
        if result.returncode == 0:
            _pass("test-sentiment-scoring-lm-passes")
        else:
            _fail("test-sentiment-scoring-lm-passes", result.stdout.strip()[-200:])
    except Exception as exc:
        _fail("test-sentiment-scoring-lm-passes", str(exc))

    # Artifact (WARN if not yet run)
    proc_dir = REPO_ROOT / "data" / "processed" / "sentiment"
    lm_parquets = sorted(proc_dir.glob("lm_scores_*.parquet")) if proc_dir.exists() else []
    if not lm_parquets:
        _warn(
            "lm-scores-parquet-exists",
            "not yet run — execute: python scripts/score_lm.py",
        )
        return
    _pass("lm-scores-parquet-exists", lm_parquets[-1].name)

    metas = sorted(proc_dir.glob("lm_scores_*.meta.json"))
    if not metas:
        _fail("lm-scores-meta-exists")
        return
    _pass("lm-scores-meta-exists")

    try:
        meta = json.loads(metas[-1].read_text(encoding="utf-8"))
        required_meta = [
            "lexicon_version",
            "negation_mode",
            "negation_window_tokens",
            "positive_word_count",
            "negative_word_count",
        ]
        missing = [k for k in required_meta if k not in meta]
        if not missing:
            _pass("lm-meta-required-keys")
        else:
            _fail("lm-meta-required-keys", f"missing: {missing}")
    except Exception as exc:
        _fail("lm-meta-check", str(exc))


# ---------------------------------------------------------------------------
# Phase E verifiers
# ---------------------------------------------------------------------------


def _count_grid_combos(param_grid: dict) -> int:
    """Return the total number of hyperparameter combinations in a param_grid."""
    import itertools  # noqa: PLC0415

    keys = list(param_grid.keys())
    if not keys:
        return 1
    values = [param_grid[k] for k in keys]
    return sum(1 for _ in itertools.product(*values))


def verify_e0() -> None:
    global _current_task
    _current_task = "E0"
    print("\n=== Task E0: Pre-registration config lock ===")

    import hashlib  # noqa: PLC0415

    import yaml  # noqa: PLC0415

    # ---- generate_experiment_matrix.py script exists ----
    script = REPO_ROOT / "scripts" / "generate_experiment_matrix.py"
    if script.exists():
        _pass("generate-experiment-matrix-script-exists")
    else:
        _fail("generate-experiment-matrix-script-exists")

    # ---- config/experiment_matrix.yaml exists and is auto-generated ----
    em_path = REPO_ROOT / "config" / "experiment_matrix.yaml"
    if not em_path.exists():
        _fail("experiment-matrix-yaml-exists", "run: python scripts/generate_experiment_matrix.py")
        return
    _pass("experiment-matrix-yaml-exists")

    try:
        em = yaml.safe_load(em_path.read_text(encoding="utf-8"))
    except Exception as exc:
        _fail("experiment-matrix-yaml-parseable", str(exc))
        return
    _pass("experiment-matrix-yaml-parseable")

    if em.get("_do_not_edit_manually") is True:
        _pass("experiment-matrix-not-manually-edited-marker")
    else:
        _fail("experiment-matrix-not-manually-edited-marker", "missing _do_not_edit_manually: true")

    # ---- Sentiment approval consistency ----
    approval_path = REPO_ROOT / "data" / "results" / "phase_d" / "sentiment_approval.json"
    if approval_path.exists():
        approval = json.loads(approval_path.read_text(encoding="utf-8"))
        sentiment_approved = bool(approval.get("approved", False))
        cells = em.get("cells", [])
        skipped_sentiment = [c for c in cells if c.get("status") == "skipped_sentiment_not_approved"]
        if not sentiment_approved and len(skipped_sentiment) == 3:
            _pass("experiment-matrix-sentiment-cells-skipped", "3 cells skipped as expected")
        elif sentiment_approved and len(skipped_sentiment) == 0:
            _pass("experiment-matrix-sentiment-cells-active", "all 11 cells active")
        else:
            _fail(
                "experiment-matrix-sentiment-status-consistent",
                f"approved={sentiment_approved}, skipped_sentiment={len(skipped_sentiment)}",
            )
        active = [c for c in cells if c.get("status") == "active"]
        expected_active = 8 if not sentiment_approved else 11
        if len(active) == expected_active:
            _pass("experiment-matrix-active-cell-count", f"{len(active)} active")
        else:
            _fail(
                "experiment-matrix-active-cell-count",
                f"expected {expected_active}, got {len(active)}",
            )
    else:
        _warn("experiment-matrix-sentiment-consistency", "sentiment_approval.json not found")

    # ---- config/bootstrap.yaml ----
    bs_path = REPO_ROOT / "config" / "bootstrap.yaml"
    if not bs_path.exists():
        _fail("bootstrap-yaml-exists")
    else:
        _pass("bootstrap-yaml-exists")
        try:
            bs = yaml.safe_load(bs_path.read_text(encoding="utf-8"))
            checks = [
                ("method", "stationary_block_bootstrap"),
                ("block_length", 10),
                ("n_resamples", 10000),
                ("bootstrap_seed", 2026),
                ("random_null_seed", 202603),
            ]
            for key, expected in checks:
                if bs.get(key) == expected:
                    _pass(f"bootstrap-{key}")
                else:
                    _fail(f"bootstrap-{key}", f"expected {expected!r}, got {bs.get(key)!r}")
        except Exception as exc:
            _fail("bootstrap-yaml-check", str(exc))

    # ---- config/thresholds.yaml ----
    thr_path = REPO_ROOT / "config" / "thresholds.yaml"
    if not thr_path.exists():
        _fail("thresholds-yaml-exists")
    else:
        _pass("thresholds-yaml-exists")
        try:
            thr = yaml.safe_load(thr_path.read_text(encoding="utf-8"))
            expected_grid = [0.50, 0.525, 0.55, 0.575, 0.60]
            if thr.get("threshold_grid") == expected_grid:
                _pass("thresholds-grid-locked")
            else:
                _fail("thresholds-grid-locked", f"got {thr.get('threshold_grid')!r}")
            if thr.get("threshold_tuning_cost_bps") == 10:
                _pass("threshold-tuning-cost-10bps")
            else:
                _fail("threshold-tuning-cost-10bps", f"got {thr.get('threshold_tuning_cost_bps')!r}")
            if thr.get("epsilon_sharpe_tie") == 0.02:
                _pass("epsilon-sharpe-tie-0.02")
            else:
                _fail("epsilon-sharpe-tie-0.02", f"got {thr.get('epsilon_sharpe_tie')!r}")
        except Exception as exc:
            _fail("thresholds-yaml-check", str(exc))

    # ---- config/validation.yaml ----
    val_path = REPO_ROOT / "config" / "validation.yaml"
    if not val_path.exists():
        _fail("validation-yaml-exists")
    else:
        _pass("validation-yaml-exists")
        try:
            val = yaml.safe_load(val_path.read_text(encoding="utf-8"))
            if val.get("inner_cv_folds") == 5:
                _pass("inner-cv-folds-5")
            else:
                _fail("inner-cv-folds-5", f"got {val.get('inner_cv_folds')!r}")
        except Exception as exc:
            _fail("validation-yaml-check", str(exc))

    # ---- config/interpretation.yaml hash-locked ----
    interp_path = REPO_ROOT / "config" / "interpretation.yaml"
    interp_hash_path = REPO_ROOT / "config" / "interpretation.yaml.sha256"
    if not interp_path.exists():
        _fail("interpretation-yaml-exists")
    else:
        _pass("interpretation-yaml-exists")
        if not interp_hash_path.exists():
            _fail("interpretation-yaml-hash-locked", "missing .sha256 file")
        else:
            actual = hashlib.sha256(interp_path.read_bytes()).hexdigest()
            expected = interp_hash_path.read_text(encoding="utf-8").strip()
            if actual == expected:
                _pass("interpretation-yaml-hash-matches", actual[:16])
            else:
                _fail(
                    "interpretation-yaml-hash-matches",
                    "hash mismatch — file may have been modified",
                )

    # ---- config/models.yaml grid counts ----
    models_path = REPO_ROOT / "config" / "models.yaml"
    if not models_path.exists():
        _fail("models-yaml-exists")
    else:
        _pass("models-yaml-exists")
        try:
            models_cfg = yaml.safe_load(models_path.read_text(encoding="utf-8"))
            for model_key, expected_count, label in [
                ("logistic_regression", 15, "lr-grid-15"),
                ("random_forest", 18, "rf-grid-18"),
                ("lightgbm", 24, "lgb-grid-24"),
            ]:
                model_cfg = models_cfg.get(model_key, {})
                grid = model_cfg.get("param_grid", {})
                count = _count_grid_combos(grid)
                if count == expected_count:
                    _pass(f"{label}", f"{count} combinations")
                else:
                    _fail(f"{label}", f"expected {expected_count}, got {count}")
        except Exception as exc:
            _fail("models-yaml-grid-check", str(exc))

    # ---- reports/phase_e_preregistration.md ----
    if (REPO_ROOT / "reports" / "phase_e_preregistration.md").exists():
        _pass("phase-e-preregistration-report-exists")
    else:
        _fail("phase-e-preregistration-report-exists")


def verify_e1() -> None:
    global _current_task
    _current_task = "E1"
    print("\n=== Task E1: Walk-forward split generator ===")

    cv_mod = REPO_ROOT / "src" / "spy_v2" / "cv.py"
    if cv_mod.exists():
        _pass("cv-module-exists")
    else:
        _fail("cv-module-exists", "create src/spy_v2/cv.py")
        return

    test_path = REPO_ROOT / "tests" / "test_cv_walk_forward.py"
    if test_path.exists():
        _pass("test-cv-walk-forward-exists")
        _run_pytest(str(test_path), min_passed=6, label="test-cv-walk-forward")
    else:
        _fail("test-cv-walk-forward-exists", "create tests/test_cv_walk_forward.py")

    splits_json = (
        sorted((REPO_ROOT / "data" / "splits").glob("walk_forward_*.json"))
        if (REPO_ROOT / "data" / "splits").exists()
        else []
    )
    if splits_json:
        _pass("walk-forward-splits-json-exists", splits_json[-1].name)
        try:
            folds = json.loads(splits_json[-1].read_text(encoding="utf-8"))
            fold_list = folds if isinstance(folds, list) else folds.get("folds", [])
            n = len(fold_list)
            if 12 <= n <= 18:
                _pass("walk-forward-fold-count", f"{n} folds (12–18 range)")
            else:
                _warn("walk-forward-fold-count", f"{n} folds (expected 12–18)")
        except Exception as exc:
            _warn("walk-forward-splits-json-check", str(exc))
    else:
        _warn("walk-forward-splits-json-exists", "not yet generated")


def verify_e2() -> None:
    global _current_task
    _current_task = "E2"
    print("\n=== Task E2: Fold-safe preprocessing ===")

    pp_mod = REPO_ROOT / "src" / "spy_v2" / "preprocessing.py"
    if pp_mod.exists():
        _pass("preprocessing-module-exists")
    else:
        _fail("preprocessing-module-exists", "create src/spy_v2/preprocessing.py")
        return

    test_path = REPO_ROOT / "tests" / "test_preprocessing.py"
    if test_path.exists():
        _pass("test-preprocessing-exists")
        _run_pytest(str(test_path), min_passed=5, label="test-preprocessing")
    else:
        _fail("test-preprocessing-exists", "create tests/test_preprocessing.py")

    text = pp_mod.read_text(encoding="utf-8")
    for keyword in ("fit", "transform"):
        if keyword in text:
            _pass(f"preprocessing-has-{keyword}")
        else:
            _fail(f"preprocessing-has-{keyword}", f"'{keyword}' not found in preprocessing.py")

    if "train" in text.lower():
        _pass("preprocessing-fit-on-train-documented")
    else:
        _warn("preprocessing-fit-on-train-documented")


def verify_e3() -> None:
    global _current_task
    _current_task = "E3"
    print("\n=== Task E3: Model wrappers and grids ===")

    import yaml  # noqa: PLC0415

    models_mod = REPO_ROOT / "src" / "spy_v2" / "models.py"
    if not models_mod.exists():
        _fail("models-module-exists")
        return

    text = models_mod.read_text(encoding="utf-8")
    if 'NotImplementedError("Module models is implemented in Phase' in text:
        _fail("models-module-implemented", "still a Phase stub")
        return
    _pass("models-module-implemented")

    for symbol in ("fit", "predict_proba"):
        if symbol in text:
            _pass(f"models-has-{symbol}")
        else:
            _fail(f"models-has-{symbol}")

    test_path = REPO_ROOT / "tests" / "test_models.py"
    if test_path.exists():
        _pass("test-models-exists")
        _run_pytest(str(test_path), min_passed=5, label="test-models")
    else:
        _fail("test-models-exists", "create tests/test_models.py")

    # Grid count checks via config/models.yaml
    models_path = REPO_ROOT / "config" / "models.yaml"
    if models_path.exists():
        try:
            models_cfg = yaml.safe_load(models_path.read_text(encoding="utf-8"))
            for model_key, expected_count, label in [
                ("logistic_regression", 15, "lr-grid-15"),
                ("random_forest", 18, "rf-grid-18"),
                ("lightgbm", 24, "lgb-grid-24"),
            ]:
                grid = models_cfg.get(model_key, {}).get("param_grid", {})
                count = _count_grid_combos(grid)
                if count == expected_count:
                    _pass(f"e3-{label}")
                else:
                    _fail(f"e3-{label}", f"expected {expected_count}, got {count}")
        except Exception as exc:
            _fail("e3-models-grid-check", str(exc))


def verify_e4() -> None:
    global _current_task
    _current_task = "E4"
    print("\n=== Task E4: Inner-CV tuning ===")

    for mod_name in ("thresholding", "experiments"):
        mod_path = REPO_ROOT / "src" / "spy_v2" / f"{mod_name}.py"
        if mod_path.exists():
            stub_str = f'NotImplementedError("Module {mod_name} is implemented in Phase'
            if stub_str not in mod_path.read_text(encoding="utf-8"):
                _pass(f"{mod_name}-module-implemented")
            else:
                _fail(f"{mod_name}-module-implemented", "still a Phase stub")
        else:
            _fail(f"{mod_name}-module-exists")

    test_path = REPO_ROOT / "tests" / "test_inner_tuning.py"
    if test_path.exists():
        _pass("test-inner-tuning-exists")
        _run_pytest(str(test_path), min_passed=4, label="test-inner-tuning")
    else:
        _fail("test-inner-tuning-exists")

    # Check tie-breaker logic is present
    for mod in ("thresholding", "experiments"):
        mod_path = REPO_ROOT / "src" / "spy_v2" / f"{mod}.py"
        if mod_path.exists():
            text = mod_path.read_text(encoding="utf-8")
            if "drawdown" in text or "turnover" in text or "complexity" in text:
                _pass(f"{mod}-has-tiebreaker-logic")
                break
    else:
        _warn("tiebreaker-logic-present", "check thresholding.py or experiments.py")


def verify_e5() -> None:
    global _current_task
    _current_task = "E5"
    print("\n=== Task E5: OOS prediction assembly ===")

    script = REPO_ROOT / "scripts" / "run_walk_forward_predictions.py"
    if script.exists():
        _pass("run-walk-forward-predictions-script-exists")
    else:
        _fail("run-walk-forward-predictions-script-exists")

    test_path = REPO_ROOT / "tests" / "test_prediction_assembly.py"
    if test_path.exists():
        _pass("test-prediction-assembly-exists")
        _run_pytest(str(test_path), min_passed=4, label="test-prediction-assembly")
    else:
        _fail("test-prediction-assembly-exists")

    phase_e_results = REPO_ROOT / "data" / "results" / "phase_e"
    pred_files = sorted(phase_e_results.glob("predictions_*.parquet")) if phase_e_results.exists() else []
    if pred_files:
        _pass("oos-predictions-parquet-exists", f"{len(pred_files)} file(s)")
        try:
            df = pd.read_parquet(pred_files[-1])
            required_cols = {"date", "y_true", "p_up", "model", "feature_set", "fold_id"}
            missing = required_cols - set(df.columns)
            if not missing:
                _pass("oos-predictions-required-columns")
            else:
                _fail("oos-predictions-required-columns", f"missing: {missing}")
        except Exception as exc:
            _warn("oos-predictions-check", str(exc))
    else:
        _warn(
            "oos-predictions-parquet-exists",
            "not yet generated — run: python scripts/run_walk_forward_predictions.py",
        )


def verify_e6() -> None:
    global _current_task
    _current_task = "E6"
    print("\n=== Task E6: Backtests and nulls ===")

    script = REPO_ROOT / "scripts" / "run_phase_e_backtests.py"
    if script.exists():
        _pass("run-phase-e-backtests-script-exists")
    else:
        _fail("run-phase-e-backtests-script-exists")

    test_path = REPO_ROOT / "tests" / "test_phase_e_backtests.py"
    if test_path.exists():
        _pass("test-phase-e-backtests-exists")
        _run_pytest(str(test_path), min_passed=4, label="test-phase-e-backtests")
    else:
        _fail("test-phase-e-backtests-exists")

    phase_e_results = REPO_ROOT / "data" / "results" / "phase_e"
    bt_dir = phase_e_results / "backtests" if phase_e_results.exists() else None
    if bt_dir and bt_dir.exists() and any(bt_dir.iterdir()):
        _pass("phase-e-backtest-artifacts-exist")
    else:
        _warn(
            "phase-e-backtest-artifacts-exist",
            "not yet generated — run: python scripts/run_phase_e_backtests.py",
        )

    cmp_dir = phase_e_results / "comparisons" if phase_e_results.exists() else None
    if cmp_dir and cmp_dir.exists() and any(cmp_dir.iterdir()):
        _pass("phase-e-comparison-artifacts-exist")
    else:
        _warn("phase-e-comparison-artifacts-exist", "not yet generated")


def verify_e7() -> None:
    global _current_task
    _current_task = "E7"
    print("\n=== Task E7: Experiment matrix runner ===")

    script = REPO_ROOT / "scripts" / "run_experiment_matrix.py"
    if script.exists():
        _pass("run-experiment-matrix-script-exists")
    else:
        _fail("run-experiment-matrix-script-exists")

    test_path = REPO_ROOT / "tests" / "test_experiment_matrix.py"
    if test_path.exists():
        _pass("test-experiment-matrix-exists")
        _run_pytest(str(test_path), min_passed=4, label="test-experiment-matrix")
    else:
        _fail("test-experiment-matrix-exists")

    phase_e_results = REPO_ROOT / "data" / "results" / "phase_e"
    matrix_dirs = sorted(phase_e_results.glob("matrix_*/")) if phase_e_results.exists() else []
    if matrix_dirs:
        latest = matrix_dirs[-1]
        _pass("experiment-matrix-run-dir-exists", latest.name)
        manifest = latest / "manifest.json"
        summary = latest / "summary.csv"
        if manifest.exists():
            _pass("experiment-matrix-manifest-exists")
        else:
            _fail("experiment-matrix-manifest-exists")
        if summary.exists():
            _pass("experiment-matrix-summary-csv-exists")
        else:
            _fail("experiment-matrix-summary-csv-exists")
        # Reddit must not appear in any active headline cell
        em_path = REPO_ROOT / "config" / "experiment_matrix.yaml"
        if em_path.exists():
            try:
                import yaml  # noqa: PLC0415

                em = yaml.safe_load(em_path.read_text(encoding="utf-8"))
                reddit_active = [
                    c
                    for c in em.get("cells", [])
                    if "reddit" in c.get("feature_set", "").lower() and c.get("status") == "active"
                ]
                if not reddit_active:
                    _pass("no-reddit-in-active-headline-cells")
                else:
                    _fail(
                        "no-reddit-in-active-headline-cells",
                        f"{len(reddit_active)} reddit cells active",
                    )
            except Exception as exc:
                _warn("reddit-check", str(exc))
    else:
        _warn(
            "experiment-matrix-run-dir-exists",
            "not yet generated — run: python scripts/run_experiment_matrix.py",
        )


def verify_e8() -> None:
    global _current_task
    _current_task = "E8"
    print("\n=== Task E8: Cross-fitted isotonic calibration ===")

    script = REPO_ROOT / "scripts" / "run_calibration_ablation.py"
    if script.exists():
        _pass("run-calibration-ablation-script-exists")
    else:
        _fail("run-calibration-ablation-script-exists")

    test_path = REPO_ROOT / "tests" / "test_calibration_ablation.py"
    if test_path.exists():
        _pass("test-calibration-ablation-exists")
        _run_pytest(str(test_path), min_passed=4, label="test-calibration-ablation")
    else:
        _fail("test-calibration-ablation-exists")

    report = REPO_ROOT / "reports" / "phase_e_calibration.md"
    if report.exists():
        _pass("phase-e-calibration-report-exists")
    else:
        _warn("phase-e-calibration-report-exists", "not yet generated")

    # Check calibration script has cross-fitted isotonic (not full-data fitting)
    if script.exists():
        text = script.read_text(encoding="utf-8")
        for term in ("isotonic", "IsotonicRegression", "cross_val"):
            if term in text:
                _pass(f"calibration-has-{term.lower().replace('_','')}")
                break
        else:
            _warn("calibration-isotonic-present", "check run_calibration_ablation.py")


def verify_e9() -> None:
    global _current_task
    _current_task = "E9"
    print("\n=== Task E9: Feature retention and interpretation ===")

    interp_mod = REPO_ROOT / "src" / "spy_v2" / "interpretation.py"
    if interp_mod.exists():
        stub_str = 'NotImplementedError("Module interpretation is implemented in Phase'
        if stub_str not in interp_mod.read_text(encoding="utf-8"):
            _pass("interpretation-module-implemented")
        else:
            _fail("interpretation-module-implemented", "still a Phase stub")
    else:
        _fail("interpretation-module-exists")

    script = REPO_ROOT / "scripts" / "run_feature_importance.py"
    if script.exists():
        _pass("run-feature-importance-script-exists")
    else:
        _fail("run-feature-importance-script-exists")

    test_path = REPO_ROOT / "tests" / "test_interpretation.py"
    if test_path.exists():
        _pass("test-interpretation-exists")
        _run_pytest(str(test_path), min_passed=4, label="test-interpretation")
    else:
        _fail("test-interpretation-exists")

    # Interpretation config must remain locked
    interp_path = REPO_ROOT / "config" / "interpretation.yaml"
    interp_hash_path = REPO_ROOT / "config" / "interpretation.yaml.sha256"
    if interp_path.exists() and interp_hash_path.exists():
        import hashlib  # noqa: PLC0415

        actual = hashlib.sha256(interp_path.read_bytes()).hexdigest()
        expected = interp_hash_path.read_text(encoding="utf-8").strip()
        if actual == expected:
            _pass("interpretation-config-still-locked", actual[:16])
        else:
            _fail(
                "interpretation-config-still-locked",
                "hash changed after E0 — methodology violation",
            )
    else:
        _warn("interpretation-config-lock-check", "hash file not found")

    report = REPO_ROOT / "reports" / "phase_e_feature_importance.md"
    if report.exists():
        _pass("phase-e-feature-importance-report-exists")
    else:
        _warn("phase-e-feature-importance-report-exists", "not yet generated")


def verify_e10() -> None:
    global _current_task
    _current_task = "E10"
    print("\n=== Task E10: Winner selection and no-deployment branch ===")

    # ---- final_model_spec.yaml ----
    fms_path = REPO_ROOT / "config" / "final_model_spec.yaml"
    if not fms_path.exists():
        _fail("final-model-spec-yaml-exists")
    else:
        _pass("final-model-spec-yaml-exists")
        try:
            import yaml  # noqa: PLC0415

            fms = yaml.safe_load(fms_path.read_text(encoding="utf-8"))
            if "deployment_status" in fms:
                _pass("final-model-spec-deployment-status-present", fms["deployment_status"])
            else:
                _fail("final-model-spec-deployment-status-present")
            if "winner_selected_before_holdout" in fms:
                flag = fms["winner_selected_before_holdout"]
                if flag is True:
                    _pass("winner-selected-before-holdout")
                else:
                    _fail("winner-selected-before-holdout", f"got {flag!r}")
            else:
                _fail("winner-selected-before-holdout-key-present")
        except Exception as exc:
            _fail("final-model-spec-check", str(exc))

    # ---- model_selection_decision.json ----
    msd_path = REPO_ROOT / "data" / "results" / "phase_e" / "model_selection_decision.json"
    if not msd_path.exists():
        _fail("model-selection-decision-json-exists")
    else:
        _pass("model-selection-decision-json-exists")
        try:
            msd = json.loads(msd_path.read_text(encoding="utf-8"))
            for key in ("deployment_status", "selected_model_id", "selection_criteria_met"):
                if key in msd:
                    _pass(f"model-selection-has-{key}")
                else:
                    _fail(f"model-selection-has-{key}")
        except Exception as exc:
            _fail("model-selection-decision-check", str(exc))

    # ---- validation report ----
    report = REPO_ROOT / "reports" / "phase_e_validation_report.md"
    if report.exists():
        _pass("phase-e-validation-report-exists")
    else:
        _fail("phase-e-validation-report-exists")

    # ---- holdout still untouched ----
    holdout_log = REPO_ROOT / "data" / "results" / "holdout_access.log"
    if holdout_log.exists():
        entries = [
            ln for ln in holdout_log.read_text(encoding="utf-8").splitlines() if ln.strip() and "final_holdout" in ln
        ]
        if not entries:
            _pass("holdout-access-log-empty-through-e10")
        else:
            _fail("holdout-access-log-empty-through-e10", "holdout was accessed before Phase F")
    else:
        _pass("holdout-access-log-empty-through-e10")


# ---------------------------------------------------------------------------
# Phase F verifiers
# ---------------------------------------------------------------------------


def verify_f0() -> None:
    global _current_task
    _current_task = "F0"

    report = REPO_ROOT / "reports" / "phase_f_pre_holdout_audit.md"
    if report.exists():
        _pass("phase-f-pre-holdout-audit-exists", report.name)
        text = report.read_text(encoding="utf-8")
        if "AI disclosure" in text or "ai_disclosure" in text.lower() or "AI Disclosure" in text:
            _pass("pre-holdout-audit-has-ai-disclosure-placeholder")
        else:
            _warn(
                "pre-holdout-audit-has-ai-disclosure-placeholder",
                "AI disclosure placeholder not found in pre-holdout audit report",
            )
    else:
        _fail("phase-f-pre-holdout-audit-exists", "run: python scripts/run_phase_f_pre_audit.py")

    holdout_log = REPO_ROOT / "data" / "results" / "holdout_access.log"
    if holdout_log.exists():
        entries = [
            ln for ln in holdout_log.read_text(encoding="utf-8").splitlines() if ln.strip() and "final_holdout" in ln
        ]
        if not entries:
            _pass("f0-holdout-log-still-empty")
        else:
            _warn(
                "f0-holdout-log-still-empty",
                f"{len(entries)} final_holdout entries found (expected 0 at F0)",
            )
    else:
        _pass("f0-holdout-log-still-empty")


def verify_f1() -> None:
    global _current_task
    _current_task = "F1"

    freeze_path = REPO_ROOT / "state" / "final_model_freeze.json"
    if freeze_path.exists():
        _pass("final-model-freeze-json-exists", freeze_path.name)
        try:
            data = json.loads(freeze_path.read_text(encoding="utf-8"))
            for key in ("deployment_status", "deployment_confidence", "holdout_mode"):
                if key in data:
                    _pass(f"freeze-has-{key}", str(data[key]))
                else:
                    _fail(f"freeze-has-{key}", f"missing key '{key}' in final_model_freeze.json")
            valid_conf = {"high", "medium", "low_audit"}
            if data.get("deployment_confidence") in valid_conf:
                _pass("freeze-confidence-valid", data["deployment_confidence"])
            else:
                _fail("freeze-confidence-valid", f"deployment_confidence must be one of {valid_conf}")
        except Exception as exc:
            _fail("final-model-freeze-json-parseable", str(exc))
    else:
        _fail("final-model-freeze-json-exists", "run: python scripts/run_phase_f_freeze.py")

    freeze_report = REPO_ROOT / "reports" / "final_model_freeze.md"
    if freeze_report.exists():
        _pass("final-model-freeze-report-exists")
    else:
        _fail("final-model-freeze-report-exists", "missing reports/final_model_freeze.md")

    test_path = REPO_ROOT / "tests" / "test_final_model_freeze.py"
    if test_path.exists():
        _pass("test-final-model-freeze-exists")
        _run_pytest(str(test_path), min_passed=3, label="test-final-model-freeze")
    else:
        _fail("test-final-model-freeze-exists", "create tests/test_final_model_freeze.py")


def verify_f2() -> None:
    global _current_task
    _current_task = "F2"

    fh_module = REPO_ROOT / "src" / "spy_v2" / "final_holdout.py"
    if fh_module.exists():
        _pass("final-holdout-module-exists")
        text = fh_module.read_text(encoding="utf-8")
        if "look_once" in text:
            _pass("final-holdout-uses-look-once")
        else:
            _fail("final-holdout-uses-look-once", "final_holdout.py must use @look_once decorator")
        if "holdout_access.lock" in text or "holdout_access_lock" in text:
            _pass("final-holdout-uses-lock-file")
        else:
            _warn(
                "final-holdout-uses-lock-file",
                "holdout_access.lock not referenced in final_holdout.py",
            )
    else:
        _fail("final-holdout-module-exists", "create src/spy_v2/final_holdout.py")

    script = REPO_ROOT / "scripts" / "run_final_holdout.py"
    if script.exists():
        _pass("run-final-holdout-script-exists")
    else:
        _fail("run-final-holdout-script-exists", "create scripts/run_final_holdout.py")

    fh_dir = REPO_ROOT / "data" / "results" / "final_holdout"
    for artifact in ("final_holdout_backtest.parquet", "final_holdout.meta.json"):
        p = fh_dir / artifact if fh_dir.exists() else None
        if p and p.exists():
            _pass(f"final-holdout-artifact-{artifact}")
        else:
            _fail(f"final-holdout-artifact-{artifact}", "run: python scripts/run_final_holdout.py")

    meta_path = fh_dir / "final_holdout.meta.json" if fh_dir and fh_dir.exists() else None
    if meta_path and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            for key in (
                "holdout_mode",
                "audit_only",
                "deployment_claim_allowed",
                "ml_predictions_exist",
            ):
                if key in meta:
                    _pass(f"holdout-meta-has-{key}", str(meta[key]))
                else:
                    _fail(f"holdout-meta-has-{key}", f"missing '{key}' in final_holdout.meta.json")
        except Exception as exc:
            _fail("holdout-meta-parseable", str(exc))

    lock_path = REPO_ROOT / "state" / "holdout_access.lock"
    if lock_path.exists():
        _pass("holdout-access-lock-exists")
    else:
        _fail("holdout-access-lock-exists", "run: python scripts/run_final_holdout.py")

    test_path = REPO_ROOT / "tests" / "test_final_holdout.py"
    if test_path.exists():
        _pass("test-final-holdout-exists")
        _run_pytest(str(test_path), min_passed=3, label="test-final-holdout")
    else:
        _fail("test-final-holdout-exists", "create tests/test_final_holdout.py")


def verify_f3() -> None:
    global _current_task
    _current_task = "F3"

    script = REPO_ROOT / "scripts" / "run_final_comparison.py"
    if script.exists():
        _pass("run-final-comparison-script-exists")
    else:
        _fail("run-final-comparison-script-exists", "create scripts/run_final_comparison.py")

    fh_dir = REPO_ROOT / "data" / "results" / "final_holdout"
    cmp_path = fh_dir / "final_comparison.json" if fh_dir.exists() else None
    if cmp_path and cmp_path.exists():
        _pass("final-comparison-json-exists")
        try:
            data = json.loads(cmp_path.read_text(encoding="utf-8"))
            for key in ("holdout_mode", "deployment_claim_allowed"):
                if key in data:
                    _pass(f"comparison-has-{key}", str(data[key]))
                else:
                    _warn(f"comparison-has-{key}", f"missing '{key}' in final_comparison.json")
        except Exception as exc:
            _fail("final-comparison-parseable", str(exc))
    else:
        _fail("final-comparison-json-exists", "run: python scripts/run_final_comparison.py")

    report = REPO_ROOT / "reports" / "final_comparison_summary.md"
    if report.exists():
        _pass("final-comparison-report-exists")
    else:
        _fail("final-comparison-report-exists", "run: python scripts/run_final_comparison.py")


def verify_f4() -> None:
    global _current_task
    _current_task = "F4"

    script = REPO_ROOT / "scripts" / "run_final_sensitivity.py"
    if script.exists():
        _pass("run-final-sensitivity-script-exists")
    else:
        _fail("run-final-sensitivity-script-exists", "create scripts/run_final_sensitivity.py")

    fh_dir = REPO_ROOT / "data" / "results" / "final_holdout"
    csv_path = fh_dir / "sensitivity_summary.csv" if fh_dir.exists() else None
    if csv_path and csv_path.exists():
        _pass("sensitivity-summary-csv-exists")
        try:
            df = pd.read_csv(csv_path)
            n = len(df)
            if n == 108:
                _pass("sensitivity-has-108-cells", f"{n} rows")
            elif n > 0:
                _warn("sensitivity-has-108-cells", f"{n} rows (expected 108)")
            else:
                _fail("sensitivity-has-108-cells", "sensitivity_summary.csv is empty")
        except Exception as exc:
            _fail("sensitivity-csv-readable", str(exc))
    else:
        _fail("sensitivity-summary-csv-exists", "run: python scripts/run_final_sensitivity.py")

    report = REPO_ROOT / "reports" / "final_sensitivity.md"
    if report.exists():
        _pass("final-sensitivity-report-exists")
    else:
        _fail("final-sensitivity-report-exists", "run: python scripts/run_final_sensitivity.py")


def verify_f5() -> None:
    global _current_task
    _current_task = "F5"

    script = REPO_ROOT / "scripts" / "run_final_regime_analysis.py"
    if script.exists():
        _pass("run-final-regime-analysis-script-exists")
    else:
        _fail("run-final-regime-analysis-script-exists", "create scripts/run_final_regime_analysis.py")

    fh_dir = REPO_ROOT / "data" / "results" / "final_holdout"
    metrics_path = fh_dir / "regime_metrics.json" if fh_dir.exists() else None
    if metrics_path and metrics_path.exists():
        _pass("regime-metrics-json-exists")
    else:
        _fail("regime-metrics-json-exists", "run: python scripts/run_final_regime_analysis.py")

    report = REPO_ROOT / "reports" / "final_regime_analysis.md"
    if report.exists():
        _pass("final-regime-analysis-report-exists")
        text = report.read_text(encoding="utf-8")
        if "Supplementary validation-period regime evidence" in text or "validation-period" in text.lower():
            _pass("regime-report-separates-validation")
        else:
            _warn(
                "regime-report-separates-validation",
                "Phase E validation regime results should be in a clearly separated subsection",
            )
    else:
        _fail(
            "final-regime-analysis-report-exists",
            "run: python scripts/run_final_regime_analysis.py",
        )


def verify_f6() -> None:
    global _current_task
    _current_task = "F6"

    report_md = REPO_ROOT / "reports" / "final_report.md"
    if report_md.exists():
        _pass("final-report-md-exists")
        text = report_md.read_text(encoding="utf-8")
        required_sections = [
            "Abstract",
            "Introduction",
            "Research",
            "Literature",
            "Data",
            "Methodology",
            "Validation",
            "Results",
            "Robustness",
            "Discussion",
            "Recommendation",
            "Limitation",
            "Conclusion",
            "References",
        ]
        for sec in required_sections:
            if sec.lower() in text.lower():
                _pass(f"report-has-{sec.lower()}-section")
            else:
                _warn(
                    f"report-has-{sec.lower()}-section",
                    f"section '{sec}' not found in final_report.md",
                )
        if "AI" in text and ("disclosure" in text.lower() or "tool" in text.lower()):
            _pass("report-has-ai-disclosure")
        else:
            _fail(
                "report-has-ai-disclosure",
                "AI disclosure is unconditional — add AI disclosure section",
            )
    else:
        _fail("final-report-md-exists", "run: python scripts/render_final_report.py")

    report_docx = REPO_ROOT / "reports" / "final_report.docx"
    if report_docx.exists():
        _pass("final-report-docx-exists")
    else:
        _warn("final-report-docx-exists", "run: python scripts/render_final_report.py (needs pandoc)")

    bib = REPO_ROOT / "references.bib"
    if bib.exists():
        _pass("references-bib-exists")
    else:
        _fail("references-bib-exists", "create references.bib")


def verify_f7() -> None:
    global _current_task
    _current_task = "F7"

    poster_src = REPO_ROOT / "presentation" / "poster_source.md"
    if poster_src.exists():
        _pass("poster-source-exists")
        text = poster_src.read_text(encoding="utf-8")
        for section in ("problem", "data", "method", "result", "recommendation", "limitation"):
            if section.lower() in text.lower():
                _pass(f"poster-has-{section}")
            else:
                _warn(f"poster-has-{section}", f"poster_source.md missing '{section}' section")
    else:
        _fail("poster-source-exists", "create presentation/poster_source.md")

    notes = REPO_ROOT / "presentation" / "poster_defense_notes.md"
    if notes.exists():
        _pass("poster-defense-notes-exists")
    else:
        _fail("poster-defense-notes-exists", "create presentation/poster_defense_notes.md")

    poster_pdf = REPO_ROOT / "presentation" / "poster.pdf"
    if poster_pdf.exists():
        _pass("poster-pdf-exists")
    else:
        _warn("poster-pdf-exists", "run: python scripts/render_poster_assets.py (needs pandoc/latex)")


def verify_f8() -> None:
    global _current_task
    _current_task = "F8"

    for fname in ("README.md", "REPRODUCIBILITY.md", "METHODOLOGY_AUDIT.md", "DEFENSE_QA.md"):
        p = REPO_ROOT / fname
        if p.exists():
            _pass(f"{fname.lower().replace('.md','').replace('_','-')}-exists")
        else:
            _fail(f"{fname.lower().replace('.md','').replace('_','-')}-exists", f"create {fname}")

    qa_path = REPO_ROOT / "DEFENSE_QA.md"
    if qa_path.exists():
        text = qa_path.read_text(encoding="utf-8")
        # Count question marks as proxy for question count
        n_questions = text.count("?")
        if n_questions >= 20:
            _pass("defense-qa-has-20-questions", f"{n_questions} questions found")
        else:
            _fail("defense-qa-has-20-questions", f"only {n_questions} questions found (need ≥ 20)")

    audit_path = REPO_ROOT / "METHODOLOGY_AUDIT.md"
    if audit_path.exists():
        text = audit_path.read_text(encoding="utf-8")
        for keyword in ("look_once", "holdout_access.lock", "leakage", "interpretation"):
            if keyword.lower() in text.lower():
                _pass(f"audit-mentions-{keyword.replace('_','-').replace('.','')}")
            else:
                _warn(
                    f"audit-mentions-{keyword.replace('_','-').replace('.','')}",
                    f"METHODOLOGY_AUDIT.md should mention '{keyword}'",
                )

    repro_report = REPO_ROOT / "reports" / "final_reproducibility_check.md"
    if repro_report.exists():
        _pass("final-reproducibility-check-report-exists")
    else:
        _warn(
            "final-reproducibility-check-report-exists",
            "create reports/final_reproducibility_check.md",
        )


def verify_f9() -> None:
    global _current_task
    _current_task = "F9"

    gate_report = REPO_ROOT / "reports" / "phase_f_final_gate.md"
    if gate_report.exists():
        _pass("phase-f-final-gate-report-exists")
        text = gate_report.read_text(encoding="utf-8")
        valid_conclusions = [
            "ml outperforms",
            "ml matches",
            "ml underperforms",
            "no ml deployment",
            "diagnostic_challenger",
            "inconclusive",
        ]
        if any(c in text.lower() for c in valid_conclusions):
            _pass("final-gate-has-valid-conclusion")
        else:
            _warn(
                "final-gate-has-valid-conclusion",
                "gate report should state one of the allowed final conclusions",
            )
    else:
        _fail("phase-f-final-gate-report-exists", "create reports/phase_f_final_gate.md")

    # Check all required Phase F artifacts exist
    fh_dir = REPO_ROOT / "data" / "results" / "final_holdout"
    required_artifacts = [
        fh_dir / "final_holdout_backtest.parquet",
        fh_dir / "final_comparison.json",
        fh_dir / "sensitivity_summary.csv",
        fh_dir / "regime_metrics.json",
        REPO_ROOT / "reports" / "final_report.md",
        REPO_ROOT / "presentation" / "poster_source.md",
        REPO_ROOT / "DEFENSE_QA.md",
        REPO_ROOT / "METHODOLOGY_AUDIT.md",
        REPO_ROOT / "state" / "final_model_freeze.json",
        REPO_ROOT / "state" / "holdout_access.lock",
    ]
    missing = [str(p.relative_to(REPO_ROOT)) for p in required_artifacts if not p.exists()]
    if not missing:
        _pass("final-gate-all-artifacts-present")
    else:
        _fail("final-gate-all-artifacts-present", f"missing: {', '.join(missing[:4])}")

    holdout_log = REPO_ROOT / "data" / "results" / "holdout_access.log"
    if holdout_log.exists():
        entries = [
            ln for ln in holdout_log.read_text(encoding="utf-8").splitlines() if ln.strip() and "final_holdout" in ln
        ]
        if len(entries) == 1:
            _pass("holdout-accessed-exactly-once", "1 entry in access log")
        elif len(entries) == 0:
            _fail("holdout-accessed-exactly-once", "holdout has not been accessed (run F2)")
        else:
            _warn(
                "holdout-accessed-exactly-once",
                f"{len(entries)} entries (expected 1, override used)",
            )
    else:
        _fail("holdout-accessed-exactly-once", "holdout_access.log not found")


# ---------------------------------------------------------------------------
# V3 Phase A3 task verifiers
# ---------------------------------------------------------------------------


def task_a3_config() -> None:
    global _current_task
    _current_task = "A3-config"
    print("\n=== Task A3-config: V3 config files ===")

    v3_config_dir = REPO_ROOT / "config" / "v3"
    for fname in ["data.yaml", "splits.yaml", "costs.yaml", "strategy.yaml"]:
        p = v3_config_dir / fname
        if p.exists():
            _pass(f"config-v3-{fname}-exists")
        else:
            _fail(f"config-v3-{fname}-exists", f"missing: {p}")

    try:
        from spy_v2.config import load_config

        cfg = load_config(v3_config_dir)
        _pass("config-v3-loads")
        if str(cfg.data.window_start) == "2002-11-13":
            _pass("config-v3-window-start-correct")
        else:
            _fail("config-v3-window-start-correct", f"expected 2002-11-13 got {cfg.data.window_start}")
        if str(cfg.data.holdout_start) == "2017-01-01":
            _pass("config-v3-holdout-start-correct")
        else:
            _fail("config-v3-holdout-start-correct", f"expected 2017-01-01 got {cfg.data.holdout_start}")
        if cfg.data.allow_yfinance_move:
            _pass("config-v3-allow-yfinance-move-true")
        else:
            _fail("config-v3-allow-yfinance-move-true", "allow_yfinance_move should be True in V3 config")
    except Exception as exc:
        _fail("config-v3-loads", str(exc))


def task_a3_scripts() -> None:
    global _current_task
    _current_task = "A3-scripts"
    print("\n=== Task A3-scripts: --config flag in pipeline scripts ===")

    for script in ["ingest_raw.py", "build_clean.py", "build_splits.py"]:
        p = REPO_ROOT / "scripts" / script
        content = p.read_text(encoding="utf-8") if p.exists() else ""
        if "--config" in content:
            _pass(f"{script}-has-config-flag")
        else:
            _fail(f"{script}-has-config-flag")


def task_a3_data_v3() -> None:
    global _current_task
    _current_task = "A3-data-v3"
    print("\n=== Task A3-data-v3: src/spy_v2/data_v3.py ===")

    data_v3 = REPO_ROOT / "src" / "spy_v2" / "data_v3.py"
    if not data_v3.exists():
        _fail("data-v3-py-exists")
        return
    _pass("data-v3-py-exists")

    content = data_v3.read_text(encoding="utf-8")
    for sym in [
        "build_clean_panel_v3",
        "write_clean_panel_v3",
        "load_clean_panel_v3",
        "load_final_holdout_panel_v3",
        "_V3_COLUMN_ORDER",
    ]:
        if sym in content:
            _pass(f"data-v3-has-{sym}")
        else:
            _fail(f"data-v3-has-{sym}")

    if "uso_close" not in content:
        _pass("data-v3-no-uso-column")
    else:
        _fail("data-v3-no-uso-column", "uso_close found in data_v3.py")

    for col in ["qqq_close", "oil_close", "move_close"]:
        if col in content:
            _pass(f"data-v3-has-{col}")
        else:
            _fail(f"data-v3-has-{col}")


def task_a3_integrity() -> None:
    global _current_task
    _current_task = "A3-integrity"
    print("\n=== Task A3-integrity: holdout_access_v3.log ===")

    v3_log = REPO_ROOT / "data" / "results" / "holdout_access_v3.log"
    v2_log = REPO_ROOT / "data" / "results" / "holdout_access.log"

    if v3_log.exists():
        _pass("holdout-access-v3-log-exists")
        content = v3_log.read_text(encoding="utf-8").strip()
        if content == "":
            _pass("holdout-access-v3-log-empty")
        else:
            _fail("holdout-access-v3-log-empty", f"unexpected content: {content[:100]}")
    else:
        _fail("holdout-access-v3-log-exists")

    if v2_log.exists():
        records = [ln for ln in v2_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(records) == 1:
            _pass("holdout-access-v2-log-unchanged (1 record)")
        else:
            _fail("holdout-access-v2-log-unchanged", f"expected 1 record, got {len(records)}")
    else:
        _warn("holdout-access-v2-log-exists", "V2 log missing — run V2 pipeline first")


def task_a3_pipeline() -> None:
    global _current_task
    _current_task = "A3-pipeline"
    print("\n=== Task A3-pipeline: V3 raw snapshots, clean panel, splits ===")

    # Raw snapshots (WARN if not yet run — pipeline hasn't been run yet)
    for sym in ["SPY", "^VIX", "QQQ", "CL=F", "TLT", "^MOVE"]:
        snap_dir = REPO_ROOT / "data" / "raw" / "yfinance" / sym
        if snap_dir.exists() and any(snap_dir.glob("*.parquet")):
            _pass(f"raw-snapshot-{sym}")
        else:
            _warn(f"raw-snapshot-{sym}", "not yet run — execute: python scripts/ingest_raw.py --config v3")

    fred_dir = REPO_ROOT / "data" / "raw" / "fred" / "DGS10"
    if fred_dir.exists() and any(fred_dir.glob("*.parquet")):
        _pass("raw-snapshot-DGS10")
    else:
        _warn("raw-snapshot-DGS10", "not yet run")

    # Clean panel
    clean_dir = REPO_ROOT / "data" / "clean" / "v3"
    panels = list(clean_dir.glob("panel_*.parquet")) if clean_dir.exists() else []
    if panels:
        _pass(f"clean-panel-v3-exists ({panels[0].name})")
        try:
            import pyarrow.parquet as pq

            tbl = pq.read_table(panels[0])
            rows = tbl.num_rows
            cols = tbl.num_columns - 1  # exclude 'date'
            if 3400 <= rows <= 3700:
                _pass(f"clean-panel-v3-rows-in-range ({rows})")
            else:
                _fail("clean-panel-v3-rows-in-range", f"expected 3400-3700 got {rows}")
            if cols == 15:
                _pass("clean-panel-v3-15-columns")
            else:
                _fail("clean-panel-v3-15-columns", f"expected 15 got {cols}")
        except Exception as e:
            _warn("clean-panel-v3-readable", str(e))
    else:
        _warn("clean-panel-v3-exists", "not yet run — execute: python scripts/build_clean.py --config v3")

    # Splits
    splits_dir = REPO_ROOT / "data" / "splits" / "v3"
    splits = list(splits_dir.glob("*.parquet")) if splits_dir.exists() else []
    if splits:
        _pass(f"splits-v3-exist ({splits[0].name})")
    else:
        _warn("splits-v3-exist", "not yet run — execute: python scripts/build_splits.py --config v3")


# ---------------------------------------------------------------------------
# V3 Phase B3 task verifiers
# ---------------------------------------------------------------------------


def task_b3_integrity() -> None:
    global _current_task
    _current_task = "B3-integrity"
    print("\n=== Task B3-integrity: holdout logs unchanged ===")

    v3_log = REPO_ROOT / "data" / "results" / "holdout_access_v3.log"
    v2_log = REPO_ROOT / "data" / "results" / "holdout_access.log"

    if v3_log.exists():
        content = v3_log.read_text(encoding="utf-8").strip()
        if content == "":
            _pass("holdout-access-v3-log-still-empty")
        else:
            _fail("holdout-access-v3-log-still-empty", f"unexpected content: {content[:100]}")
    else:
        _fail("holdout-access-v3-log-exists")

    if v2_log.exists():
        records = [ln for ln in v2_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(records) == 1:
            _pass("holdout-access-v2-log-unchanged (1 record)")
        else:
            _fail("holdout-access-v2-log-unchanged", f"expected 1 record, got {len(records)}")
    else:
        _warn("holdout-access-v2-log-exists", "V2 log missing")


def task_b3_artifacts() -> None:
    global _current_task
    _current_task = "B3-artifacts"
    print("\n=== Task B3-artifacts: V3 null benchmark artifacts ===")

    v3_results = REPO_ROOT / "data" / "results" / "v3"
    nb_dirs = list(v3_results.glob("null_benchmarks_*")) if v3_results.exists() else []

    if not nb_dirs:
        _warn(
            "v3-null-benchmarks-dir-exists",
            "not yet run — execute: python scripts/run_null_benchmarks.py --config v3",
        )
        return

    latest = max(nb_dirs, key=lambda p: p.stat().st_mtime)
    _pass(f"v3-null-benchmarks-dir-exists ({latest.name})")

    manifest_path = latest / "manifest.json"
    if manifest_path.exists():
        _pass("v3-null-benchmarks-manifest-exists")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            _pass(f"v3-null-benchmarks-manifest-parseable ({len(manifest)} files)")
        except Exception as e:
            _fail("v3-null-benchmarks-manifest-parseable", str(e))
    else:
        _fail("v3-null-benchmarks-manifest-exists")

    comparison_path = latest / "comparison.json"
    if comparison_path.exists():
        _pass("v3-null-benchmarks-comparison-exists")
        try:
            comp = json.loads(comparison_path.read_text(encoding="utf-8"))
            _pass(f"v3-null-benchmarks-comparison-parseable (keys: {list(comp.keys())[:4]})")
        except Exception as e:
            _fail("v3-null-benchmarks-comparison-parseable", str(e))
    else:
        _fail("v3-null-benchmarks-comparison-exists")

    for name in ["buy_and_hold", "vol_target_BH", "persistence_5d"]:
        p = latest / "results" / f"{name}.parquet"
        if p.exists():
            _pass(f"v3-null-benchmarks-result-{name}")
        else:
            _fail(f"v3-null-benchmarks-result-{name}")


# ---------------------------------------------------------------------------
# Phase C3 verifiers
# ---------------------------------------------------------------------------


def task_c3_config() -> None:
    global _current_task
    _current_task = "C3-config"
    print("\n=== Task C3-config: V3 regimes.yaml, feature_overrides.yaml, phase_c3_tasks.md ===")

    regimes_yaml = REPO_ROOT / "config" / "v3" / "regimes.yaml"
    if not regimes_yaml.exists():
        _fail("C3-config-regimes-yaml", "config/v3/regimes.yaml not found")
    else:
        import yaml as _yaml  # noqa: PLC0415

        data = _yaml.safe_load(regimes_yaml.read_text(encoding="utf-8"))
        try:
            val = float(data["crisis_regime"]["pre_window_peak_lookup"]["value"])
            if val <= 0:
                _fail("C3-config-regimes-yaml", f"pre_window_peak value invalid: {val}")
            else:
                _pass(f"C3-config-regimes-yaml (peak={val:.3f})")
        except (KeyError, TypeError, ValueError) as exc:
            _fail("C3-config-regimes-yaml", f"missing peak value: {exc}")

    fo_yaml = REPO_ROOT / "config" / "v3" / "feature_overrides.yaml"
    if not fo_yaml.exists():
        _fail("C3-config-feature-overrides-yaml", "config/v3/feature_overrides.yaml not found")
    else:
        _pass("C3-config-feature-overrides-yaml")

    phase_doc = REPO_ROOT / "docs" / "phase_guidelines" / "phase_c3_tasks.md"
    if not phase_doc.exists():
        _fail("C3-config-phase-doc", "docs/phase_guidelines/phase_c3_tasks.md not found")
    else:
        _pass("C3-config-phase-doc")


def task_c3_features() -> None:
    global _current_task
    _current_task = "C3-features"
    print("\n=== Task C3-features: All V3 feature contracts registered ===")

    import sys as _sys  # noqa: PLC0415

    _sys.path.insert(0, str(REPO_ROOT / "src"))
    try:
        import spy_v2.features  # noqa: F401, PLC0415
        from spy_v2.integrity import _CONTRACT_REGISTRY  # noqa: PLC0415

        expected_new_features = [
            # Technical
            "price_ma100",
            "ma40_ma100_gap",
            "ma100_ma200_gap",
            "ma40_above_ma100",
            "ma100_above_ma200",
            "bullish_ma_stack_v3",
            "bearish_ma_stack_v3",
            "return_10d",
            "bb_position",
            "ema9_cross_up_sma20",
            "ema9_cross_down_sma20",
            # Macro
            "qqq_ret_1d",
            "qqq_ret_5d",
            "qqq_dist_ma10",
            "qqq_z20",
            "qqq_vol_10",
            "oil_ret_1d",
            "oil_ret_5d",
            "oil_dist_ma10",
            "oil_z20",
            "oil_vol_10",
            # Cross-asset
            "spy_qqq_ratio",
            "spy_qqq_ratio_z20",
            # Regime V3
            "oil_spike_flag_v3",
            "risk_off_flag_v3",
            # Interactions V3
            "volume_x_oil_v3",
            "bb_width_x_move_z20",
            "return5d_x_move_z20",
            "tlt_ret1d_x_move_ret1d",
        ]
        missing = [f for f in expected_new_features if f not in _CONTRACT_REGISTRY]
        if missing:
            _fail("C3-features-contracts", f"Missing LagContracts: {missing}")
        else:
            _pass(f"C3-features-contracts ({len(expected_new_features)} V3 contracts registered)")
    except Exception as exc:
        _fail("C3-features-import", f"Import error: {exc}")


def task_c3_pipeline() -> None:
    global _current_task
    _current_task = "C3-pipeline"
    print("\n=== Task C3-pipeline: V3 feature panel shape and holdout_access_v3.log ===")

    features_dir = REPO_ROOT / "data" / "features" / "v3"
    if not features_dir.exists():
        _warn(
            "C3-pipeline-features-dir",
            "data/features/v3/ not found -- run build_features.py --config v3",
        )
        return

    parquets = sorted(features_dir.glob("features_v3_*.parquet"))
    if not parquets:
        _warn(
            "C3-pipeline-features-parquet",
            "No features_v3_*.parquet found in data/features/v3/",
        )
        return

    import pandas as _pd  # noqa: PLC0415

    fp = _pd.read_parquet(parquets[-1])
    n_rows, n_cols = fp.shape
    n_features = n_cols - 1

    if not (3200 <= n_rows <= 3700):
        _fail("C3-pipeline-row-count", f"Feature panel row count {n_rows} outside [3200, 3700]")
    else:
        _pass(f"C3-pipeline-row-count ({n_rows} rows)")

    if not (60 <= n_features <= 80):
        _warn("C3-pipeline-feature-count", f"Feature count {n_features} outside expected [60, 80]")
    else:
        _pass(f"C3-pipeline-feature-count ({n_features} features)")

    uso_cols = [c for c in fp.columns if c.startswith("uso_")]
    if uso_cols:
        _fail("C3-pipeline-no-uso-cols", f"V3 panel contains uso_ columns: {uso_cols}")
    else:
        _pass("C3-pipeline-no-uso-cols")

    v3_log = REPO_ROOT / "data" / "results" / "holdout_access_v3.log"
    if not v3_log.exists():
        _fail("C3-pipeline-holdout-log", "data/results/holdout_access_v3.log not found")
    else:
        lines = [line for line in v3_log.read_text().splitlines() if line.strip()]
        if lines:
            _fail(
                "C3-pipeline-holdout-log",
                f"holdout_access_v3.log must be empty, found {len(lines)} entries",
            )
        else:
            _pass("C3-pipeline-holdout-log (empty)")


# ---------------------------------------------------------------------------
# Phase E3 verifiers
# ---------------------------------------------------------------------------


def task_e3_config() -> None:
    global _current_task
    _current_task = "E3-config"
    print("\n=== Task E3-config: V3 model configs, thresholds, experiment matrix ===")

    v3_cfg = REPO_ROOT / "config" / "v3"

    for fname, check_key in [
        ("models.yaml", "logistic_regression"),
        ("thresholds.yaml", "threshold_grid"),
        ("bootstrap.yaml", "n_resamples"),
        ("validation.yaml", "inner_cv_folds"),
        ("interpretation.yaml", "permutation_importance"),
    ]:
        p = v3_cfg / fname
        if not p.exists():
            _fail(f"E3-config-{fname}", f"config/v3/{fname} not found")
        else:
            import yaml as _yaml  # noqa: PLC0415

            data = _yaml.safe_load(p.read_text(encoding="utf-8"))
            if check_key not in data:
                _fail(f"E3-config-{fname}", f"config/v3/{fname} missing key '{check_key}'")
            else:
                _pass(f"E3-config-{fname}")

    em_path = v3_cfg / "experiment_matrix_v3.yaml"
    if not em_path.exists():
        _fail("E3-config-matrix", "config/v3/experiment_matrix_v3.yaml not found")
    else:
        import yaml as _yaml  # noqa: PLC0415

        em = _yaml.safe_load(em_path.read_text(encoding="utf-8"))
        active = [c for c in em["cells"] if c["status"] == "active"]
        if len(active) != 8:
            _fail("E3-config-matrix", f"Expected 8 active cells, got {len(active)}")
        else:
            _pass("E3-config-matrix (8 active cells)")
        if not em.get("_do_not_edit_manually"):
            _fail("E3-config-matrix-marker", "experiment_matrix_v3.yaml missing _do_not_edit_manually marker")
        else:
            _pass("E3-config-matrix-marker")

    phase_doc = REPO_ROOT / "docs" / "phase_guidelines" / "phase_e3_tasks.md"
    if not phase_doc.exists():
        _fail("E3-config-phase-doc", "docs/phase_guidelines/phase_e3_tasks.md not found")
    else:
        _pass("E3-config-phase-doc")


def task_e3_pipeline() -> None:
    global _current_task
    _current_task = "E3-pipeline"
    print("\n=== Task E3-pipeline: V3 predictions and comparisons ===")

    phase_e3_dir = REPO_ROOT / "data" / "results" / "v3" / "phase_e3"

    if not phase_e3_dir.exists():
        _warn("E3-pipeline-dir", "data/results/v3/phase_e3/ not found — run walk-forward predictions first")
        return

    pred_files = sorted(phase_e3_dir.glob("predictions_*.parquet"))
    if not pred_files:
        _warn(
            "E3-pipeline-predictions",
            "No predictions_*.parquet found — run run_walk_forward_predictions.py --config v3",
        )
        return

    expected_experiments = [
        "technical_v3__logistic_regression",
        "technical_v3__random_forest",
        "technical_v3__lightgbm",
        "technical_macro_regime_v3__logistic_regression",
        "technical_macro_regime_v3__random_forest",
        "technical_macro_regime_v3__lightgbm",
    ]
    found_experiments = {p.stem.removeprefix("predictions_") for p in pred_files}
    missing_pred = [e for e in expected_experiments if e not in found_experiments]
    if missing_pred:
        _warn("E3-pipeline-predictions-count", f"Missing prediction files for: {missing_pred}")
    else:
        _pass(f"E3-pipeline-predictions ({len(pred_files)} files)")

    cmp_dir = phase_e3_dir / "comparisons"
    if not cmp_dir.exists() or not list(cmp_dir.glob("*.json")):
        _warn("E3-pipeline-comparisons", "No comparison JSON files — run run_phase_e_backtests.py --config v3")
    else:
        n_cmp = len(list(cmp_dir.glob("*.json")))
        _pass(f"E3-pipeline-comparisons ({n_cmp} files)")

    import pandas as _pd  # noqa: PLC0415

    v3_holdout_start = _pd.Timestamp("2017-01-01")
    for pred_path in pred_files:
        df = _pd.read_parquet(pred_path)
        if "date" in df.columns:
            df["date"] = _pd.to_datetime(df["date"])
            bad_rows = (df["date"] >= v3_holdout_start).sum()
            if bad_rows > 0:
                _fail(
                    "E3-pipeline-holdout-leak",
                    f"{pred_path.name} has {bad_rows} rows on/after holdout_start 2017-01-01",
                )
    _pass("E3-pipeline-holdout-date-check")


def task_e3_winner() -> None:
    global _current_task
    _current_task = "E3-winner"
    print("\n=== Task E3-winner: Winner selection + holdout integrity ===")

    fms = REPO_ROOT / "config" / "v3" / "final_model_spec_v3.yaml"
    if not fms.exists():
        _warn(
            "E3-winner-spec", "config/v3/final_model_spec_v3.yaml not found — run run_winner_selection.py --config v3"
        )
    else:
        import yaml as _yaml  # noqa: PLC0415

        spec = _yaml.safe_load(fms.read_text(encoding="utf-8"))
        status = spec.get("deployment_status", "unknown")
        _pass(f"E3-winner-spec (deployment_status={status})")
        if not spec.get("winner_selected_before_holdout"):
            _fail("E3-winner-before-holdout", "winner_selected_before_holdout must be True")
        else:
            _pass("E3-winner-before-holdout")

    msd = REPO_ROOT / "data" / "results" / "v3" / "phase_e3" / "model_selection_decision_v3.json"
    if not msd.exists():
        _warn("E3-winner-decision", "model_selection_decision_v3.json not found")
    else:
        _pass("E3-winner-decision")

    report = REPO_ROOT / "reports" / "phase_e3_validation_report.md"
    if not report.exists():
        _warn("E3-winner-report", "reports/phase_e3_validation_report.md not found")
    else:
        _pass("E3-winner-report")

    v3_log = REPO_ROOT / "data" / "results" / "holdout_access_v3.log"
    if not v3_log.exists():
        _fail("E3-winner-holdout-log", "holdout_access_v3.log not found")
    else:
        lines = [line for line in v3_log.read_text().splitlines() if line.strip()]
        if lines:
            _fail(
                "E3-winner-holdout-log-empty",
                f"holdout_access_v3.log must be empty before Phase F3, found {len(lines)} entries",
            )
        else:
            _pass("E3-winner-holdout-log-empty")


def task_f3_holdout() -> None:
    global _current_task
    _current_task = "F3-holdout"
    print("\n=== Task F3-holdout: V3 look-once holdout + integrity ===")

    # Freeze exists
    freeze_path = REPO_ROOT / "state" / "final_model_freeze_v3.json"
    if not freeze_path.exists():
        _warn("F3-freeze-exists", "state/final_model_freeze_v3.json not found — run run_phase_f3_freeze.py")
    else:
        freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
        mode = freeze.get("holdout_mode", "unknown")
        _pass(f"F3-freeze-exists (holdout_mode={mode})")
        if mode != "benchmark_only_audit":
            _warn("F3-freeze-mode", f"Expected benchmark_only_audit, got {mode}")
        else:
            _pass("F3-freeze-mode")

    # V3 holdout artifacts
    fh_dir = REPO_ROOT / "data" / "results" / "v3" / "final_holdout"
    meta_path = fh_dir / "final_holdout_v3.meta.json"
    if not meta_path.exists():
        _warn("F3-holdout-meta", "run: python scripts/run_final_holdout_v3.py")
    else:
        _pass("F3-holdout-meta-exists")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("holdout_mode") == "benchmark_only_audit":
            _pass("F3-holdout-mode-correct")
        else:
            _fail("F3-holdout-mode-correct", f"expected benchmark_only_audit, got {meta.get('holdout_mode')}")
        if meta.get("ml_predictions_exist") is False:
            _pass("F3-holdout-no-ml-predictions")
        else:
            _fail("F3-holdout-no-ml-predictions", "ml_predictions_exist should be False")

    for fname in ("final_holdout_v3_bh_backtest.parquet", "final_holdout_v3_persistence_backtest.parquet"):
        p = fh_dir / fname if fh_dir.exists() else None
        if p and p.exists():
            _pass(f"F3-holdout-{fname}")
        else:
            _warn(f"F3-holdout-{fname}", "run: python scripts/run_final_holdout_v3.py")

    # Lock file
    lock = REPO_ROOT / "state" / "holdout_access_v3.lock"
    if lock.exists():
        _pass("F3-holdout-lock-exists")
    else:
        _warn("F3-holdout-lock-exists", "run: python scripts/run_final_holdout_v3.py")

    # V3 access log — exactly 1 entry
    v3_log = REPO_ROOT / "data" / "results" / "holdout_access_v3.log"
    if not v3_log.exists():
        _warn("F3-v3-access-log-exists", "holdout_access_v3.log not found")
    else:
        lines = [ln for ln in v3_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(lines) == 1:
            record = json.loads(lines[0])
            if record.get("holdout_id") == "final_holdout_v3":
                _pass("F3-v3-access-log-one-entry")
            else:
                _fail("F3-v3-access-log-one-entry", f"holdout_id={record.get('holdout_id')} != final_holdout_v3")
        elif len(lines) == 0:
            _warn("F3-v3-access-log-one-entry", "0 entries — run run_final_holdout_v3.py")
        else:
            _fail("F3-v3-access-log-one-entry", f"{len(lines)} entries (expected exactly 1)")

    # V2 log unchanged (must not contain V3 entries)
    v2_log = REPO_ROOT / "data" / "results" / "holdout_access.log"
    if v2_log.exists():
        v2_lines = [ln for ln in v2_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        v3_contamination = [ln for ln in v2_lines if "final_holdout_v3" in ln]
        if v3_contamination:
            _fail("F3-v2-log-not-contaminated", f"V2 log has {len(v3_contamination)} V3 entry(ies)")
        else:
            _pass("F3-v2-log-not-contaminated")

    # Tests pass
    _run_pytest("tests/test_final_holdout_v3.py", min_passed=4, label="test-final-holdout-v3")


def task_f3_comparison() -> None:
    global _current_task
    _current_task = "F3-comparison"
    print("\n=== Task F3-comparison: V3 comparison + sensitivity + regime ===")

    fh_dir = REPO_ROOT / "data" / "results" / "v3" / "final_holdout"

    # Comparison JSON
    cmp_path = fh_dir / "final_comparison_v3.json" if fh_dir.exists() else None
    if cmp_path and cmp_path.exists():
        _pass("F3-comparison-json-exists")
        try:
            data = json.loads(cmp_path.read_text(encoding="utf-8"))
            if data.get("holdout_mode") == "benchmark_only_audit":
                _pass("F3-comparison-mode-correct")
            else:
                _fail("F3-comparison-mode-correct", f"holdout_mode={data.get('holdout_mode')}")
            if "vol_bh" in data and "persistence_null" in data:
                _pass("F3-comparison-has-required-keys")
            else:
                _fail("F3-comparison-has-required-keys", f"keys: {list(data.keys())}")
        except Exception as exc:
            _fail("F3-comparison-parseable", str(exc))
    else:
        _warn("F3-comparison-json-exists", "run: python scripts/run_final_comparison_v3.py")

    if (REPO_ROOT / "reports" / "final_comparison_v3_summary.md").exists():
        _pass("F3-comparison-report-exists")
    else:
        _warn("F3-comparison-report-exists", "run: python scripts/run_final_comparison_v3.py")

    # Sensitivity CSV
    csv_path = fh_dir / "sensitivity_summary_v3.csv" if fh_dir.exists() else None
    if csv_path and csv_path.exists():
        try:
            df = pd.read_csv(csv_path)
            if len(df) == 108:
                _pass("F3-sensitivity-108-cells")
            else:
                _warn("F3-sensitivity-108-cells", f"{len(df)} rows (expected 108)")
        except Exception as exc:
            _fail("F3-sensitivity-csv-readable", str(exc))
    else:
        _warn("F3-sensitivity-csv-exists", "run: python scripts/run_final_sensitivity_v3.py")

    if (REPO_ROOT / "reports" / "final_sensitivity_v3.md").exists():
        _pass("F3-sensitivity-report-exists")
    else:
        _warn("F3-sensitivity-report-exists", "run: python scripts/run_final_sensitivity_v3.py")

    # Regime metrics
    reg_path = fh_dir / "regime_metrics_v3.json" if fh_dir.exists() else None
    if reg_path and reg_path.exists():
        _pass("F3-regime-metrics-exists")
    else:
        _warn("F3-regime-metrics-exists", "run: python scripts/run_final_regime_analysis_v3.py")

    if (REPO_ROOT / "reports" / "final_regime_analysis_v3.md").exists():
        _pass("F3-regime-report-exists")
    else:
        _warn("F3-regime-report-exists", "run: python scripts/run_final_regime_analysis_v3.py")


def task_f3_report() -> None:
    global _current_task
    _current_task = "F3-report"
    print("\n=== Task F3-report: V3 final report ===")

    md_path = REPO_ROOT / "reports" / "final_report_v3.md"
    if not md_path.exists():
        _warn("F3-report-exists", "run: python scripts/render_final_report_v3.py")
        return

    _pass("F3-report-exists")

    required_sections = [
        "## 1. Introduction",
        "## 2. Research Question",
        "## 3. Data",
        "## 4. Methodology",
        "## 5. Validation Design",
        "## 6. Phase E3 Results",
        "## 7. Final Holdout Results",
        "## 10. Business",
        "## 11. Limitations",
        "## 12. Conclusion",
        "## Appendix A: AI Disclosure",
    ]
    text = md_path.read_text(encoding="utf-8")
    missing = [s for s in required_sections if s not in text]
    if missing:
        _fail("F3-report-has-required-sections", f"missing: {missing[:3]}")
    else:
        _pass("F3-report-has-required-sections")

    if "No ML deployment recommended" in text or "no ML deployment" in text.lower():
        _pass("F3-report-null-result-stated")
    else:
        _warn("F3-report-null-result-stated", "report should state 'No ML deployment recommended'")

    if "AI Disclosure" in text or "Claude Code" in text:
        _pass("F3-report-ai-disclosure")
    else:
        _fail("F3-report-ai-disclosure", "AI disclosure section missing from report")

    # Phase F3 docs
    phase_doc = REPO_ROOT / "docs" / "phase_guidelines" / "phase_f3_tasks.md"
    if phase_doc.exists():
        _pass("F3-phase-doc-exists")
    else:
        _fail("F3-phase-doc-exists", "docs/phase_guidelines/phase_f3_tasks.md not found")


_TASK_VERIFIERS = {
    "A1": verify_a1,
    "A2": verify_a2,
    "A3": verify_a3,
    "A4": verify_a4,
    "A5": verify_a5,
    "A6": verify_a6,
    "A7": verify_a7,
    "A8": verify_a8,
    "B1": verify_b1,
    "B2": verify_b2,
    "B3": verify_b3,
    "B4": verify_b4,
    "B5": verify_b5,
    "B6": verify_b6,
    "B7": verify_b7,
    "B8": verify_b8,
    "C1": verify_c1,
    "C2": verify_c2,
    "C3": verify_c3,
    "C4": verify_c4,
    "C5": verify_c5,
    "C6": verify_c6,
    "C7": verify_c7,
    "C8": verify_c8,
    "C9": verify_c9,
    "C10": verify_c10,
    "D0": verify_d0,
    "D1": verify_d1,
    "D2": verify_d2,
    "D3": verify_d3,
    "D4": verify_d4,
    "D5": verify_d5,
    "D6": verify_d6,
    "D7": verify_d7,
    "D8": verify_d8,
    "D9": verify_d9,
    "D10": verify_d10,
    "E0": verify_e0,
    "E1": verify_e1,
    "E2": verify_e2,
    "E3": verify_e3,
    "E4": verify_e4,
    "E5": verify_e5,
    "E6": verify_e6,
    "E7": verify_e7,
    "E8": verify_e8,
    "E9": verify_e9,
    "E10": verify_e10,
    "F0": verify_f0,
    "F1": verify_f1,
    "F2": verify_f2,
    "F3": verify_f3,
    "F4": verify_f4,
    "F5": verify_f5,
    "F6": verify_f6,
    "F7": verify_f7,
    "F8": verify_f8,
    "F9": verify_f9,
    "A3-config": task_a3_config,
    "A3-scripts": task_a3_scripts,
    "A3-data-v3": task_a3_data_v3,
    "A3-integrity": task_a3_integrity,
    "A3-pipeline": task_a3_pipeline,
    "B3-integrity": task_b3_integrity,
    "B3-artifacts": task_b3_artifacts,
    "C3-config": task_c3_config,
    "C3-features": task_c3_features,
    "C3-pipeline": task_c3_pipeline,
    "E3-config": task_e3_config,
    "E3-pipeline": task_e3_pipeline,
    "E3-winner": task_e3_winner,
    "F3-holdout": task_f3_holdout,
    "F3-comparison": task_f3_comparison,
    "F3-report": task_f3_report,
}

_PHASE_TASKS = {
    "A": ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"],
    "B": ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8"],
    "C": ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C10"],
    "D": ["D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8", "D9", "D10"],
    "E": ["E0", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10"],
    "F": ["F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9"],
    "A3": ["A3-config", "A3-scripts", "A3-data-v3", "A3-integrity", "A3-pipeline"],
    "B3": ["B3-integrity", "B3-artifacts"],
    "C3": ["C3-config", "C3-features", "C3-pipeline"],
    "E3": ["E3-config", "E3-pipeline", "E3-winner"],
    "F3": ["F3-holdout", "F3-comparison", "F3-report"],
}


def run_task(task_id: str) -> int:
    if task_id not in _TASK_VERIFIERS:
        print(f"Unknown task: {task_id}. Available: {', '.join(_TASK_VERIFIERS)}")
        return 1
    _TASK_VERIFIERS[task_id]()
    if _has_failures():
        failing = [r["label"] for r in _results if r["status"] == "FAIL"]
        print(f"\nFAIL: {task_id} — {len(failing)} check(s) failed: {', '.join(failing[:3])}")
        return 1
    print(f"\nPASS: {task_id}")
    return 0


def run_phase(phase: str) -> int:
    if phase not in _PHASE_TASKS:
        print(f"Unknown phase: {phase}. Available: {', '.join(_PHASE_TASKS)}")
        return 1
    for task_id in _PHASE_TASKS[phase]:
        _TASK_VERIFIERS[task_id]()
    _generate_report(phase)
    if _has_failures():
        failing = [(r["task"], r["label"]) for r in _results if r["status"] == "FAIL"]
        print(f"\nFAIL: Phase {phase} — {len(failing)} check(s) failed:")
        for task, label in failing[:10]:
            print(f"  {task}: {label}")
        return 1
    warned = sum(1 for r in _results if r["status"] == "WARN")
    passed = sum(1 for r in _results if r["status"] == "PASS")
    print(f"\nPASS: Phase {phase} ({passed} passed, {warned} warnings)")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--task", metavar="TASK", help="Verify a single task (e.g. A1)")
    group.add_argument("--phase", metavar="PHASE", help="Verify a full phase (e.g. A)")
    args = parser.parse_args()

    if args.task:
        sys.exit(run_task(args.task.upper()))
    else:
        sys.exit(run_phase(args.phase.upper()))


if __name__ == "__main__":
    main()
