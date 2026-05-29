#!/usr/bin/env python
"""One-time script: generate tests/fixtures/real_panel_slice.parquet.

Reads the Phase A clean panel and writes a slice from 2020-03-15 to 2020-04-15.
This slice is committed to the repo as a small real-data test fixture for
Phase C leakage and feature tests.

Usage:
    python scripts/_generate_test_fixture.py

The script is idempotent — safe to re-run. If the clean panel is missing,
it prints regeneration instructions.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def main() -> None:
    clean_dir = REPO_ROOT / "data" / "clean"
    fixture_dir = REPO_ROOT / "tests" / "fixtures"
    fixture_path = fixture_dir / "real_panel_slice.parquet"

    jsons = sorted(clean_dir.glob("panel_*.json"))
    if not jsons:
        print(
            "ERROR: No clean panel found under data/clean/.\n"
            "Run: python scripts/build_clean.py\n"
            "Then re-run this script."
        )
        sys.exit(1)

    from spy_v2.data import load_clean_panel  # noqa: PLC0415

    sidecar = json.loads(max(jsons, key=lambda p: p.stat().st_mtime).read_text())
    config_hash = sidecar["config_hash"]
    panel = load_clean_panel(clean_dir, config_hash)

    # Slice: 2020-03-15 to 2020-04-15 (captures start-of-COVID window)
    slice_start = "2020-03-15"
    slice_end = "2020-04-15"
    sliced = panel.loc[slice_start:slice_end]

    if len(sliced) == 0:
        # Fall back to first 25 rows if date range not in panel
        sliced = panel.iloc[:25]
        print(f"Warning: date range not in panel; using first {len(sliced)} rows.")

    fixture_dir.mkdir(parents=True, exist_ok=True)
    sliced.to_parquet(fixture_path)
    print(f"Written: {fixture_path} ({len(sliced)} rows x {len(sliced.columns)} cols)")
    print(f"Columns: {list(sliced.columns)}")
    print(f"Date range: {sliced.index[0].date()} to {sliced.index[-1].date()}")


if __name__ == "__main__":
    main()
