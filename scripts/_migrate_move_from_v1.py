#!/usr/bin/env python
"""One-time migration: extract MOVE index data from V1 CSV -> data/raw/manual/move.parquet.

Idempotent: safe to re-run. If the output parquet already exists, logs a
message and exits without overwriting.

Usage:
    python scripts/_migrate_move_from_v1.py --v1-csv /path/to/v1_data.csv

If the V1 CSV is not yet available, run with --placeholder to write a
zero-row skeleton parquet so downstream tests don't fail on a missing file.
The placeholder must be replaced before Phase A is signed off.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))  # noqa: E402

import pandas as pd  # noqa: E402

MANUAL_DIR = REPO_ROOT / "data" / "raw" / "manual"
OUT_PARQUET = MANUAL_DIR / "move.parquet"
PROVENANCE_FILE = MANUAL_DIR / "MOVE_provenance.md"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def migrate(v1_csv: Path) -> None:
    if OUT_PARQUET.exists():
        print(f"Output already exists: {OUT_PARQUET}  -- skipping (idempotent).")
        return

    MANUAL_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(v1_csv, parse_dates=["Date"], index_col="Date")

    move_cols = [c for c in df.columns if "MOVE" in c.upper() or "move" in c.lower()]
    if not move_cols:
        raise ValueError(
            f"Could not find MOVE columns in {v1_csv}. Available columns: {list(df.columns)}"
        )

    # Keep the first match; rename to standardised 'Close'
    move_col = move_cols[0]
    move_df = df[[move_col]].rename(columns={move_col: "Close"})
    move_df.index.name = "Date"
    move_df.sort_index(inplace=True)

    move_df.to_parquet(OUT_PARQUET, engine="pyarrow", index=True)

    csv_sha = _sha256_file(v1_csv)
    first = str(move_df.index[0].date()) if len(move_df) else "N/A"
    last = str(move_df.index[-1].date()) if len(move_df) else "N/A"

    provenance = f"""# MOVE Index Provenance

## Source
- **V1 CSV file:** `{v1_csv.name}`
- **V1 CSV SHA-256:** `{csv_sha}`
- **Original data source:** TBD: confirm with team
  (expected: ICE BofA MOVE Index via CBOE or Bloomberg)
- **Capture date:** TBD: confirm with team

## Extraction
- **Column mapped:** `{move_col}` -> `Close`
- **Date range:** {first} to {last}
- **Rows extracted:** {len(move_df)}
- **Output file:** `data/raw/manual/move.parquet`

## Notes
- Tier 1 of the MOVE data waterfall (Decision D1). yfinance `^MOVE` is forbidden.
- Phase C decides whether TLT realized-vol substitutes MOVE for any feature that
  requires a longer or more reliable series.
- If CBOE/ICE bulk download extends past the V1 CSV end date, append with a new
  provenance entry (Tier 2).
"""
    PROVENANCE_FILE.write_text(provenance, encoding="utf-8")
    print(f"Migrated {len(move_df)} rows -> {OUT_PARQUET}")
    print(f"Provenance written -> {PROVENANCE_FILE}")


def write_placeholder() -> None:
    if OUT_PARQUET.exists():
        print(f"Output already exists: {OUT_PARQUET}  -- skipping.")
        return

    MANUAL_DIR.mkdir(parents=True, exist_ok=True)
    placeholder = pd.DataFrame({"Close": pd.Series([], dtype=float)})
    placeholder.index = pd.DatetimeIndex([], name="Date")
    placeholder.to_parquet(OUT_PARQUET, engine="pyarrow", index=True)

    if not PROVENANCE_FILE.exists():
        PROVENANCE_FILE.write_text(
            "# MOVE Index Provenance\n\n"
            "**PLACEHOLDER** -- V1 CSV not yet available.\n"
            "Replace this file and `move.parquet` once the V1 data is confirmed.\n"
            "See Decision D1 in the master decision log.\n",
            encoding="utf-8",
        )

    print(f"Placeholder parquet written -> {OUT_PARQUET}  (0 rows, must be replaced)")
    print(f"Provenance placeholder written -> {PROVENANCE_FILE}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--v1-csv", type=Path, metavar="CSV", help="Path to V1 data CSV")
    group.add_argument(
        "--placeholder",
        action="store_true",
        help="Write zero-row skeleton (use only when V1 CSV unavailable)",
    )
    args = parser.parse_args()

    if args.placeholder:
        write_placeholder()
    else:
        migrate(args.v1_csv)


if __name__ == "__main__":
    main()
