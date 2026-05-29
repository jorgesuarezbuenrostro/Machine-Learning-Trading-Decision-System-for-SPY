#!/usr/bin/env python
"""One-time: create empty GDELT parquet with correct schema after failed collection."""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd  # noqa: E402

qhash = "b507948cf8176001"
out_dir = REPO_ROOT / "data" / "raw" / "sentiment" / "gdelt"
out_dir.mkdir(parents=True, exist_ok=True)

parquet_path = out_dir / f"gdelt_{qhash}.parquet"
meta_path = out_dir / f"gdelt_{qhash}.meta.json"

if parquet_path.exists():
    print(f"Already exists: {parquet_path.name}")
    sys.exit(0)

schema_cols = [
    "article_hash",
    "url",
    "title",
    "seendate",
    "domain",
    "language",
    "sourcecountry",
    "retrieval_timestamp",
]
df = pd.DataFrame({c: pd.Series([], dtype="str") for c in schema_cols})
df.to_parquet(parquet_path, index=False)
print(f"Wrote empty parquet: {parquet_path.name}")

metadata = {
    "retrieval_timestamp": datetime.now(UTC).isoformat(),
    "collection_start": "2020-03-22T00:00:00+00:00",
    "collection_end": "2025-09-30T00:00:00+00:00",
    "holdout_cap": "2025-09-30T00:00:00+00:00",
    "query_hash": qhash,
    "row_count": 0,
    "columns": schema_cols,
    "per_query_row_counts": {},
    "monthly_counts": {},
    "total_rows": 0,
    "errors": [
        "All 67 monthly queries returned 0 articles — GDELT DOC API rate-limited or "
        "returned empty results during 2h collection run on 2026-05-19"
    ],
    "note": (
        "Empty parquet created after collection failed. "
        "GDELT coverage = 0/67 months (0%). Sentiment NOT approved for Phase E."
    ),
}
meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
print(f"Wrote meta: {meta_path.name}")
