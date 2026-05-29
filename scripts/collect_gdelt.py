#!/usr/bin/env python
"""D2: Collect GDELT articles for the trainable window + warmup.

Collection window:
  start = trainable_start - sentiment_warmup_days calendar days
  end   = holdout_start - 1 calendar day (hard cap)

Raw data is written to data/raw/sentiment/gdelt/ as an immutable Parquet
snapshot with a sidecar .meta.json and .collection_report.json.

The collection_report.json records per-query diagnostics: HTTP status,
response previews, error_type classification, and retry counts — even when
0 articles are collected.

reports/phase_d_gdelt_collection_report.md is always written (or updated)
at the end of a run, regardless of article count.

Usage:
    python scripts/collect_gdelt.py [--dry-run] [--no-checkpoint]
                                    [--terms-limit N]

--dry-run: Print the collection window and exit without fetching.

This script is intended to be run ONCE and the results stored as immutable
raw data (data/raw/ immutability rule). Re-running creates a new versioned
file but does NOT overwrite the previous one.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from spy_v2.sentiment.queries import load_query_config, query_hash  # noqa: E402
from spy_v2.sentiment.sources import collect_gdelt_monthly  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _load_dates(config_dir: Path) -> tuple[datetime, datetime, datetime, int]:
    data_cfg = yaml.safe_load((config_dir / "data.yaml").read_text(encoding="utf-8"))
    scope_cfg = yaml.safe_load((config_dir / "phase_d_scope.yaml").read_text(encoding="utf-8"))

    trainable_start = datetime.strptime(str(data_cfg["window_start"]), "%Y-%m-%d").replace(
        tzinfo=UTC
    )
    holdout_start = datetime.strptime(str(data_cfg["holdout_start"]), "%Y-%m-%d").replace(
        tzinfo=UTC
    )
    warmup_days = int(scope_cfg.get("sentiment_warmup_days", 5))
    collection_start = trainable_start - timedelta(days=warmup_days)
    collection_end = holdout_start - timedelta(days=1)
    return collection_start, collection_end, holdout_start, warmup_days


def _write_collection_report(
    report_path: Path,
    md_path: Path,
    metadata: dict,
    qhash: str,
    collection_start: datetime,
    collection_end: datetime,
) -> None:
    """Write collection_report.json and phase_d_gdelt_collection_report.md."""
    diagnostics = metadata.get("query_diagnostics", [])
    per_query = metadata.get("per_query_row_counts", {})
    total_articles = metadata.get("total_rows", 0)
    errors = metadata.get("errors", [])

    # Error type summary
    error_counts: Counter = Counter(d.get("error_type", "unknown") for d in diagnostics)

    collection_report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "query_hash": qhash,
        "collection_start": collection_start.isoformat(),
        "collection_end": collection_end.isoformat(),
        "total_queries_attempted": len(diagnostics),
        "total_articles_collected": total_articles,
        "error_type_summary": dict(error_counts),
        "per_query_row_counts": per_query,
        "errors": errors,
        "query_diagnostics": diagnostics,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(collection_report, indent=2, default=str), encoding="utf-8")
    logger.info("Wrote collection report: %s", report_path.relative_to(REPO_ROOT))

    # Markdown report
    n_queries = len(diagnostics)
    n_success = error_counts.get("success", 0)
    n_empty = error_counts.get("empty_200_response", 0)
    n_429 = error_counts.get("http_429_rate_limited", 0)
    n_network = error_counts.get("network_error", 0)
    n_checkpoint = error_counts.get("from_checkpoint", 0)

    lines = [
        "# Phase D GDELT Collection Report",
        "",
        f"Generated: {datetime.now(UTC).isoformat()}",
        f"Query hash: `{qhash}`",
        f"Window: {collection_start.date()} to {collection_end.date()}",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Total queries attempted | {n_queries} |",
        f"| Total articles collected | {total_articles} |",
        f"| Queries with articles (success) | {n_success} |",
        f"| Queries from checkpoint | {n_checkpoint} |",
        "",
        "## Error Classification",
        "",
        "| Error Type | Count | % of Queries |",
        "|-----------|-------|-------------|",
    ]
    for etype, cnt in sorted(error_counts.items(), key=lambda x: -x[1]):
        pct = f"{100 * cnt / n_queries:.1f}" if n_queries else "0.0"
        lines.append(f"| {etype} | {cnt} | {pct}% |")

    lines += [
        "",
        "## Root Cause Assessment",
        "",
    ]
    if total_articles > 0:
        lines.append(f"**ARTICLES FOUND**: {total_articles} articles collected successfully.")
    elif n_429 > 0 and n_empty == 0:
        lines.append(
            f"**ROOT CAUSE: `http_429_rate_limited`** — All {n_429} queries were rate-limited. "
            "The GDELT DOC API rejected requests before returning data. "
            "Recommendation: retry with longer delays or fewer terms."
        )
    elif n_empty > 0 and n_429 == 0:
        lines.append(
            f"**ROOT CAUSE: `empty_200_response`** — All {n_empty} queries returned HTTP 200 "
            "but with empty article lists. The API accepted queries but returned no matching "
            "articles. Possible causes: query terms too restrictive, date ranges unsupported, "
            "or API content availability gap. "
            "Recommendation: test broader/simpler query terms via debug_gdelt.py."
        )
    elif n_empty > 0 and n_429 > 0:
        lines.append(
            f"**ROOT CAUSE: MIXED** — {n_429} queries rate-limited (HTTP 429), "
            f"{n_empty} returned empty HTTP 200. Both rate limiting AND empty results observed. "
            "Recommendation: test broader query terms AND increase request delays."
        )
    elif n_network > 0:
        lines.append(
            f"**ROOT CAUSE: `network_error`** — {n_network} queries failed with network errors. "
            "Check internet connectivity and firewall rules for api.gdeltproject.org."
        )
    else:
        lines.append(
            "**ROOT CAUSE: unknown** — Inspect query_diagnostics in collection_report.json."
        )

    lines += [
        "",
        "## Per-Query Diagnostics (first 20)",
        "",
        "| # | Month | Term (truncated) | HTTP | Error Type | Raw | Parsed | Retries |",
        "|---|-------|-----------------|------|-----------|-----|--------|---------|",
    ]
    for idx, d in enumerate(diagnostics[:20]):
        month = d.get("month_start", "")[:7]
        term = str(d.get("query_string", ""))[:25]
        http = str(d.get("http_status") or "—")
        etype = str(d.get("error_type", "—"))
        raw = str(d.get("raw_response_count", 0))
        parsed = str(d.get("parsed_records_count", 0))
        retries = str(d.get("retry_count", 0))
        lines.append(
            f"| {idx+1} | {month} | {term} | {http} | {etype} | {raw} | {parsed} | {retries} |"
        )

    if len(diagnostics) > 20:
        lines.append(f"\n*... {len(diagnostics) - 20} more rows in collection_report.json*")

    if errors:
        lines += [
            "",
            "## Error Log",
            "",
            "```",
        ]
        for e in errors[:50]:
            lines.append(e)
        if len(errors) > 50:
            lines.append(f"... {len(errors) - 50} more errors in collection_report.json")
        lines.append("```")

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote MD report: %s", md_path.relative_to(REPO_ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print window and exit")
    parser.add_argument(
        "--no-checkpoint",
        action="store_true",
        help="Disable per-month checkpointing (always fetches fresh)",
    )
    parser.add_argument(
        "--terms-limit",
        type=int,
        default=0,
        metavar="N",
        help="Use only the first N search terms (0 = all). Useful when rate-limited.",
    )
    args = parser.parse_args()

    config_dir = REPO_ROOT / "config"
    collection_start, collection_end, holdout_start, warmup_days = _load_dates(config_dir)
    cfg = load_query_config(config_dir)
    qhash = query_hash(cfg)

    logger.info("Collection window: %s to %s", collection_start.date(), collection_end.date())
    logger.info("Holdout cap:       %s", (holdout_start - timedelta(days=1)).date())
    logger.info("Warmup days:       %d", warmup_days)
    logger.info("Query hash:        %s", qhash)

    if args.dry_run:
        print(f"DRY RUN — would collect {collection_start.date()} to {collection_end.date()}")
        return 0

    out_dir = REPO_ROOT / "data" / "raw" / "sentiment" / "gdelt"
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / f"gdelt_{qhash}.parquet"
    meta_path = out_dir / f"gdelt_{qhash}.meta.json"
    report_path = out_dir / f"gdelt_{qhash}.collection_report.json"
    md_path = REPO_ROOT / "reports" / "phase_d_gdelt_collection_report.md"

    if parquet_path.exists():
        logger.warning(
            "%s already exists — skipping (use --refresh to overwrite)", parquet_path.name
        )
        return 0

    checkpoint_dir = None if args.no_checkpoint else out_dir / f"checkpoints_{qhash}"

    terms = cfg["gdelt"]["terms"]
    if args.terms_limit and args.terms_limit > 0:
        terms = terms[: args.terms_limit]
        logger.info(
            "Using %d/%d term(s) (--terms-limit %d)",
            len(terms),
            len(cfg["gdelt"]["terms"]),
            args.terms_limit,
        )

    articles, metadata = collect_gdelt_monthly(
        terms=terms,
        collection_start=collection_start,
        collection_end=collection_end,
        holdout_start=holdout_start,
        checkpoint_dir=checkpoint_dir,
    )

    # Always write collection report (regardless of article count)
    _write_collection_report(
        report_path, md_path, metadata, qhash, collection_start, collection_end
    )

    # Write parquet (even empty) so downstream pipeline can document 0-article outcome
    df = (
        pd.DataFrame(articles)
        if articles
        else pd.DataFrame(
            columns=[
                "article_hash",
                "url",
                "title",
                "seendate",
                "domain",
                "language",
                "sourcecountry",
                "retrieval_timestamp",
            ]
        )
    )
    df.to_parquet(parquet_path, index=False)

    config_hash_val = query_hash(cfg)
    metadata["query_hash"] = config_hash_val
    metadata["row_count"] = len(df)
    metadata["columns"] = list(df.columns)
    # Remove diagnostics from meta.json (they live in collection_report.json)
    meta_out = {k: v for k, v in metadata.items() if k != "query_diagnostics"}
    meta_path.write_text(json.dumps(meta_out, indent=2, default=str), encoding="utf-8")

    if not articles:
        logger.error(
            "No articles collected — 0 rows written to %s", parquet_path.relative_to(REPO_ROOT)
        )
        logger.error("See diagnostics: %s", report_path.relative_to(REPO_ROOT))
        logger.error("See MD report:   %s", md_path.relative_to(REPO_ROOT))
        return 1

    logger.info("Wrote %d articles to %s", len(df), parquet_path.relative_to(REPO_ROOT))
    logger.info("Metadata: %s", meta_path.relative_to(REPO_ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
