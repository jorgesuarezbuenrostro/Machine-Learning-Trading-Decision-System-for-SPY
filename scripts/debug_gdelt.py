#!/usr/bin/env python
"""GDELT debug: test broad queries on 2 recent months to diagnose 0-article result.

Tests 4 broad single-term queries against Jan 2025 and Feb 2025 (2 months in
the trainable window). Uses 5-second inter-query delay (not 30s) for speed.

Does NOT write to data/raw/ or modify any production artifacts.

Writes:
  reports/phase_d_gdelt_debug_report.md
  reports/phase_d_gdelt_debug_report.json

Exit codes:
  0 — at least one broad query returned articles → update production queries
  1 — all broad queries returned 0 articles → document as API unavailability
  2 — all queries failed with HTTP errors (rate-limited or network issue)
"""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.sentiment.sources import _fetch_with_retry  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Broad test queries — much simpler than the compound production queries
_DEBUG_TERMS = [
    "SPY",
    "S&P 500",
    "stock market",
    "Wall Street",
]

# 2 recent trainable months (well before holdout 2025-10-01)
_DEBUG_WINDOWS = [
    (
        datetime(2025, 1, 1, tzinfo=UTC),
        datetime(2025, 1, 31, 23, 59, 59, tzinfo=UTC),
    ),
    (
        datetime(2025, 2, 1, tzinfo=UTC),
        datetime(2025, 2, 28, 23, 59, 59, tzinfo=UTC),
    ),
]

_INTER_QUERY_DELAY = 5  # seconds (shorter than production 30s for debug speed)


def main() -> int:
    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "phase_d_gdelt_debug_report.json"
    md_path = reports_dir / "phase_d_gdelt_debug_report.md"

    logger.info(
        "GDELT debug collection — %d terms × %d months", len(_DEBUG_TERMS), len(_DEBUG_WINDOWS)
    )
    logger.info("Terms: %s", _DEBUG_TERMS)
    logger.info(
        "Windows: %s to %s, %s to %s",
        _DEBUG_WINDOWS[0][0].date(),
        _DEBUG_WINDOWS[0][1].date(),
        _DEBUG_WINDOWS[1][0].date(),
        _DEBUG_WINDOWS[1][1].date(),
    )

    results = []
    total_queries = len(_DEBUG_TERMS) * len(_DEBUG_WINDOWS)
    query_num = 0

    for win_start, win_end in _DEBUG_WINDOWS:
        month_key = win_start.strftime("%Y-%m")
        for term in _DEBUG_TERMS:
            query_num += 1
            logger.info(
                "[%d/%d] %s / %r",
                query_num,
                total_queries,
                month_key,
                term,
            )
            arts, info = _fetch_with_retry(term, win_start, win_end)

            result = {
                "query_num": query_num,
                "month": month_key,
                "term": term,
                "month_start": win_start.isoformat(),
                "month_end": win_end.isoformat(),
                "request_url": info.get("request_url"),
                "http_status": info.get("http_status"),
                "response_content_type": info.get("response_content_type"),
                "response_text_preview_first_500_chars": info.get("response_text_preview"),
                "raw_response_count": info.get("raw_response_count", 0),
                "parsed_records_count": len(arts),
                "retry_count": info.get("retry_count", 0),
                "error_type": info.get("error_type", "unknown"),
                "error_message": info.get("error_message"),
            }
            results.append(result)

            logger.info(
                "  → http_status=%s  error_type=%s  raw_count=%d",
                info.get("http_status"),
                info.get("error_type"),
                info.get("raw_response_count", 0),
            )
            if info.get("response_text_preview"):
                preview = info["response_text_preview"][:200].replace("\n", " ")
                logger.info("  → response preview: %s", preview)

            is_last = query_num == total_queries
            if not is_last:
                time.sleep(_INTER_QUERY_DELAY)

    # Classify outcome
    any_articles = sum(r["raw_response_count"] for r in results) > 0
    all_http_errors = all(
        r["error_type"] in ("http_429_rate_limited", "http_error", "network_error") for r in results
    )
    all_empty_200 = all(r["error_type"] == "empty_200_response" for r in results)

    from collections import Counter

    error_summary = dict(Counter(r["error_type"] for r in results))

    if any_articles:
        recommendation = (
            "ARTICLES FOUND with broad queries. "
            "Update config/sentiment_queries.yaml to use simpler single-term queries. "
            "Then delete the existing empty parquet and re-run collect_gdelt.py."
        )
        exit_code = 0
    elif all_empty_200:
        recommendation = (
            "ALL QUERIES returned empty HTTP 200. The GDELT DOC API responded successfully "
            "but returned no articles for any query. This indicates the API is reachable but "
            "the content index may have coverage gaps for the tested months, or the API "
            "requires specific query formatting. Root cause: empty_200_response. "
            "Sentiment remains NOT approved for Phase E."
        )
        exit_code = 1
    elif all_http_errors:
        recommendation = (
            "ALL QUERIES failed with HTTP errors. The GDELT DOC API is either rate-limiting "
            "all requests or is unreachable. Root cause: http_429_rate_limited / http_error. "
            "Sentiment remains NOT approved for Phase E."
        )
        exit_code = 2
    else:
        recommendation = (
            f"MIXED results: {error_summary}. "
            "Some queries succeeded (or returned empty 200) while others errored. "
            "Inspect the per-query diagnostics for details."
        )
        exit_code = 1

    # Write JSON report
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "debug_terms": _DEBUG_TERMS,
        "debug_windows": [
            {"start": w[0].isoformat(), "end": w[1].isoformat()} for w in _DEBUG_WINDOWS
        ],
        "total_queries": total_queries,
        "total_articles_found": sum(r["raw_response_count"] for r in results),
        "error_type_summary": error_summary,
        "recommendation": recommendation,
        "exit_code": exit_code,
        "query_results": results,
    }
    json_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    # Write MD report
    total_found = sum(r["raw_response_count"] for r in results)
    lines = [
        "# Phase D GDELT Debug Report",
        "",
        f"Generated: {datetime.now(UTC).isoformat()}",
        "",
        "## Purpose",
        "",
        "Tests 4 broad single-term queries on Jan 2025 and Feb 2025 to determine",
        "whether the GDELT DOC API can return *any* articles, and classify the root",
        "cause of the previous 0-article collection run.",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Debug terms tested | {len(_DEBUG_TERMS)} |",
        f"| Months tested | {len(_DEBUG_WINDOWS)} |",
        f"| Total queries | {total_queries} |",
        f"| Total articles found | {total_found} |",
        "",
        "## Error Classification",
        "",
        "| Error Type | Count |",
        "|-----------|-------|",
    ]
    for etype, cnt in sorted(error_summary.items(), key=lambda x: -x[1]):
        lines.append(f"| {etype} | {cnt} |")

    lines += [
        "",
        "## Recommendation",
        "",
        recommendation,
        "",
        "## Per-Query Results",
        "",
        "| Month | Term | HTTP | Error Type | Articles | Preview (first 100 chars) |",
        "|-------|------|------|-----------|---------|---------------------------|",
    ]
    for r in results:
        preview = (
            str(r.get("response_text_preview_first_500_chars") or "")[:100]
            .replace("|", "｜")
            .replace("\n", " ")
        )
        lines.append(
            f"| {r['month']} | `{r['term']}` | {r['http_status'] or '—'} "
            f"| {r['error_type']} | {r['raw_response_count']} | {preview} |"
        )

    lines += [
        "",
        "## Request URLs",
        "",
    ]
    for r in results:
        lines.append(f"- **{r['month']} / {r['term']}**: `{r['request_url']}`")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    logger.info("=" * 60)
    logger.info("DEBUG RESULT: %d/%d queries returned articles", total_found > 0, total_queries)
    logger.info("Error summary: %s", error_summary)
    logger.info("Recommendation: %s", recommendation)
    logger.info("=" * 60)
    logger.info("Reports written:")
    logger.info("  %s", json_path.relative_to(REPO_ROOT))
    logger.info("  %s", md_path.relative_to(REPO_ROOT))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
