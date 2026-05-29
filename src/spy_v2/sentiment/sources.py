"""GDELT V2 DOC API client for Phase D article collection.

Rate-limit policy:
  - 30 seconds between monthly queries (avoids 429s over a full collection run).
  - 3 retries on 429/5xx with exponential backoff starting at 60 s.
  - Timeout hard-cap: 30 s per request.

Collection window:
  - Starts at trainable_start minus sentiment_warmup_days calendar days.
  - Hard-capped at holdout_start - 1 calendar day (records past cap are dropped).
  - Any record past the cap is dropped with a logged warning.

Checkpointing:
  - Each (month, term) query is written to a checkpoint file immediately
    after a successful fetch, so the collection can be interrupted and
    resumed without re-fetching completed months.
  - Pass checkpoint_dir to collect_gdelt_monthly() to enable.
  - Checkpoint files: <checkpoint_dir>/<YYYY-MM>_<term_idx>.json

Diagnostics:
  - Each query attempt records: request_url, http_status,
    response_content_type, response_text_preview_first_500_chars (first 500
    chars of response body), raw_response_count (articles in raw JSON before
    normalization), parsed_records_count (after normalization, before cap
    filter), records_after_required_fields (non-empty url+title+seendate),
    retry_count, error_type, error_message.
  - error_type values:
      success               — HTTP 200, non-empty articles array
      empty_200_response    — HTTP 200, empty or missing articles array
      parser_error          — HTTP 200, JSON parse failure
      http_429_rate_limited — HTTP 429
      http_error            — other HTTP error (5xx, etc.)
      query_format_error    — HTTP 400 (bad query syntax)
      network_error         — connection/timeout/other network exception
      unknown               — unexpected failure path
      from_checkpoint       — loaded from checkpoint, no HTTP call made
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.error import HTTPError

logger = logging.getLogger(__name__)

_GDELT_DOC_BASE = "https://api.gdeltproject.org/api/v2/doc/doc"
_MAX_RECORDS = 250
_REQUEST_TIMEOUT = 30
_INTER_QUERY_DELAY = 30  # seconds between monthly queries
_RETRY_BASE_DELAY = 60  # seconds; doubled on each retry
_MAX_RETRIES = 3


# ---------------------------------------------------------------------------
# URL building
# ---------------------------------------------------------------------------


def _build_gdelt_url(
    term: str,
    start: datetime,
    end: datetime,
    max_records: int = _MAX_RECORDS,
) -> str:
    import urllib.parse

    params = {
        "query": term,
        "STARTDATETIME": start.strftime("%Y%m%d%H%M%S"),
        "ENDDATETIME": end.strftime("%Y%m%d%H%M%S"),
        "mode": "artlist",
        "MAXRECORDS": str(max_records),
        "format": "json",
    }
    return _GDELT_DOC_BASE + "?" + urllib.parse.urlencode(params)


# ---------------------------------------------------------------------------
# Low-level fetch with diagnostics
# ---------------------------------------------------------------------------


def _fetch_gdelt_artlist(
    term: str,
    start: datetime,
    end: datetime,
    max_records: int = _MAX_RECORDS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Single GDELT DOC API call; returns (articles, fetch_info).

    fetch_info keys: request_url, http_status, response_content_type,
    response_text_preview, raw_response_count, error_type, error_message.
    Never raises — all errors are captured in fetch_info.
    """
    import urllib.request

    url = _build_gdelt_url(term, start, end, max_records)
    info: dict[str, Any] = {
        "request_url": url,
        "http_status": None,
        "response_content_type": None,
        "response_text_preview": None,
        "raw_response_count": 0,
        "error_type": "unknown",
        "error_message": None,
    }

    try:
        with urllib.request.urlopen(url, timeout=_REQUEST_TIMEOUT) as resp:
            info["http_status"] = resp.status
            info["response_content_type"] = resp.headers.get("Content-Type", "")
            body = resp.read().decode("utf-8").strip()

        info["response_text_preview"] = body[:500]

        if not body:
            info["error_type"] = "empty_200_response"
            info["error_message"] = "Response body was empty"
            return [], info

        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            info["error_type"] = "parser_error"
            info["error_message"] = str(exc)
            return [], info

        articles = parsed.get("articles") or []
        info["raw_response_count"] = len(articles)
        if articles:
            info["error_type"] = "success"
        else:
            info["error_type"] = "empty_200_response"
            info["error_message"] = "HTTP 200 but 'articles' field was null or empty"
        return articles, info

    except HTTPError as exc:
        info["http_status"] = exc.code
        try:
            err_body = exc.read().decode("utf-8", errors="replace").strip()
            info["response_text_preview"] = err_body[:500]
        except Exception:
            pass
        info["error_message"] = f"HTTP {exc.code}: {exc.reason}"
        if exc.code == 429:
            info["error_type"] = "http_429_rate_limited"
        elif exc.code == 400:
            info["error_type"] = "query_format_error"
        else:
            info["error_type"] = "http_error"
        return [], info

    except Exception as exc:
        info["error_message"] = str(exc)
        info["error_type"] = "network_error"
        return [], info


def _fetch_with_retry(
    term: str,
    start: datetime,
    end: datetime,
    max_records: int = _MAX_RECORDS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch with exponential backoff on 429/5xx; returns (articles, fetch_info).

    fetch_info includes all _fetch_gdelt_artlist fields plus retry_count.
    Non-retryable outcomes (success, empty_200, parser error, query format
    error, network error) are returned immediately without retry.
    """
    delay = _RETRY_BASE_DELAY
    last_info: dict[str, Any] = {
        "request_url": _build_gdelt_url(term, start, end, max_records),
        "http_status": None,
        "response_content_type": None,
        "response_text_preview": None,
        "raw_response_count": 0,
        "error_type": "unknown",
        "error_message": "No attempt made",
        "retry_count": 0,
    }

    for attempt in range(_MAX_RETRIES):
        articles, info = _fetch_gdelt_artlist(term, start, end, max_records)
        last_info = {**info, "retry_count": attempt}

        error_type = info.get("error_type", "unknown")
        http_status = info.get("http_status")

        # Non-retryable outcomes — return immediately
        if error_type in (
            "success",
            "empty_200_response",
            "parser_error",
            "query_format_error",
            "network_error",
            "unknown",
        ):
            return articles, last_info

        # Retryable: 429 or 5xx
        if http_status in (429, 500, 502, 503, 504) and attempt < _MAX_RETRIES - 1:
            logger.warning(
                "GDELT %s on attempt %d/%d; sleeping %ds",
                http_status,
                attempt + 1,
                _MAX_RETRIES,
                delay,
            )
            time.sleep(delay)
            delay *= 2
            continue

        return [], last_info

    return [], last_info


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------


def _article_hash(article: dict[str, Any]) -> str:
    url = article.get("url", "")
    seendate = article.get("seendate", "")
    return hashlib.sha256(f"{url}\x00{seendate}".encode()).hexdigest()[:16]


def normalize_article(article: dict[str, Any], retrieval_ts: str) -> dict[str, Any]:
    """Return a canonical article record with all required fields."""
    return {
        "article_hash": _article_hash(article),
        "url": article.get("url", ""),
        "title": article.get("title", ""),
        "seendate": article.get("seendate", ""),
        "domain": article.get("domain", ""),
        "language": article.get("language", ""),
        "sourcecountry": article.get("sourcecountry", ""),
        "retrieval_timestamp": retrieval_ts,
    }


# ---------------------------------------------------------------------------
# Checkpointing helpers
# ---------------------------------------------------------------------------


def _checkpoint_path(checkpoint_dir: Path, month_key: str, term_idx: int) -> Path:
    return checkpoint_dir / f"{month_key}_{term_idx:02d}.json"


def _load_checkpoint(path: Path) -> list[dict[str, Any]] | None:
    """Return articles from checkpoint or None if not present."""
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def _save_checkpoint(path: Path, articles: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(articles), encoding="utf-8")


# ---------------------------------------------------------------------------
# Monthly collection loop
# ---------------------------------------------------------------------------


def collect_gdelt_monthly(
    terms: list[str],
    collection_start: datetime,
    collection_end: datetime,
    holdout_start: datetime,
    checkpoint_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect GDELT articles month-by-month from collection_start to collection_end.

    Returns (articles, metadata) where metadata contains:
      per_query_row_counts  — one entry per (month/term) combination, even
                              when count = 0; never empty if queries attempted
      monthly_counts        — one entry per month in the window
      errors                — list of error strings for non-200 / non-empty failures
      query_diagnostics     — list of per-query diagnostic records (see module
                              docstring for field descriptions)

    If checkpoint_dir is provided, each (month, term) result is saved to disk
    immediately. On re-run, completed checkpoints are loaded instead of
    re-fetching, allowing interrupted runs to resume from where they left off.
    """
    cap = holdout_start - timedelta(days=1)
    retrieval_ts = datetime.now(UTC).isoformat()

    articles: list[dict[str, Any]] = []
    per_query_counts: dict[str, int] = {}
    monthly_counts: dict[str, int] = {}
    errors: list[str] = []
    diagnostics: list[dict[str, Any]] = []

    # Build monthly windows
    cur = collection_start.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    if cur > collection_start:
        cur -= timedelta(days=32)
        cur = cur.replace(day=1)

    windows: list[tuple[datetime, datetime]] = []
    while cur <= collection_end:
        if cur.month == 12:
            next_month = cur.replace(year=cur.year + 1, month=1, day=1)
        else:
            next_month = cur.replace(month=cur.month + 1, day=1)
        win_start = max(cur, collection_start)
        win_end = min(next_month - timedelta(seconds=1), collection_end, cap)
        if win_start <= win_end:
            windows.append((win_start, win_end))
        cur = next_month

    n_windows = len(windows)
    n_terms = len(terms)
    total_queries = n_windows * n_terms
    logger.info(
        "Collecting %d monthly windows, %d terms each (%d total queries)",
        n_windows,
        n_terms,
        total_queries,
    )
    if checkpoint_dir:
        completed = sum(
            1
            for i, _ in enumerate(windows)
            for j in range(n_terms)
            if _checkpoint_path(checkpoint_dir, windows[i][0].strftime("%Y-%m"), j).exists()
        )
        logger.info(
            "Checkpoint dir: %s (%d/%d already done)", checkpoint_dir, completed, total_queries
        )

    for i, (win_start, win_end) in enumerate(windows):
        month_key = win_start.strftime("%Y-%m")
        monthly_counts[month_key] = 0

        for j, term in enumerate(terms):
            query_key = f"{month_key}/{term[:30]}"

            # Check checkpoint
            ckpt: list[dict[str, Any]] | None = None
            if checkpoint_dir is not None:
                ckpt = _load_checkpoint(_checkpoint_path(checkpoint_dir, month_key, j))

            if ckpt is not None:
                logger.info(
                    "[%d/%d] %s (from checkpoint, %d articles)",
                    i + 1,
                    n_windows,
                    query_key,
                    len(ckpt),
                )
                per_query_counts[query_key] = len(ckpt)
                monthly_counts[month_key] += len(ckpt)
                articles.extend(ckpt)
                diagnostics.append(
                    {
                        "query_name": query_key,
                        "query_string": term,
                        "month_start": win_start.isoformat(),
                        "month_end": win_end.isoformat(),
                        "request_url": None,
                        "http_status": None,
                        "response_content_type": None,
                        "response_text_preview_first_500_chars": None,
                        "raw_response_count": len(ckpt),
                        "parsed_records_count": len(ckpt),
                        "records_after_required_fields": len(ckpt),
                        "retry_count": 0,
                        "error_type": "from_checkpoint",
                        "error_message": None,
                    }
                )
                continue

            # Fetch from API
            logger.info("[%d/%d] %s", i + 1, n_windows, query_key)
            arts, fetch_info = _fetch_with_retry(term, win_start, win_end)

            error_type = fetch_info.get("error_type", "unknown")
            if error_type not in ("success", "empty_200_response"):
                errors.append(f"{query_key}: {error_type}: {fetch_info.get('error_message')}")

            # Normalize raw articles
            normalized_all = [normalize_article(a, retrieval_ts) for a in arts]
            parsed_count = len(normalized_all)
            records_with_required = sum(
                1 for r in normalized_all if r.get("url") and r.get("title") and r.get("seendate")
            )

            # Apply holdout cap filter
            normalized: list[dict[str, Any]] = []
            for rec in normalized_all:
                if rec["seendate"] and rec["seendate"][:8] > cap.strftime("%Y%m%d"):
                    logger.warning("Dropping record past cap: %s", rec["seendate"])
                    continue
                normalized.append(rec)

            per_query_counts[query_key] = len(normalized)
            monthly_counts[month_key] += len(normalized)
            articles.extend(normalized)

            diagnostics.append(
                {
                    "query_name": query_key,
                    "query_string": term,
                    "month_start": win_start.isoformat(),
                    "month_end": win_end.isoformat(),
                    "request_url": fetch_info.get("request_url"),
                    "http_status": fetch_info.get("http_status"),
                    "response_content_type": fetch_info.get("response_content_type"),
                    "response_text_preview_first_500_chars": fetch_info.get(
                        "response_text_preview"
                    ),
                    "raw_response_count": fetch_info.get("raw_response_count", 0),
                    "parsed_records_count": parsed_count,
                    "records_after_required_fields": records_with_required,
                    "retry_count": fetch_info.get("retry_count", 0),
                    "error_type": error_type,
                    "error_message": fetch_info.get("error_message"),
                }
            )

            # Save checkpoint for both successful and empty-200 fetches
            # (empty checkpoint = "this query ran, got 0" — prevents re-fetching on resume)
            if checkpoint_dir is not None and error_type in (
                "success",
                "empty_200_response",
            ):
                _save_checkpoint(_checkpoint_path(checkpoint_dir, month_key, j), normalized)

            is_last = i == len(windows) - 1 and j == len(terms) - 1
            if not is_last:
                time.sleep(_INTER_QUERY_DELAY)

    metadata = {
        "retrieval_timestamp": retrieval_ts,
        "collection_start": collection_start.isoformat(),
        "collection_end": collection_end.isoformat(),
        "holdout_cap": cap.isoformat(),
        "per_query_row_counts": per_query_counts,
        "monthly_counts": monthly_counts,
        "total_rows": len(articles),
        "errors": errors,
        "query_diagnostics": diagnostics,
    }
    return articles, metadata
