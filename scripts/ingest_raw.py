#!/usr/bin/env python
"""Fetch and snapshot all raw data sources defined in config/data.yaml.

Usage:
    python scripts/ingest_raw.py            # skip already-covered snapshots
    python scripts/ingest_raw.py --refresh  # force re-fetch all sources
    python scripts/ingest_raw.py --config v3  # use config/v3/ directory
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))  # noqa: E402

from dotenv import load_dotenv  # noqa: E402

load_dotenv(REPO_ROOT / ".env")

from spy_v2.config import load_config  # noqa: E402
from spy_v2.ingest import snapshot_raw  # noqa: E402
from spy_v2.logging import finalize_run, get_logger, init_run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Force re-fetch all sources")
    parser.add_argument(
        "--config",
        default="",
        help="Config subdirectory (e.g. 'v3' loads from config/v3/). Default: config/",
    )
    args = parser.parse_args()

    config_dir = REPO_ROOT / "config" / args.config if args.config else REPO_ROOT / "config"
    cfg = load_config(config_dir)
    run_id = init_run(cfg, "ingest_raw")
    log = get_logger("scripts.ingest_raw")

    try:
        log.info("Starting raw ingestion (force_refresh={refresh})", refresh=args.refresh)
        paths = snapshot_raw(cfg.data, force_refresh=args.refresh)
        log.info("Ingestion complete — {n} sources registered", n=len(paths))
        for name, path in sorted(paths.items()):
            log.info("  {name}: {path}", name=name, path=str(path))
        finalize_run(run_id, "ok")
    except Exception as exc:
        finalize_run(run_id, "error", detail=str(exc))
        raise


if __name__ == "__main__":
    main()
