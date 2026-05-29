#!/usr/bin/env python
"""Build the clean aligned panel from raw snapshots and write to data/clean/.

Usage:
    python scripts/build_clean.py             # default V2 config/data/
    python scripts/build_clean.py --config v3 # V3 config/v3/ and data/clean/v3/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))  # noqa: E402

from spy_v2.config import config_hash, load_config  # noqa: E402
from spy_v2.logging import finalize_run, get_logger, init_run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="",
        help="Config subdirectory (e.g. 'v3' loads from config/v3/). Default: config/",
    )
    args = parser.parse_args()

    if args.config == "v3":
        from spy_v2.data_v3 import build_clean_panel_v3 as build_clean_panel  # noqa: E402
        from spy_v2.data_v3 import write_clean_panel_v3 as write_clean_panel  # noqa: E402

        config_dir = REPO_ROOT / "config" / "v3"
        clean_dir = REPO_ROOT / "data" / "clean" / "v3"
        data_module = REPO_ROOT / "src" / "spy_v2" / "data_v3.py"
    else:
        from spy_v2.data import build_clean_panel, write_clean_panel  # noqa: E402

        config_dir = REPO_ROOT / "config"
        clean_dir = REPO_ROOT / "data" / "clean"
        data_module = REPO_ROOT / "src" / "spy_v2" / "data.py"

    cfg = load_config(config_dir)
    run_id = init_run(cfg, "build_clean")
    log = get_logger("scripts.build_clean")

    try:
        df = build_clean_panel(cfg.data)
        log.info("Panel built: {rows} rows, {cols} columns", rows=len(df), cols=len(df.columns))

        cfg_h = config_hash(cfg, data_module)
        out_path = write_clean_panel(df, clean_dir, cfg_h)
        log.info("Clean panel written to {path}", path=str(out_path))

        finalize_run(run_id, "ok")
    except Exception as exc:
        finalize_run(run_id, "error", detail=str(exc))
        raise


if __name__ == "__main__":
    main()
