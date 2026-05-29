#!/usr/bin/env python
"""Build walk-forward splits from config and write to data/splits/.

Usage:
    python scripts/build_splits.py             # default V2 config/splits/
    python scripts/build_splits.py --config v3 # V3 config/v3/ and data/splits/v3/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))  # noqa: E402

from spy_v2.config import config_hash, load_config  # noqa: E402
from spy_v2.logging import finalize_run, get_logger, init_run  # noqa: E402
from spy_v2.splits import generate_walk_forward_folds, write_folds  # noqa: E402

SPLITS_MODULE = REPO_ROOT / "src" / "spy_v2" / "splits.py"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="",
        help="Config subdirectory (e.g. 'v3' loads from config/v3/). Default: config/",
    )
    args = parser.parse_args()

    if args.config == "v3":
        config_dir = REPO_ROOT / "config" / "v3"
        splits_dir = REPO_ROOT / "data" / "splits" / "v3"
    else:
        config_dir = REPO_ROOT / "config"
        splits_dir = REPO_ROOT / "data" / "splits"

    cfg = load_config(config_dir)
    run_id = init_run(cfg, "build_splits")
    log = get_logger("scripts.build_splits")

    try:
        folds = generate_walk_forward_folds(
            cfg.splits,
            cfg.data.window_start,
            cfg.data.holdout_start,
        )
        log.info("Generated {n} walk-forward folds", n=len(folds))

        cfg_h = config_hash(cfg, SPLITS_MODULE)
        out_path = write_folds(folds, splits_dir, cfg_h)
        log.info("Splits written to {path}", path=str(out_path))

        finalize_run(run_id, "ok")
    except Exception as exc:
        finalize_run(run_id, "error", detail=str(exc))
        raise


if __name__ == "__main__":
    main()
