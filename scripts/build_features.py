#!/usr/bin/env python
"""C9/D7: Feature panel build CLI.

Loads the clean panel, builds the full feature panel (all non-sentiment
features + target), runs leakage audits, and writes the result with
sidecar metadata to data/features/.

With --include-sentiment: joins the daily sentiment panel (17 Phase C
reserved contracts) to produce features_with_sentiment_<hash>.parquet.

Usage:
    python scripts/build_features.py
    python scripts/build_features.py --include-sentiment finbert
    python scripts/build_features.py --include-sentiment lm
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.config import load_config  # noqa: E402
from spy_v2.data import load_clean_panel  # noqa: E402
from spy_v2.pipeline import build_feature_panel, write_feature_panel  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="",
        help="Config subdirectory (e.g. 'v3'). Default: V2.",
    )
    parser.add_argument(
        "--include-sentiment",
        choices=["finbert", "lm"],
        default=None,
        help="Include sentiment features from this scorer",
    )
    args = parser.parse_args()

    is_v3 = args.config == "v3"

    if is_v3 and args.include_sentiment is not None:
        print("[ERROR] --include-sentiment is not supported with --config v3 (sentiment dropped in V3)")
        sys.exit(1)

    if is_v3:
        import time as _time  # noqa: PLC0415

        from spy_v2.config import load_config as _load_config  # noqa: PLC0415
        from spy_v2.data_v3 import load_clean_panel_v3  # noqa: PLC0415
        from spy_v2.pipeline_v3 import (  # noqa: PLC0415
            build_feature_panel_v3,
            write_feature_panel_v3,
        )

        cfg_dir = REPO_ROOT / "config" / "v3"
        cfg = _load_config(cfg_dir)
        clean_dir = REPO_ROOT / "data" / "clean" / "v3"
        jsons = sorted(clean_dir.glob("panel_*.json"))
        if not jsons:
            raise FileNotFoundError("No V3 clean panel found. Run `python scripts/build_clean.py --config v3` first.")
        sidecar = json.loads(max(jsons, key=lambda p: p.stat().st_mtime).read_text())
        config_hash = sidecar["config_hash"]

        print("[1/4] Loading V3 clean panel...")
        panel = load_clean_panel_v3(clean_dir, config_hash)
        print(f"       Panel: {panel.index[0].date()} to {panel.index[-1].date()}, {len(panel)} rows")

        print("[2/4] Building V3 feature panel...")
        t0 = _time.perf_counter()
        feature_panel = build_feature_panel_v3(panel, cfg, config_dir=cfg_dir)
        elapsed = _time.perf_counter() - t0
        print(f"       Features: {len(feature_panel.columns) - 1} features x {len(feature_panel)} rows")
        print(f"       Build time: {elapsed:.1f}s")
        if elapsed > 120:
            print(f"[WARNING] Build took {elapsed:.1f}s -- exceeds 120s budget")

        print("[3/4] Writing V3 feature panel...")
        output_dir = REPO_ROOT / "data" / "features" / "v3"
        parquet_path = write_feature_panel_v3(feature_panel, {}, output_dir, config_hash)
        print(f"       Output: {parquet_path}")

        print("[4/4] Sanity checks...")
        print(f"       Date range: {feature_panel.index[0].date()} to {feature_panel.index[-1].date()}")
        non_target_cols = [c for c in feature_panel.columns if c != "target"]
        print(f"       Total features: {len(non_target_cols)}")
        holdout_start = cfg.data.holdout_start
        assert all(
            d.date() < holdout_start for d in feature_panel.index
        ), "FAIL: holdout rows present in V3 feature panel"
        uso_cols = [c for c in feature_panel.columns if c.startswith("uso_")]
        assert uso_cols == [], f"FAIL: uso_ columns found in V3 panel: {uso_cols}"
        print("       All checks passed.")
        print(f"\n[DONE] V3 feature panel written to {parquet_path}")
        return

    cfg = load_config(REPO_ROOT / "config")

    # --- 1. Load clean panel ---
    print("[1/4] Loading clean panel...")
    clean_dir = REPO_ROOT / "data" / "clean"
    jsons = sorted(clean_dir.glob("panel_*.json"))
    if not jsons:
        raise FileNotFoundError("No clean panel found. Run `python scripts/build_clean.py` first.")
    sidecar = json.loads(max(jsons, key=lambda p: p.stat().st_mtime).read_text())
    config_hash = sidecar["config_hash"]
    panel = load_clean_panel(clean_dir, config_hash)
    print(f"       Panel: {panel.index[0].date()} to {panel.index[-1].date()}, {len(panel)} rows")

    # --- 2. Build feature panel ---
    print("[2/4] Building feature panel...")
    t0 = time.perf_counter()
    feature_panel = build_feature_panel(panel, cfg)
    elapsed = time.perf_counter() - t0
    print(f"       Features: {len(feature_panel.columns) - 1} features × {len(feature_panel)} rows")
    print(f"       Build time: {elapsed:.1f}s")

    if elapsed > 60:
        print(f"[WARNING] Build took {elapsed:.1f}s — exceeds 60s budget")

    # --- 3. Optionally join sentiment ---
    if args.include_sentiment is not None:
        scorer = args.include_sentiment
        print(f"[2b/4] Joining sentiment features (scorer={scorer})...")
        from spy_v2.features.sentiment import join_sentiment_panel  # noqa: PLC0415
        from spy_v2.sentiment.queries import load_query_config, query_hash  # noqa: PLC0415

        query_cfg = load_query_config(REPO_ROOT / "config")
        qhash = query_hash(query_cfg)
        sent_path = REPO_ROOT / "data" / "features" / f"sentiment_daily_{qhash}.parquet"
        if not sent_path.exists():
            raise FileNotFoundError(
                f"Sentiment daily panel not found: {sent_path}\n" "Run: python scripts/build_daily_sentiment.py first."
            )
        import pandas as pd  # noqa: PLC0415

        sentiment_daily = pd.read_parquet(sent_path)
        sentiment_daily.index = pd.to_datetime(sentiment_daily.index)

        feature_panel, sent_meta = join_sentiment_panel(
            feature_panel, sentiment_daily, REPO_ROOT / "config", scorer=scorer, query_hash=qhash
        )
        print(f"       Sentiment columns added: {sent_meta['sentiment_column_count']}")
    else:
        sent_meta = None

    # --- 3. Write output ---
    print("[3/4] Writing feature panel...")
    output_dir = REPO_ROOT / "data" / "features"
    if args.include_sentiment is not None:
        # Write sentiment-augmented panel directly (different name to preserve Phase C artifact)
        import hashlib as _hl  # noqa: PLC0415

        parquet_path = output_dir / f"features_with_sentiment_{args.include_sentiment}_{config_hash}.parquet"
        output_dir.mkdir(parents=True, exist_ok=True)
        feature_panel.to_parquet(parquet_path, index=True)
        meta_path = parquet_path.with_suffix(".meta.json")
        meta_content = {
            "row_count": len(feature_panel),
            "feature_count": len(feature_panel.columns) - 1,
            "date_start": str(feature_panel.index[0].date()),
            "date_end": str(feature_panel.index[-1].date()),
            "sha256": _hl.sha256(parquet_path.read_bytes()).hexdigest(),
            "sentiment": sent_meta,
        }
        import json as _json  # noqa: PLC0415

        meta_path.write_text(_json.dumps(meta_content, indent=2), encoding="utf-8")
    else:
        parquet_path = write_feature_panel(feature_panel, {}, output_dir, config_hash)
    print(f"       Output: {parquet_path}")

    # --- 4. Sanity checks ---
    print("[4/4] Sanity checks...")
    print(f"       Date range: {feature_panel.index[0].date()} to {feature_panel.index[-1].date()}")
    non_target_cols = [c for c in feature_panel.columns if c != "target"]
    print(f"       Total features: {len(non_target_cols)}")
    n_numeric = len(feature_panel.select_dtypes(include=["number"]).columns)
    print(f"       Numeric columns (incl. target): {n_numeric}")
    holdout_start = cfg.data.holdout_start
    assert all(d.date() < holdout_start for d in feature_panel.index), "FAIL: holdout rows present in feature panel"
    print("       All checks passed.")
    print(f"\n[DONE] Feature panel written to {parquet_path}")


if __name__ == "__main__":
    main()
