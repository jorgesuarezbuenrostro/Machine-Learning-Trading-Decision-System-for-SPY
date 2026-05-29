#!/usr/bin/env python
"""F7: Render poster assets. Requires pandoc + latex for PDF.

Writes presentation/poster.pdf (if pandoc available)
and presentation/poster_figure_pack/ directory.
"""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    src = REPO_ROOT / "presentation" / "poster_source.md"
    out = REPO_ROOT / "presentation" / "poster.pdf"

    if not src.exists():
        logger.error("poster_source.md not found")
        sys.exit(1)

    # Figure pack directory
    fig_dir = REPO_ROOT / "presentation" / "poster_figure_pack"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Copy key reports charts if they exist
    for chart in ("equity_curves.png", "drawdown_curves.png", "rolling_sharpe.png"):
        src_chart = REPO_ROOT / "reports" / chart
        if src_chart.exists():
            import shutil  # noqa: PLC0415

            shutil.copy2(src_chart, fig_dir / chart)
            logger.info("Copied %s to poster_figure_pack/", chart)

    # Attempt pandoc PDF generation
    try:
        result = subprocess.run(
            [
                "pandoc",
                str(src),
                "-o",
                str(out),
                "--pdf-engine=xelatex",
                "-V",
                "geometry:margin=1in",
                "-V",
                "fontsize=11pt",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode == 0:
            logger.info("Wrote poster.pdf via pandoc")
        else:
            logger.warning("pandoc failed: %s", result.stderr[:500])
            logger.info("poster_source.md is the authoritative source; PDF can be generated manually.")
    except FileNotFoundError:
        logger.warning("pandoc not found. Install pandoc + xelatex to render poster.pdf.")
        logger.info("poster_source.md is the authoritative poster source document.")
    except subprocess.TimeoutExpired:
        logger.warning("pandoc timed out")


if __name__ == "__main__":
    main()
