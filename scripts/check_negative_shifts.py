#!/usr/bin/env python
"""C8: Static check — no negative .shift() in src/spy_v2/features/.

Exits 0 if clean, exits 1 with diagnostics on any match.
Used by both the pre-commit hook and verify_phase.py --task C8.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from spy_v2.integrity import audit_negative_shifts  # noqa: E402


def main() -> int:
    features_dir = REPO_ROOT / "src" / "spy_v2" / "features"
    violations = audit_negative_shifts(features_dir)
    if not violations:
        print("[check_negative_shifts] OK — no negative shifts found in features/")
        return 0
    print(f"[check_negative_shifts] FAIL — {len(violations)} violation(s) found:")
    for fname, lineno, content in violations:
        print(f"  {fname}:{lineno}: {content.strip()}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
