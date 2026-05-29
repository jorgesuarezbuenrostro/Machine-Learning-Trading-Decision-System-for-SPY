# Reproducibility Guide

## Environment

- Python 3.10+
- Dependencies: see `pyproject.toml`
- Install: `make install` or `pip install -e ".[modeling]"`

## Data

Raw data is stored in `data/raw/` (gitignored) as immutable Parquet snapshots.
To re-fetch from scratch:

```bash
python scripts/ingest_raw.py     # fetch yfinance + FRED snapshots
```

MOVE Index requires manual download from CBOE/ICE (D1 waterfall Tier 1 or 2).
V1 CSV migration: `python scripts/_migrate_move_from_v1.py`

## Pipeline Execution Order

```bash
# Phase A-C
python scripts/build_clean.py
python scripts/build_splits.py
python scripts/build_features.py

# Phase E
python scripts/run_walk_forward_predictions.py
python scripts/run_phase_e_backtests.py
python scripts/run_experiment_matrix.py
python scripts/run_calibration_ablation.py
python scripts/run_feature_importance.py
python scripts/run_winner_selection.py

# Phase F (look-once; skip run_final_holdout.py if already executed)
python scripts/run_phase_f_pre_audit.py
python scripts/run_phase_f_freeze.py
python scripts/run_final_holdout.py     # SKIP if holdout_access.lock exists
python scripts/run_final_comparison.py
python scripts/run_final_sensitivity.py
python scripts/run_final_regime_analysis.py
python scripts/render_final_report.py
```

## Verification

```bash
python scripts/verify_phase.py --phase A
python scripts/verify_phase.py --phase B
python scripts/verify_phase.py --phase C
python scripts/verify_phase.py --phase D
python scripts/verify_phase.py --phase E
python scripts/verify_phase.py --phase F
```

## Holdout Integrity

The final holdout (`data/results/final_holdout/`) was accessed exactly once.
`state/holdout_access.lock` prevents re-execution of `run_final_holdout.py`.
`data/results/holdout_access.log` records all accesses with timestamp and git commit.

To verify holdout integrity:
```bash
python -c "
import json
from pathlib import Path
log = Path('data/results/holdout_access.log').read_text().strip()
entries = [json.loads(l) for l in log.splitlines() if l.strip()]
fh = [e for e in entries if e.get('holdout_id') == 'final_holdout']
print(f'final_holdout accesses: {len(fh)} (expected: 1)')
print(f'git commit at access: {fh[0][\"git_commit\"] if fh else \"N/A\"}')
"
```

## Artifact Checksums

Key result artifacts in `data/results/` are git-tracked.
SHA-256 checksums are available in sidecar `.meta.json` files.

## Walk-Forward Reproducibility

Walk-forward predictions are deterministic with `n_jobs=1` (which is used by default).
Re-running `run_walk_forward_predictions.py` will produce bit-identical `.parquet` files
if the feature panel, splits, and model configs are unchanged.

## Config Hash Verification

All runs record a `config_hash` (SHA-256 of canonical YAML + module git SHA).
This hash appears in artifact metadata and enables detecting unintended config changes.
