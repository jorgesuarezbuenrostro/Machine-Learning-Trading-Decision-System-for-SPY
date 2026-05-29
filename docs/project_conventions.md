# Project Conventions

## Language and environment
- Python 3.11
- No Spark, no Databricks, no databases
- Local Parquet only (pyarrow)
- pandas_market_calendars for all NYSE calendar operations
- No hardcoded dates or times anywhere

## File paths
- raw data: data/raw/ (immutable, never edited after write)
- processed: data/processed/
- features: data/features/
- results: data/results/
- state: state/ (look-once lock files, freeze artifacts)
- reports: reports/
- configs: config/ (all choices in YAML, not in code)

## Naming
- Feature names match Phase C registry exactly
- Config files are hashed; hash stored in metadata
- Output files include config hash in filename

## Testing
- pytest for all tests
- Every module has a corresponding test file
- Acceptance criteria in phase docs = test cases

## What never happens
- No neural networks
- No sklearn GridSearchCV exhaustive search
- No shift(-n) anywhere except targets.py
- No hardcoded 16:00 ET for market close
- No writing to config/experiment_matrix.yaml from Phase D