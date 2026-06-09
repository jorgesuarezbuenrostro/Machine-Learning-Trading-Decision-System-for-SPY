# Phase A — Claude Code Task Instructions (v2)

**Project:** DAMO-699 Capstone — SPY Trading Decision System V3
**Phase:** A (Foundation) — Weeks 1–2
**Scope:** Scaffold, config, logging, integrity, splits, raw ingestion (yfinance + manual + FRED), data cleaning
**Exit gate:** `python scripts/verify_phase.py --phase A` returns 0 and produces `reports/phase_a_report.md`

---

## How to use this document

Work tasks in order A1 → A8. Do not skip ahead. Do not write code from later phases (features, targets, models, sentiment, strategy backtest) — Phase A stubs those modules with `NotImplementedError`. Each task has Goal, Inputs, Outputs, Implementation notes, Acceptance criteria, Verification. Run `python scripts/verify_phase.py --task A<n>` after each task; do not advance on failures.

---

## 0. Pre-flight decisions (locked)

| ID | Decision | Resolution |
|---|---|---|
| D1 | MOVE data source | Three-tier waterfall. Tier 1: V1 CSV → `data/raw/manual/move_index.parquet` with provenance in `data/raw/manual/MOVE_provenance.md`. Tier 2: manual CBOE/ICE bulk download for dates past V1 coverage, appended with new provenance entry. Tier 3 (deferred to Phase C): TLT realized-vol substitute if Tier 2 cannot be sourced cleanly. yfinance `^MOVE` is forbidden — static check enforces this. |
| D2 | yfinance reproducibility | Snapshot-once. `data/raw/yfinance/<symbol>/<fetch_iso_date>.parquet` + manifest with sha256. Downstream code reads snapshots only. `--refresh` re-fetches and writes `yfinance_retroactive_change` audit event when historical values differ. |
| D3 | SPY return basis | Total return via `auto_adjust=True`. Same series for strategy underlying, strategy returns, and both buy-and-hold benchmarks. |
| D4 | Look-once mechanism | Git-tracked deterrent. Access log at `data/results/holdout_access.log` (JSONL, git-tracked, append-only). Second access raises `HoldoutAlreadyTouchedError` unless `--override-holdout-lock` flag is set; override writes a second log record. Decorator reads the access log directly — no separate state file. |
| D5 | Config hash inputs | `sha256(canonical_yaml_bytes ‖ module_git_sha)`. No Python or library versions. Dirty modules emit a verifier warning. |
| D6 | Phase A scope | Scaffold, config, logging, integrity, splits, ingestion (yfinance + manual + FRED), data cleaning. No features, targets, models, sentiment, or backtest. |
| N1 | FRED ingestion | Capability in Phase A. Sentinel series (DGS10) only to validate pipeline end-to-end. Full series list deferred to Phase C. API key in `.env` (gitignored) with committed `.env.example`. |
| N2 | Directory layout | `data/raw/`, `data/clean/`, `data/features/`, `data/splits/` gitignored; `data/results/` git-tracked. `state/audit.jsonl` for general run lifecycle. No `state/holdout_touched.json` — access log is single source of truth. |
| N3 | TLT contingency | Ingest unconditionally in Phase A. Substitution decision lives in Phase C feature code. |

---

## 1. Repository structure (locked)

```
repo/
├── pyproject.toml
├── README.md
├── Makefile
├── .gitignore
├── .env.example                    # committed
├── .pre-commit-config.yaml
├── config/
│   ├── data.yaml
│   ├── splits.yaml
│   ├── costs.yaml
│   ├── models.yaml                 # stub: {_phase: E}
│   └── strategy.yaml               # stub: {_phase: B}
├── src/spy_v2/
│   ├── __init__.py
│   ├── config.py
│   ├── logging.py
│   ├── integrity.py
│   ├── splits.py
│   ├── ingest.py
│   ├── data.py
│   ├── features.py                 # stub
│   ├── targets.py                  # stub
│   ├── models.py                   # stub
│   ├── evaluation.py               # stub
│   ├── strategy.py                 # stub
│   └── reporting.py                # stub
├── tests/
│   ├── test_config.py
│   ├── test_logging.py
│   ├── test_integrity.py
│   ├── test_splits.py
│   ├── test_ingest.py
│   └── test_data.py
├── scripts/
│   ├── ingest_raw.py
│   ├── _migrate_move_from_v1.py    # one-time, committed
│   ├── build_clean.py
│   ├── build_splits.py
│   └── verify_phase.py
├── data/
│   ├── raw/                        # gitignored
│   │   ├── yfinance/<symbol>/
│   │   ├── manual/
│   │   │   ├── move_index.parquet
│   │   │   ├── MOVE_provenance.md
│   │   │   └── README.md
│   │   └── fred/<series_id>/
│   ├── clean/                      # gitignored, regenerable
│   ├── features/                   # gitignored (Phase C)
│   ├── splits/                     # gitignored, regenerable
│   └── results/                    # GIT-TRACKED
│       └── holdout_access.log
├── state/                          # gitignored
│   └── audit.jsonl
└── reports/                        # gitignored content; .gitkeep tracked
    └── phase_a_report.md           (produced by verifier)
```

`.gitignore` excludes: `data/raw/`, `data/clean/`, `data/features/`, `data/splits/`, `state/`, `reports/*.md`, `.env`, `__pycache__/`, `.venv/`, `*.egg-info/`, `.pytest_cache/`, `.ruff_cache/`, `.mypy_cache/`. `data/results/` and `.env.example` are tracked.

---

## Task A1: Repository scaffold and tooling

**Goal.** Reproducible Python project with locked dependencies, formatting, linting, and a working test harness.

**Inputs.** Empty repo (or repo containing only this doc and the Master decision log).

**Outputs.**
- `pyproject.toml` with project metadata, dependencies in compatible ranges, `[project.optional-dependencies.modeling]` for Phase D+ heavy deps.
- `Makefile` with targets: `install`, `lint`, `test`, `clean`, `verify-a`.
- `.pre-commit-config.yaml` with ruff (lint + format) and check-yaml.
- `README.md` skeleton: quickstart, link to this document, link to the Master decision log.
- `.env.example` with `FRED_API_KEY=` and any other future env vars commented.
- Directory tree from §1 created. Every Python package directory has `__init__.py`. Every stub module raises `NotImplementedError("Module <name> is implemented in Phase <X>")`.
- `.gitignore` per §1.

**Implementation notes.**
- Python 3.11. Pin in `pyproject.toml` and `verify_phase.py`.
- Core deps (pin majors, leave minors): `pandas`, `numpy`, `pyarrow`, `yfinance`, `fredapi`, `pydantic>=2`, `pyyaml`, `python-dateutil`, `python-dotenv`, `loguru`, `pandas-market-calendars`, `pytest`, `pytest-mock`, `ruff`, `pre-commit`.
- Heavy deps (`scikit-learn`, `lightgbm`, `transformers`, `praw`, etc.) go in `modeling` extras. Not installed in Phase A.
- Use `uv` or `pip + pyproject.toml`. Pick one; document choice in README.

**Acceptance criteria.**
- [ ] `make install` succeeds in fresh venv.
- [ ] `make lint` clean.
- [ ] `make test` runs 0 tests, exits 0.
- [ ] `python -c "import spy_v2"` succeeds.
- [ ] `python -c "from spy_v2 import features; features.do_something()"` raises `NotImplementedError` with a Phase reference.
- [ ] Pre-commit hooks installed and pass on a no-op commit.
- [ ] `.env.example` exists and is committed; `.env` is gitignored.
- [ ] `data/results/` exists with `.gitkeep`; gitignored directories have `.gitkeep` files committed where appropriate.

**Verification.**
```bash
make install && make lint && make test
python scripts/verify_phase.py --task A1
```

---

## Task A2: Config system

**Goal.** Single source of truth for every tunable choice, with deterministic hashing.

**Inputs.** Task A1 complete.

**Outputs.**
- `src/spy_v2/config.py` exposing:
  - `class DataConfig(BaseModel)` — `window_start: date`, `window_end: date`, `holdout_start: date`, `symbols: dict[str, str]` (logical → source), `frequency: Literal["B"]`, `fred_series: list[str]` (Phase A: `["DGS10"]` sentinel only).
  - `class SplitsConfig(BaseModel)` — `min_train_days: int`, `test_fold_days: int`, `embargo_days: int`, `refit_frequency: Literal["M"]`, `expanding: bool = True`.
  - `class CostsConfig(BaseModel)` — `roundtrip_bps_sweep: list[float]`.
  - `class Config(BaseModel)` — top-level container, `frozen=True`.
  - `load_config(path: Path) -> Config` — loads, validates, raises descriptive errors.
  - `config_hash(cfg: Config, module_path: Path) -> str` — sha256 hex per D5.
  - `canonical_yaml(obj: dict) -> bytes` — sorted keys, no flow style, UTF-8 LF.
- `config/data.yaml`, `config/splits.yaml`, `config/costs.yaml` populated:
  - Window: 2020-03-27 to 2026-03-31. Holdout: 2025-10-01.
  - Symbols: `spy: SPY`, `vix: ^VIX`, `uso: USO`, `tlt: TLT`, `move: __manual__`.
  - FRED series: `[DGS10]`.
  - Splits: `min_train_days: 504`, `test_fold_days: 63`, `embargo_days: 10`, `refit_frequency: M`, `expanding: true`.
  - Costs: `[0, 5, 10, 25]`.
- `tests/test_config.py` covering: valid load, missing field, invalid date order (`holdout_start <= window_start` or `holdout_start > window_end`), `__manual__` sentinel accepted, hash determinism, hash insensitivity to comments and key order, hash sensitivity to semantic change.

**Implementation notes.**
- Pydantic v2, `model_config = ConfigDict(frozen=True)`.
- `canonical_yaml` round-trips: `canonical_yaml(yaml.safe_load(canonical_yaml(x))) == canonical_yaml(x)`. Test it.
- `config_hash` reads `module_path` git SHA via `git rev-parse HEAD:<module_path>`. If git is unavailable or file is dirty: hash incorporates literal `"dirty"` and emits a warning. Verifier treats `"dirty"` as a phase-boundary failure but not an in-development failure.
- Reject `^MOVE` and any yfinance-style MOVE ticker in `symbols.move` — enforce sentinel `__manual__` only.

**Acceptance criteria.**
- [ ] `Config` loads from disk without errors.
- [ ] Invalid YAML raises `ValidationError` with useful messages.
- [ ] `config_hash` stable across two calls in same process.
- [ ] `config_hash` stable across two subprocess calls.
- [ ] Comment-only YAML changes do not change the hash.
- [ ] Semantic YAML changes do change the hash.
- [ ] Setting `symbols.move` to anything other than `__manual__` raises `ValidationError` with a message referencing D1.
- [ ] `pytest tests/test_config.py` ≥ 8 cases passing.

**Verification.**
```bash
pytest tests/test_config.py -v
python scripts/verify_phase.py --task A2
```

---

## Task A3: Logging system

**Goal.** Structured, append-only, run-scoped logging that integrates with the integrity audit log.

**Inputs.** Task A2 complete.

**Outputs.**
- `src/spy_v2/logging.py`:
  - `def get_logger(name: str) -> Logger` — configured loguru logger with run_id bound.
  - `def init_run(config: Config, command: str) -> str` — generates run_id (`<UTC_isoformat>_<sha8>`), writes `run_start` to `state/audit.jsonl`, returns run_id.
  - `def finalize_run(run_id: str, status: Literal["ok", "error"], detail: str | None = None) -> None`.
- Console format: timestamp, level, module, message. File format: JSONL to `state/run_<run_id>.log`.
- `tests/test_logging.py`: run_id format, audit.jsonl append-only behavior, paired start/end records.

**Implementation notes.**
- run_id: `2026-05-16T143022Z_a1b2c3d4`; hex is first 8 chars of `config_hash`.
- Audit record schema: `{"ts": iso, "run_id": str, "event": str, "payload": dict}`.
- Events in Phase A: `run_start`, `run_end`, `holdout_access`, `holdout_forced_access`, `ingest_snapshot`, `ingest_skip`, `yfinance_retroactive_change`, `clean_write`, `split_build`.
- Configure loguru once in `init_run`. Re-configuration in later imports must be a no-op.

**Acceptance criteria.**
- [ ] `init_run` returns string matching `^\d{4}-\d{2}-\d{2}T\d{6}Z_[0-9a-f]{8}$`.
- [ ] Two consecutive `init_run` calls append two records; file size grows monotonically.
- [ ] Console output is human-readable; file output is one JSON object per line.
- [ ] No `f"..."` strings inside logger calls (use loguru `{}` placeholders for structured extraction).
- [ ] `pytest tests/test_logging.py` ≥ 5 cases passing.

**Verification.**
```bash
pytest tests/test_logging.py -v
python scripts/verify_phase.py --task A3
```

---

## Task A4: Integrity module

**Goal.** Enforce look-once on the final holdout via git-tracked access log; ship leakage harness skeleton; produce reproducible run hashes.

**Inputs.** Tasks A2, A3 complete.

**Outputs.**
- `src/spy_v2/integrity.py`:
  - `class HoldoutAlreadyTouchedError(Exception)`.
  - `def look_once(holdout_id: str) -> Callable` — decorator factory. Wrapped function:
    1. Reads `data/results/holdout_access.log`; counts records for `holdout_id`.
    2. If zero: appends record `{ts, run_id, git_commit, caller_module, holdout_id, override: false}`, calls `f`, returns result.
    3. If ≥1: raises `HoldoutAlreadyTouchedError` unless `os.environ.get("SPY_V2_OVERRIDE_HOLDOUT_LOCK") == "1"`. If override set: appends record with `override: true`, calls `f`, returns result.
  - `def read_holdout_access_log() -> list[dict]` — utility for verifier and reporting.
  - `def leakage_check(df: pd.DataFrame, contracts: dict[str, "LagContract"]) -> None` — **stub raising `NotImplementedError("Leakage harness content is implemented in Phase C; the Phase A skeleton is intentional. See phase_a_tasks_v2.md §A4.")`**. Signature locked here.
  - `class LagContract(BaseModel)` — `feature: str`, `min_lag: int`, `source_columns: list[str]`, `description: str`. Skeleton only; validation logic Phase C.
  - `def run_hash(config: Config) -> str` — composite hash of module SHAs + config + 16-hex prefix.
- `tests/test_integrity.py`: first call works, second raises, override env var permits second call, both writes appear in access log, leakage_check raises NotImplementedError with Phase-C message.

**Implementation notes.**
- Access log is JSONL. One record per access. Append-only via file-open mode `"a"`. No truncation, no rewrites.
- `git_commit` captured via `git rev-parse HEAD`. If repo is dirty: append `+dirty`. If git unavailable: literal `"no-git"`. Either flagged by verifier at phase boundary.
- The decorator wraps data-loading functions (e.g., `load_final_holdout_panel`), not downstream evaluators. Document this in the docstring: "Wrap the function that **reads** the holdout, not functions that **compute on** it. The contract is that the holdout data is read exactly once per project."
- Phase C will fill `leakage_check`. Phase A docstring must say so explicitly so reviewers don't flag the stub as a bug.

**Acceptance criteria.**
- [ ] `look_once` decorator importable and applies cleanly.
- [ ] First call to a wrapped function: returns successfully; appends one record to `data/results/holdout_access.log` with `override: false`.
- [ ] Second call: raises `HoldoutAlreadyTouchedError`.
- [ ] With `SPY_V2_OVERRIDE_HOLDOUT_LOCK=1`: second call returns; appends second record with `override: true`.
- [ ] Access log is JSONL parseable; records contain `ts`, `run_id`, `git_commit`, `caller_module`, `holdout_id`, `override`.
- [ ] `leakage_check` raises `NotImplementedError` with Phase-C reference.
- [ ] `run_hash` deterministic across subprocess runs.
- [ ] `pytest tests/test_integrity.py` ≥ 7 cases passing.

**Verification.**
```bash
pytest tests/test_integrity.py -v
python scripts/verify_phase.py --task A4
```

---

## Task A5: Walk-forward splits module

**Goal.** Generate fold definitions deterministically from configuration, with no dependency on actual data.

**Inputs.** Task A2 complete (config), Task A3 complete (logging).

**Outputs.**
- `src/spy_v2/splits.py`:
  - `@dataclass(frozen=True) class Fold`: `fold_id: int`, `train_start: date`, `train_end: date`, `embargo_end: date`, `test_start: date`, `test_end: date`. Post-init validates `train_start < train_end < embargo_end < test_start <= test_end`.
  - `def generate_walk_forward_folds(cfg: SplitsConfig, window_start: date, holdout_start: date, calendar: str = "NYSE") -> list[Fold]`.
  - `def write_folds(folds: list[Fold], output_dir: Path, config_hash: str) -> Path` — `data/splits/splits_<config_hash>.parquet` + sidecar JSON.
  - `def load_folds(output_dir: Path, config_hash: str) -> list[Fold]` — reads and validates against hash.
- `scripts/build_splits.py` — CLI reading `config/splits.yaml` + `config/data.yaml`, writes to `data/splits/`.
- `tests/test_splits.py`.

**Implementation notes.**
- Use `pandas_market_calendars` NYSE calendar. `min_train_days`, `test_fold_days`, `embargo_days` are *trading days*, not calendar days.
- Folds built from `[window_start, holdout_start - 1 trading day]`. Holdout never appears in a fold.
- Refit cadence: monthly. Each fold's `train_end` is the last NYSE trading day of a month, advancing one month per fold.
- Expanding window: `train_start = window_start` for every fold.
- **Non-overlapping test slices** (locked): fold N's test = `[fold N train_end + embargo_days, fold N+1 train_end]`. The last fold's test ends at `holdout_start - 1 trading day`.
- Discard any fold with training data shorter than `min_train_days`.
- Sanity check: with the locked config, expect 12–24 folds. <12 means embargo or min_train is starving the schedule; >24 means non-overlap drifted. Verifier checks this range.
- Folds must be JSON-serializable for audit log.

**Acceptance criteria.**
- [ ] `Fold.__post_init__` rejects invalid orderings.
- [ ] `generate_walk_forward_folds` produces 12–24 folds for locked config.
- [ ] Every fold has `embargo_end - train_end >= embargo_days` trading days.
- [ ] No fold's test range crosses `holdout_start`.
- [ ] Consecutive folds' test ranges are contiguous and non-overlapping.
- [ ] `write_folds` then `load_folds` round-trips losslessly.
- [ ] Re-running `build_splits.py` with same config produces bit-identical parquet (sha256 equality).
- [ ] `pytest tests/test_splits.py` ≥ 8 cases passing.

**Verification.**
```bash
python scripts/build_splits.py
pytest tests/test_splits.py -v
python scripts/verify_phase.py --task A5
```

---

## Task A6: Raw ingestion

**Goal.** Pull external data once, snapshot it immutably, and never touch the network on subsequent runs unless explicitly told to.

**Inputs.** Tasks A2, A3, A4 complete. V1 CSV available for MOVE migration.

**Outputs.**
- `src/spy_v2/ingest.py`:
  - `def fetch_yfinance(symbol: str, start: date, end: date, *, auto_adjust: bool = True) -> pd.DataFrame` — pulls OHLCV from yfinance. **Only called by `snapshot_raw`.** Docstring locks D3 (auto_adjust=True). Retries 3× with 2/4/8s backoff on empty results; raises on third failure.
  - `def fetch_fred(series_id: str, start: date, end: date) -> pd.DataFrame` — pulls from FRED via `fredapi`. Reads API key from `os.environ["FRED_API_KEY"]`; raises clear error if missing pointing to `.env.example`.
  - `def snapshot_raw(cfg: DataConfig, force_refresh: bool = False) -> dict[str, Path]` — for each entry in `cfg.symbols`:
    - `__manual__`: verify `data/raw/manual/<logical_name>.parquet` exists; checksum; register in manifest. If missing, raise with pointer to manual data setup.
    - else: check `data/raw/yfinance/<symbol>/manifest.json`. If current snapshot covers `[window_start, window_end]` and `force_refresh=False`: skip, log `ingest_skip`. Else: fetch, write `<fetch_iso_date>.parquet`, update manifest with sha256, log `ingest_snapshot`. On refresh: compare new vs current snapshot rows over their overlap; if any differ, log `yfinance_retroactive_change` with sample diff (≤10 rows).
    - For FRED series in `cfg.fred_series`: same pattern under `data/raw/fred/<series_id>/`.
  - `def load_raw(logical_name: str) -> pd.DataFrame` — reads current snapshot per manifest. **Only function downstream code may call.**
- `scripts/ingest_raw.py` — CLI: `python scripts/ingest_raw.py [--refresh]`.
- `scripts/_migrate_move_from_v1.py` — one-time migration: reads the V1 CSV path (configurable, document the path used in `data/raw/manual/MOVE_provenance.md`), extracts MOVE OHLC columns, writes `data/raw/manual/move_index.parquet`, writes provenance.
- `data/raw/manual/MOVE_provenance.md` — at minimum: V1 CSV filename, capture date, original source (pending teammate confirmation — placeholder text "TBD: confirm with team" is acceptable for Phase A), columns mapped, date range, sha256 of source CSV.
- `data/raw/manual/README.md` — explains the manual data convention and points to MOVE_provenance.md.
- `tests/test_ingest.py` — mocked yfinance and fredapi: snapshot writes, manifest updates, second call skips, `--refresh` re-fetches, `load_raw` reads correctly, checksum mismatch raises, retroactive-change detection fires.

**Implementation notes.**
- Manifest schema (per source/symbol):
  ```json
  {
    "source": "yfinance",
    "symbol": "SPY",
    "snapshots": [
      {"fetch_date": "2026-05-16", "path": "2026-05-16.parquet", "sha256": "...",
       "rows": 1538, "first_date": "2020-03-27", "last_date": "2026-05-15"}
    ],
    "current": "2026-05-16.parquet"
  }
  ```
- `load_raw` always reads `manifest.current`, never the latest by mtime.
- Retroactive-change detection: on refresh, load old current; load new fetch; inner-join on Date; compare numeric columns within tolerance (e.g., 1e-6 absolute on prices). If any row differs: log event with sample. Decision on whether to keep old or new is human — Phase A only detects and logs.
- yfinance `auto_adjust=True` returns dividend/split adjusted closes. Document in docstring per D3.
- Static check (enforced by verifier): no Python file outside `src/spy_v2/ingest.py` imports `yfinance` or `fredapi`.
- TLT ingested unconditionally (N3a). Snapshot lives in `data/raw/yfinance/TLT/`. Phase A does not use TLT for anything beyond ingestion.

**Acceptance criteria.**
- [ ] First run of `ingest_raw.py` fetches SPY, ^VIX, USO, TLT (yfinance) and DGS10 (FRED), and registers MOVE manual snapshot.
- [ ] Manifests exist at `data/raw/yfinance/<symbol>/manifest.json` for SPY, ^VIX, USO, TLT.
- [ ] Manifest exists at `data/raw/fred/DGS10/manifest.json`.
- [ ] `data/raw/manual/move_index.parquet` exists with rows covering at minimum 2020-03-27 through the V1 CSV's last MOVE date; `MOVE_provenance.md` and `README.md` exist.
- [ ] Second run without `--refresh` makes zero network calls (test with patched yfinance/fredapi raising on call).
- [ ] `--refresh` triggers re-fetch and writes a new snapshot file.
- [ ] `load_raw("spy")` returns DataFrame with `["Open","High","Low","Close","Volume"]` columns and a DatetimeIndex.
- [ ] Manifest checksum verification: tampering with snapshot parquet causes `load_raw` to raise.
- [ ] No file outside `ingest.py` imports `yfinance` or `fredapi`.
- [ ] `pytest tests/test_ingest.py` ≥ 10 cases passing.

**Verification.**
```bash
python scripts/_migrate_move_from_v1.py    # one-time; idempotent if already migrated
python scripts/ingest_raw.py
pytest tests/test_ingest.py -v
! grep -rE "^\s*(import|from)\s+(yfinance|fredapi)" src/spy_v2/ --include="*.py" | grep -v "ingest.py"
python scripts/verify_phase.py --task A6
```

---

## Task A7: Data cleaning

**Goal.** Produce a single, aligned, validated daily panel that downstream Phase B–F code will consume. No features.

**Inputs.** Task A6 complete. Snapshots exist for SPY, VIX, USO, TLT, MOVE, DGS10.

**Outputs.**
- `src/spy_v2/data.py`:
  - `def build_clean_panel(cfg: DataConfig) -> pd.DataFrame` — DatetimeIndex on NYSE trading days, columns (lowercase snake_case, fixed order):
    - `spy_open, spy_high, spy_low, spy_close, spy_volume`
    - `vix_close`
    - `uso_close`
    - `tlt_open, tlt_high, tlt_low, tlt_close, tlt_volume`
    - `move_close`
    - `dgs10`
    All floats except `spy_volume` and `tlt_volume` (int64).
  - `def write_clean_panel(df: pd.DataFrame, output_dir: Path, config_hash: str) -> Path` — `data/clean/panel_<config_hash>.parquet` + sidecar JSON with row count, date range, per-column missing-pre-fill stats.
  - `def load_clean_panel(output_dir: Path, config_hash: str) -> pd.DataFrame`.
  - `def load_final_holdout_panel(cfg: DataConfig) -> pd.DataFrame` — **wrapped with `@look_once("final_holdout_panel")`**. Returns rows from `holdout_start` onward.
- `scripts/build_clean.py` — CLI builds and writes the non-holdout clean panel.
- `tests/test_data.py`.

**Implementation notes.**
- **Trading day alignment.** NYSE via `pandas_market_calendars`. SPY is authoritative — VIX/USO/TLT/MOVE/DGS10 aligned to SPY's trading days. If a non-SPY asset has a row SPY doesn't: drop. If SPY has a row a non-SPY asset doesn't: forward-fill at most 1 day; if ≥2 day gap, raise.
- **Missing values.** Be deliberate:
  - SPY OHLCV: complete on every trading day in `[window_start, window_end]`; any missing row raises.
  - VIX, USO, TLT, MOVE, DGS10: forward-fill up to 1 day; remaining gaps raise.
  - DGS10 specifically: FRED can have missing values on bank holidays that aren't NYSE holidays — forward-fill up to 1 day handles this. Document in docstring.
  - **Forward-fill must not cross the holdout boundary.** Non-holdout build forward-fills stop at `holdout_start - 1 day`. Holdout build forward-fills start fresh at `holdout_start`.
- **No features.** Returns, MAs, regime flags — Phase C. Phase A produces the raw aligned panel only.
- **Determinism.** Re-running `build_clean.py` with same config produces bit-identical parquet. Normalize column order, dtypes, and any timestamp serialization before writing.
- The look-once decorator wraps `load_final_holdout_panel`. Calling it in Phase A is forbidden — the verifier confirms the access log has no records for `final_holdout_panel` after a Phase A run.

**Acceptance criteria.**
- [ ] `build_clean_panel` returns DataFrame with exactly the listed columns in listed order.
- [ ] Index is tz-naive `DatetimeIndex`, sorted, no duplicates.
- [ ] Every NYSE trading day in the non-holdout window is present.
- [ ] No NaN values in the output.
- [ ] Sidecar JSON reports row count, date range, per-column missing-pre-fill stats.
- [ ] Re-running `build_clean.py` produces bit-identical parquet (sha256 equality).
- [ ] `load_final_holdout_panel` has `look_once` wrapper (introspectable via `__wrapped__`).
- [ ] Non-holdout build contains no rows ≥ `holdout_start`.
- [ ] After Phase A run, `data/results/holdout_access.log` has zero records for `final_holdout_panel`.
- [ ] `pytest tests/test_data.py` ≥ 12 cases passing, including: missing-row raises, holdout boundary respected, column dtypes correct, forward-fill behavior, idempotence, DGS10 handling.

**Verification.**
```bash
python scripts/build_clean.py
pytest tests/test_data.py -v
python scripts/verify_phase.py --task A7
```

---

## Task A8: Phase A verification script

**Goal.** Single command that ratifies Phase A is complete and produces a report for phase-boundary review.

**Inputs.** Tasks A1–A7 complete.

**Outputs.**
- `scripts/verify_phase.py` — CLI: `python scripts/verify_phase.py --phase A` or `--task A<n>`. Exit 0 on success, non-zero with diagnostic on failure.
- `reports/phase_a_report.md` generated per run:
  - Run hash, Python version, key dependency versions.
  - Each task's acceptance-criteria checklist with pass/fail and timestamps.
  - Static checks: no yfinance/fredapi imports outside ingest.py; no `^MOVE` references anywhere; no Phase B–F code in Phase A modules; all stub modules raise `NotImplementedError`.
  - Data summary: row counts, date ranges, per-asset missing-pre-fill stats from clean panel sidecar JSON.
  - Split summary: number of folds, first fold dates, last fold dates, avg train/test sizes.
  - Integrity summary: `data/results/holdout_access.log` contents (must be empty for `final_holdout_panel` at end of Phase A); `state/audit.jsonl` tail (last 20 events).
  - Manual review questions for the human reviewer.

**Implementation notes.**
- The script is the gate. Skeptical, not aspirational. Checkable criteria → check programmatically. Non-checkable → list as manual review with clear question.
- Manual review items (flagged for human):
  1. MOVE provenance confirmed with teammates? (`MOVE_provenance.md` still says "TBD"?)
  2. Any `yfinance_retroactive_change` events in `state/audit.jsonl`? If so, has the decision been recorded?
  3. Split count within 12–24 and consistent with the decision log's "~12–18 folds" expectation?
  4. Was the leakage harness skeleton intentionally left as `NotImplementedError`, with the docstring referencing Phase C?
  5. Any modules dirty in git? (Dirty modules invalidate config hash reproducibility.)
- The script must not touch the holdout panel even to verify it. Verify the *non-holdout* panel only; verify the holdout loader via introspection (`hasattr(load_final_holdout_panel, "__wrapped__")`), not by calling it.
- The script imports from `src/spy_v2/`. If imports fail, the script reports the import error and exits non-zero with a clear message; it does not silently swallow exceptions.

**Acceptance criteria.**
- [ ] `python scripts/verify_phase.py --phase A` runs to completion in under 60 seconds.
- [ ] On a clean Phase A build, exits 0.
- [ ] If any A1–A7 criterion fails, exits non-zero with failing task ID and one-line reason.
- [ ] `reports/phase_a_report.md` regenerated on every run with timestamp.
- [ ] Script never imports `yfinance` or `fredapi`.
- [ ] Script never invokes `load_final_holdout_panel()` — verifiable by checking that `data/results/holdout_access.log` is unchanged before and after the script runs.

**Verification.** This task is the verification.

```bash
python scripts/verify_phase.py --phase A
```

---

## Phase A exit checklist

Before signing off on Phase A and starting Phase B:

- [ ] All 8 tasks' verification commands pass.
- [ ] `reports/phase_a_report.md` reviewed; manual-review questions answered in writing (in the report itself or in a phase-boundary note).
- [ ] Git: commit messages reference task IDs (`A1: scaffold`, `A2: config system`, etc.).
- [ ] `state/audit.jsonl` contains at minimum `run_start` and `run_end` events for a full pipeline run.
- [ ] `data/results/holdout_access.log` contains zero records for `final_holdout_panel`. (No one should have touched the holdout in Phase A.)
- [ ] MOVE provenance: V1 CSV source confirmed with teammates and `MOVE_provenance.md` updated. (If still "TBD" at exit, flag as a known open item.)
- [ ] No modules dirty in git at phase-boundary commit.
- [ ] You can describe in writing, without referring to code: what's in the clean panel, how splits are generated, and how look-once works.

---

## What Phase A explicitly does *not* deliver

- No features (returns, MAs, regime flags, interactions) — Phase C.
- No targets (forward returns, BUY/SELL labels) — Phase C.
- No leakage harness logic (skeleton only) — Phase C.
- No sentiment ingestion (GDELT, Reddit, FinBERT, LM) — Phase D.
- No models (LogReg, RF, LGBM, persistence, random) — Phase E.
- No backtest, Sharpe, drawdown, vol targeting — Phase B.
- No FRED series beyond DGS10 sentinel — Phase C decides the full list.
- No MOVE substitution logic — Phase C decides if TLT-derived features replace MOVE.
- No reporting beyond Phase A summary — Phase B+.

If at the phase boundary Claude Code proposes to "just sketch" any of the above, the answer is no. Discipline now buys speed later.
