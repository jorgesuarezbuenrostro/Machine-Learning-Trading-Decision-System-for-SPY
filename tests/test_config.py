import subprocess
import sys
import textwrap
from datetime import date
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from spy_v2.config import (
    DataConfig,
    canonical_yaml,
    config_hash,
    load_config,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).parent.parent
MODULE_PATH = REPO_ROOT / "src" / "spy_v2" / "config.py"


@pytest.fixture
def config_dir(tmp_path):
    (tmp_path / "data.yaml").write_text(
        textwrap.dedent("""\
            window_start: 2020-03-27
            window_end: 2026-03-31
            holdout_start: 2025-10-01
            symbols:
              spy: SPY
              vix: ^VIX
              uso: USO
              tlt: TLT
              move: __manual__
            frequency: B
            fred_series:
              - DGS10
        """),
        encoding="utf-8",
    )
    (tmp_path / "splits.yaml").write_text(
        textwrap.dedent("""\
            min_train_days: 504
            test_fold_days: 63
            embargo_days: 10
            refit_frequency: M
            expanding: true
        """),
        encoding="utf-8",
    )
    (tmp_path / "costs.yaml").write_text(
        textwrap.dedent("""\
            roundtrip_bps_sweep:
              - 0
              - 5
              - 10
              - 25
        """),
        encoding="utf-8",
    )
    return tmp_path


# ---------------------------------------------------------------------------
# AC: Config loads from disk without errors
# ---------------------------------------------------------------------------


def test_valid_load(config_dir):
    cfg = load_config(config_dir)
    assert cfg.data.window_start == date(2020, 3, 27)
    assert cfg.data.window_end == date(2026, 3, 31)
    assert cfg.data.holdout_start == date(2025, 10, 1)
    assert cfg.data.symbols["move"] == "__manual__"
    assert cfg.splits.min_train_days == 504
    assert cfg.splits.refit_frequency == "M"
    assert cfg.costs.roundtrip_bps_sweep == [0.0, 5.0, 10.0, 25.0]


# ---------------------------------------------------------------------------
# AC: Invalid YAML raises ValidationError with useful messages
# ---------------------------------------------------------------------------


def test_missing_required_field_raises(config_dir):
    (config_dir / "data.yaml").write_text("window_start: 2020-03-27\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(config_dir)


# ---------------------------------------------------------------------------
# AC: holdout_start date-order validation
# ---------------------------------------------------------------------------


def test_holdout_equal_to_window_start_raises():
    with pytest.raises(ValidationError, match="holdout_start"):
        DataConfig(
            window_start=date(2020, 3, 27),
            window_end=date(2026, 3, 31),
            holdout_start=date(2020, 3, 27),  # equal to window_start — invalid
            symbols={"move": "__manual__"},
            frequency="B",
            fred_series=[],
        )


def test_holdout_before_window_start_raises():
    with pytest.raises(ValidationError, match="holdout_start"):
        DataConfig(
            window_start=date(2020, 3, 27),
            window_end=date(2026, 3, 31),
            holdout_start=date(2019, 1, 1),
            symbols={"move": "__manual__"},
            frequency="B",
            fred_series=[],
        )


def test_holdout_after_window_end_raises():
    with pytest.raises(ValidationError, match="holdout_start"):
        DataConfig(
            window_start=date(2020, 3, 27),
            window_end=date(2026, 3, 31),
            holdout_start=date(2027, 1, 1),
            symbols={"move": "__manual__"},
            frequency="B",
            fred_series=[],
        )


# ---------------------------------------------------------------------------
# AC: symbols.move sentinel enforcement (D1)
# ---------------------------------------------------------------------------


def test_move_manual_sentinel_accepted():
    cfg = DataConfig(
        window_start=date(2020, 3, 27),
        window_end=date(2026, 3, 31),
        holdout_start=date(2025, 10, 1),
        symbols={"move": "__manual__"},
        frequency="B",
        fred_series=["DGS10"],
    )
    assert cfg.symbols["move"] == "__manual__"


def test_move_yfinance_ticker_raises():
    with pytest.raises(ValidationError, match="D1"):
        DataConfig(
            window_start=date(2020, 3, 27),
            window_end=date(2026, 3, 31),
            holdout_start=date(2025, 10, 1),
            symbols={"move": "^MOVE"},
            frequency="B",
            fred_series=[],
        )


def test_move_arbitrary_string_raises():
    with pytest.raises(ValidationError, match="D1"):
        DataConfig(
            window_start=date(2020, 3, 27),
            window_end=date(2026, 3, 31),
            holdout_start=date(2025, 10, 1),
            symbols={"move": "MOVE"},
            frequency="B",
            fred_series=[],
        )


# ---------------------------------------------------------------------------
# AC: config_hash determinism
# ---------------------------------------------------------------------------


def test_config_hash_deterministic_same_process(config_dir):
    cfg = load_config(config_dir)
    h1 = config_hash(cfg, MODULE_PATH)
    h2 = config_hash(cfg, MODULE_PATH)
    assert h1 == h2
    assert len(h1) == 64  # sha256 hex digest


def test_config_hash_insensitive_to_yaml_comments(config_dir):
    cfg = load_config(config_dir)
    h1 = config_hash(cfg, MODULE_PATH)

    original = (config_dir / "data.yaml").read_text(encoding="utf-8")
    (config_dir / "data.yaml").write_text("# a new comment\n" + original, encoding="utf-8")

    cfg2 = load_config(config_dir)
    h2 = config_hash(cfg2, MODULE_PATH)
    assert h1 == h2


def test_config_hash_sensitive_to_semantic_change(config_dir):
    cfg = load_config(config_dir)
    h1 = config_hash(cfg, MODULE_PATH)

    data = yaml.safe_load((config_dir / "data.yaml").read_text(encoding="utf-8"))
    data["window_end"] = "2026-04-30"
    (config_dir / "data.yaml").write_text(yaml.dump(data), encoding="utf-8")

    cfg2 = load_config(config_dir)
    h2 = config_hash(cfg2, MODULE_PATH)
    assert h1 != h2


def test_config_hash_stable_across_subprocesses(config_dir):
    src_dir = str(REPO_ROOT / "src")
    config_path = str(config_dir)
    module_path = str(MODULE_PATH)

    script = (
        f"import sys; sys.path.insert(0, {src_dir!r})\n"
        f"import warnings; warnings.filterwarnings('ignore')\n"
        f"from spy_v2.config import load_config, config_hash\n"
        f"from pathlib import Path\n"
        f"cfg = load_config(Path({config_path!r}))\n"
        f"print(config_hash(cfg, Path({module_path!r})))\n"
    )

    r1 = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    r2 = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert r1.returncode == 0, r1.stderr
    assert r2.returncode == 0, r2.stderr
    assert r1.stdout.strip() == r2.stdout.strip()
    assert r1.stdout.strip()  # non-empty


# ---------------------------------------------------------------------------
# AC: canonical_yaml round-trip
# ---------------------------------------------------------------------------


def test_canonical_yaml_round_trips():
    obj = {
        "z_key": "last",
        "a_key": "first",
        "nested": {"b": 2, "a": 1},
        "list": [3, 1, 2],
        "date_str": "2020-03-27",
    }
    b1 = canonical_yaml(obj)
    b2 = canonical_yaml(yaml.safe_load(b1))
    assert b1 == b2


def test_canonical_yaml_sorts_keys():
    b = canonical_yaml({"z": 1, "a": 2, "m": 3})
    lines = b.decode("utf-8").splitlines()
    keys = [line.split(":")[0] for line in lines]
    assert keys == sorted(keys)


# ---------------------------------------------------------------------------
# AC: frozen config is immutable
# ---------------------------------------------------------------------------


def test_frozen_config_immutable(config_dir):
    cfg = load_config(config_dir)
    with pytest.raises(Exception):
        cfg.data = cfg.data  # type: ignore[misc]


# ---------------------------------------------------------------------------
# AC: loads from the real config/ directory (smoke test)
# ---------------------------------------------------------------------------


def test_load_real_config():
    cfg = load_config(REPO_ROOT / "config")
    assert cfg.data.holdout_start == date(2025, 10, 1)
    assert cfg.data.symbols["move"] == "__manual__"
    assert cfg.splits.min_train_days == 504
    assert 0.0 in cfg.costs.roundtrip_bps_sweep
