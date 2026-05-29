from __future__ import annotations

import hashlib
import json
import subprocess
import warnings
from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, field_validator, model_validator


class DataConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    window_start: date
    window_end: date
    holdout_start: date
    symbols: dict[str, str]
    frequency: Literal["B"]
    fred_series: list[str]
    allow_yfinance_move: bool = False

    @field_validator("symbols")
    @classmethod
    def move_must_be_manual(cls, v: dict[str, str]) -> dict[str, str]:
        # Full enforcement moved to validate_move_policy (model_validator)
        return v

    @model_validator(mode="after")
    def validate_move_policy(self) -> DataConfig:
        move = self.symbols.get("move")
        if move is not None and move != "__manual__" and not self.allow_yfinance_move:
            raise ValueError(
                "symbols.move must be '__manual__' unless allow_yfinance_move=True. "
                f"Got: {move!r}. (D1: yfinance ^MOVE is forbidden in V2; "
                "set allow_yfinance_move=True in the V3 config.)"
            )
        return self

    @model_validator(mode="after")
    def validate_date_order(self) -> DataConfig:
        if self.holdout_start <= self.window_start:
            raise ValueError(
                f"holdout_start ({self.holdout_start}) must be after " f"window_start ({self.window_start})"
            )
        if self.holdout_start > self.window_end:
            raise ValueError(f"holdout_start ({self.holdout_start}) must not exceed " f"window_end ({self.window_end})")
        return self


class SplitsConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    min_train_days: int
    test_fold_days: int
    embargo_days: int
    refit_frequency: Literal["M"]
    expanding: bool = True


class CostsConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    roundtrip_bps_sweep: list[float]


class StrategyConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    signal_threshold: float = 0.5
    vol_target_annual: float = 0.15
    max_leverage: float = 1.5
    vol_halflife_days: int = 20
    vol_min_days: int = 20
    cold_start_weight: float = 0.0


class BacktestConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    roundtrip_bps: float = 0.0
    initial_capital: float = 1.0


class Config(BaseModel):
    model_config = ConfigDict(frozen=True)

    data: DataConfig
    splits: SplitsConfig
    costs: CostsConfig
    strategy: StrategyConfig = StrategyConfig()


def load_config(path: Path) -> Config:
    """Load Config from a directory containing data.yaml, splits.yaml, costs.yaml, strategy.yaml."""
    data_raw = yaml.safe_load((path / "data.yaml").read_text(encoding="utf-8"))
    splits_raw = yaml.safe_load((path / "splits.yaml").read_text(encoding="utf-8"))
    costs_raw = yaml.safe_load((path / "costs.yaml").read_text(encoding="utf-8"))
    strategy_path = path / "strategy.yaml"
    strategy_raw = yaml.safe_load(strategy_path.read_text(encoding="utf-8")) if strategy_path.exists() else {}
    return Config(
        data=DataConfig(**data_raw),
        splits=SplitsConfig(**splits_raw),
        costs=CostsConfig(**costs_raw),
        strategy=StrategyConfig(**(strategy_raw or {})),
    )


def canonical_yaml(obj: dict) -> bytes:
    """Sorted-key, no-flow-style, UTF-8 LF YAML bytes.

    Round-trips: canonical_yaml(yaml.safe_load(canonical_yaml(x))) == canonical_yaml(x).
    date/datetime objects are normalized to ISO strings via JSON round-trip before serialisation.
    """
    normalized = json.loads(json.dumps(obj, default=str))
    text = yaml.dump(normalized, default_flow_style=False, sort_keys=True, allow_unicode=True)
    return text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")


def _get_module_git_sha(module_path: Path) -> str:
    """Return committed git blob SHA for module_path, or 'dirty' with warning if unavailable."""
    try:
        root_result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if root_result.returncode != 0:
            raise OSError("not a git repo")

        git_root = Path(root_result.stdout.strip())
        rel = module_path.relative_to(git_root) if module_path.is_absolute() else module_path
        rel_posix = rel.as_posix()

        sha_result = subprocess.run(
            ["git", "rev-parse", f"HEAD:{rel_posix}"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if sha_result.returncode != 0:
            warnings.warn(
                f"config_hash: '{module_path}' not found in git HEAD — using 'dirty'. "
                "Reproducibility at phase boundaries is invalidated.",
                stacklevel=4,
            )
            return "dirty"

        committed_sha = sha_result.stdout.strip()

        for diff_cmd in [
            ["git", "diff", "HEAD", "--", str(module_path)],
            ["git", "diff", "--cached", "--", str(module_path)],
        ]:
            diff = subprocess.run(diff_cmd, capture_output=True, text=True, timeout=10)
            if diff.stdout.strip():
                warnings.warn(
                    f"config_hash: '{module_path}' has uncommitted changes — using 'dirty'. "
                    "Reproducibility at phase boundaries is invalidated.",
                    stacklevel=4,
                )
                return "dirty"

        return committed_sha

    except (FileNotFoundError, subprocess.TimeoutExpired, OSError, ValueError):
        warnings.warn(
            f"config_hash: git unavailable for '{module_path}' — using 'dirty'.",
            stacklevel=4,
        )
        return "dirty"


def config_hash(cfg: Config, module_path: Path) -> str:
    """sha256(canonical_yaml_bytes || module_git_sha) per D5.

    Emits a warning and substitutes 'dirty' for the SHA component when git is unavailable
    or the module has uncommitted changes. The verifier treats 'dirty' as a phase-boundary
    failure but not an in-development failure.
    """
    cfg_bytes = canonical_yaml(cfg.model_dump())
    module_sha = _get_module_git_sha(module_path)
    return hashlib.sha256(cfg_bytes + module_sha.encode("utf-8")).hexdigest()
