from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from loguru import logger

if TYPE_CHECKING:
    from loguru import Logger

from spy_v2.config import Config, config_hash

_current_run_id: str = "no-run"
_console_configured: bool = False
_STATE_DIR: Path = Path("state")

# Default extra fields so format strings never KeyError before init_run is called.
logger.configure(extra={"module": "", "run_id": "no-run"})


def get_logger(name: str) -> Logger:
    """Return a loguru logger bound to the current run_id and the given module name.

    Always call init_run() before calling get_logger() so the run_id is meaningful.
    Re-call get_logger() after each init_run() to pick up the new run_id.
    """
    return logger.bind(module=name, run_id=_current_run_id)


def init_run(config: Config, command: str) -> str:
    """Generate a run_id, configure loguru handlers, write run_start to audit.jsonl.

    run_id format: YYYY-MM-DDTHHMMSSZ_<sha8>
      where sha8 is the first 8 hex chars of config_hash(config, this_module).

    Console handler is added once per process. Each call adds a new per-run
    JSONL file handler at _STATE_DIR/run_<run_id>.log.
    """
    global _current_run_id, _console_configured

    ts = datetime.now(tz=UTC).strftime("%Y-%m-%dT%H%M%SZ")
    sha8 = config_hash(config, Path(__file__))[:8]
    run_id = f"{ts}_{sha8}"
    _current_run_id = run_id

    state_dir = _STATE_DIR
    state_dir.mkdir(parents=True, exist_ok=True)

    if not _console_configured:
        logger.remove()
        logger.add(
            sys.stderr,
            format=(
                "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
                "<level>{level: <8}</level> | "
                "<cyan>{extra[module]}</cyan> | "
                "{message}"
            ),
            level="DEBUG",
            colorize=True,
        )
        _console_configured = True

    logger.add(
        str(state_dir / f"run_{run_id}.log"),
        level="DEBUG",
        serialize=True,
        enqueue=False,
    )

    _append_audit(run_id, "run_start", {"command": command, "config_hash_prefix": sha8})
    return run_id


def finalize_run(
    run_id: str,
    status: Literal["ok", "error"],
    detail: str | None = None,
) -> None:
    """Write a run_end record to audit.jsonl."""
    _append_audit(run_id, "run_end", {"status": status, "detail": detail})


def _append_audit(run_id: str, event: str, payload: dict) -> None:
    """Append one JSONL record to _STATE_DIR/audit.jsonl. File grows monotonically."""
    state_dir = _STATE_DIR
    state_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "ts": datetime.now(tz=UTC).isoformat(),
        "run_id": run_id,
        "event": event,
        "payload": payload,
    }
    with (state_dir / "audit.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
