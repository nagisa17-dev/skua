"""Process-level wiring shared by every CLI command: config -> DB connection -> storage."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from skua.config import Config, load_config
from skua.db.engine import connect
from skua.db.repo import Repo
from skua.logging import configure_logging
from skua.storage.local import LocalStorage
from skua.util import utc_now_iso

__all__ = ["Runtime", "load_and_configure", "open_runtime", "utc_now_iso"]


@dataclass(frozen=True)
class Runtime:
    config: Config
    conn: sqlite3.Connection
    repo: Repo
    storage: LocalStorage


def load_and_configure(config_file: Path | None = None, log_level: str | None = None) -> Config:
    """Load the layered config and install logging - the bootstrap every entry point shares.

    `log_level`, when given, is the root callback's `--log-level`: it overrides
    `[logging].level` the same way any other CLI override would, so every subcommand
    gets it applied exactly once, here - not just the handful of commands that used to
    remember to call `configure_logging` by hand.
    """
    overrides: dict[str, object] | None = {"logging": {"level": log_level}} if log_level else None
    config = load_config(config_file, overrides)
    configure_logging(
        config.logging.level, json_logs=config.logging.json_logs, log_file=config.logging.file
    )
    return config


def open_runtime(config_file: Path | None = None, *, log_level: str | None = None) -> Runtime:
    """Load config, install logging, open (and migrate) the DB, and root local storage."""
    config = load_and_configure(config_file, log_level)
    config.paths.data_root.mkdir(parents=True, exist_ok=True)
    config.paths.db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = connect(config.paths.db_path)
    return Runtime(
        config=config,
        conn=conn,
        repo=Repo(conn),
        storage=LocalStorage(config.paths.data_root),
    )
