"""structlog configuration. Console renderer by default, JSON lines when asked."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import IO, Any, TextIO, cast

import structlog
from structlog.typing import FilteringBoundLogger


class _Tee:
    """Minimal write-only stream fan-out so logs reach stderr and a file."""

    def __init__(self, streams: list[IO[str]]) -> None:
        self._streams = streams

    def write(self, data: str) -> int:
        for stream in self._streams:
            try:
                stream.write(data)
            except ValueError:
                # A stream can go away out from under this process-wide, cached
                # logger - most commonly a test runner swapping/closing sys.stderr
                # between tests. Losing one sink must never crash whatever just
                # wanted to log a line.
                continue
        return len(data)

    def flush(self) -> None:
        for stream in self._streams:
            try:
                stream.flush()
            except ValueError:
                continue


def configure_logging(
    level: str = "INFO",
    *,
    json_logs: bool = False,
    log_file: Path | None = None,
) -> None:
    """Install the process-wide structlog configuration. Safe to call more than once."""
    streams: list[IO[str]] = [sys.stderr]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        streams.append(log_file.open("a", encoding="utf-8"))

    renderer: Any = (
        structlog.processors.JSONRenderer()
        if json_logs
        else structlog.dev.ConsoleRenderer(colors=len(streams) == 1 and sys.stderr.isatty())
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            logging.getLevelNamesMapping()[level.upper()]
        ),
        logger_factory=structlog.WriteLoggerFactory(file=cast("TextIO", _Tee(streams))),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> FilteringBoundLogger:
    """Bound logger for a module."""
    return cast("FilteringBoundLogger", structlog.get_logger(name))
