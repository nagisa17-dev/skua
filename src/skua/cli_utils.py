"""Shared CLI plumbing: the root callback's stored state and consistent SkuaError handling.

Every subcommand that talks to the DB/storage/ComfyUI can raise a `SkuaError` deep in
its call graph (an unknown batch, an illegal transition, a bad config value, ...).
Without a shared handler each command either has to remember its own
`try/except SkuaError` (easy to forget - several commands did) or lets the exception
escape as a raw Python traceback, which is not what an operator running
`pipeline export --batch typo-d` should see. `handle_errors` is that shared handler:
one line on stderr, exit code 1, nothing else - `generate`/`qc auto`/`qc report`/
`qc calibrate` already had their own hand-rolled version of this same pattern (via
`rich.Console`) before this module existed and keep it, for their colored output;
every other command that reaches the DB/storage/ComfyUI uses this decorator instead.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import typer

from skua.errors import SkuaError


@dataclass
class CLIState:
    """Global flags parsed by the root callback, read by every command."""

    config_file: Path | None = None
    log_level: str | None = None


def get_state(ctx: typer.Context) -> CLIState:
    """Root-callback state, tolerating direct sub-command invocation in tests."""
    if isinstance(ctx.obj, CLIState):
        return ctx.obj
    return CLIState()


def resolve_config_file(ctx: typer.Context, config_file: Path | None) -> Path | None:
    """A subcommand's own `--config` wins; otherwise fall back to the root callback's.

    Lets `pipeline --config X <subcommand>` reach every subcommand - including the
    ones (`qc auto`/`qc report`/`qc calibrate`/`generate`) that also accept their own
    `--config` for direct/scripted invocation without the root command.
    """
    return config_file if config_file is not None else get_state(ctx).config_file


def handle_errors[F: Callable[..., Any]](fn: F) -> F:
    """Catch any `SkuaError` (including `IllegalTransition`) raised by `fn`.

    Prints its message as a single line to stderr and exits 1 - never a traceback.
    Every other exception (including `typer.Exit` itself, used for the command's own
    success/failure exit codes) passes through unchanged.
    """

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except SkuaError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(1) from exc

    return cast(F, wrapper)
