"""`pipeline qc auto | report | calibrate`.

`auto` runs the engine; `report` summarises the last run; `calibrate` turns the raw
scores into the only thing that can justify moving a threshold - the distribution the
threshold sits in, and how many images each candidate value would reject.
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.table import Table

from skua.cli_utils import get_state, resolve_config_file
from skua.db.models import QCResult
from skua.errors import SkuaError
from skua.qc.engine import run_qc
from skua.runtime import open_runtime

console = Console()
qc_app = typer.Typer(help="Automatic QC: run, report, calibrate.", no_args_is_help=True)

# Which side of the threshold is a failure.  "min": score must stay >= threshold.
# "max": score must stay <= threshold.
DIRECTIONS: dict[str, str] = {
    "resolution": "min",
    "filesize": "min",
    "sharpness": "min",
    "face": "min",
    "phash": "max",
    "ocr": "max",
}
CALIBRATION_STEPS = (0.5, 0.75, 1.0, 1.25, 1.5)

ConfigOption = Annotated[Path | None, typer.Option("--config", help="Config file override")]
BatchOption = Annotated[str, typer.Option("--batch", help="Batch id, id prefix or name")]


def _would_fail(scores: list[float], threshold: float, direction: str) -> int:
    if direction == "max":
        return sum(1 for score in scores if score >= threshold)
    return sum(1 for score in scores if score < threshold)


def _by_check(results: list[QCResult]) -> dict[str, list[QCResult]]:
    grouped: dict[str, list[QCResult]] = defaultdict(list)
    for result in results:
        grouped[result.check_name].append(result)
    return dict(grouped)


@qc_app.command("auto")
def qc_auto(ctx: typer.Context, batch: BatchOption, config_file: ConfigOption = None) -> None:
    """Run every enabled check over a batch and record the verdicts."""
    state = get_state(ctx)
    rt = open_runtime(resolve_config_file(ctx, config_file), log_level=state.log_level)
    try:
        target = rt.repo.find_batch(batch)
        report = run_qc(rt.repo, rt.storage, target.id, rt.config)
    except SkuaError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc

    failures = [
        (row, json.loads(row.qc_auto_json))
        for row in sorted(
            rt.repo.images(batch_id=target.id, status="qc_auto_fail"), key=lambda r: r.seq
        )
        if row.qc_auto_json
    ]
    if failures:
        table = Table(title=f"{target.name} - failures (run {report.run_id})")
        table.add_column("seq", justify="right")
        table.add_column("image")
        table.add_column("failed")
        table.add_column("scores", overflow="fold")
        for row, summary in failures:
            scores = ", ".join(
                f"{name}={value:.4g}"
                for name, value in (summary.get("scores") or {}).items()
                if value is not None
            )
            table.add_row(str(row.seq), row.id[-8:], ",".join(summary.get("failed", [])), scores)
        console.print(table)

    per_check = ", ".join(
        f"{name}={count}" for name, count in sorted(report.per_check_fail.items())
    )
    # The face check degrades to a non-blocking WARN (never FAIL) whenever the
    # detector itself couldn't run for the batch (no model, worker crash/timeout,
    # malformed output) - see `checks/face.py`'s `_detector_skip`. That must never be
    # silent: count it separately from `per_check_fail`, which already folds it in
    # alongside genuine face-count/composition failures.
    face_skipped = sum(
        1
        for row in rt.repo.qc_results(target.id, report.run_id)
        if row.check_name == "face" and row.detail_json and "skipped" in json.loads(row.detail_json)
    )
    console.print(
        f"run [bold]{report.run_id}[/bold]  "
        f"pass [green]{report.passed}[/green]  fail [red]{report.failed}[/red]"
        + (f"  ({per_check})" if per_check else "")
        + (f"  face: skipped ({face_skipped})" if face_skipped else "")
    )
    raise typer.Exit(1 if report.failed else 0)


@qc_app.command("report")
def qc_report(ctx: typer.Context, batch: BatchOption, config_file: ConfigOption = None) -> None:
    """Per-check pass rates and score distributions for the batch's latest QC run."""
    state = get_state(ctx)
    rt = open_runtime(resolve_config_file(ctx, config_file), log_level=state.log_level)
    try:
        target = rt.repo.find_batch(batch)
    except SkuaError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc

    results = rt.repo.qc_results(target.id)
    if not results:
        console.print(
            f"[yellow]no qc results for {target.name}; run `pipeline qc auto` first[/yellow]"
        )
        raise typer.Exit(1)

    run_id = results[0].run_id
    table = Table(title=f"{target.name} - qc report (run {run_id})")
    columns: list[tuple[str, Literal["left", "right"]]] = [
        ("check", "left"),
        ("n", "right"),
        ("pass", "right"),
        ("pass %", "right"),
        ("warn", "right"),
        ("min", "right"),
        ("median", "right"),
        ("max", "right"),
        ("threshold", "right"),
    ]
    for column, justify in columns:
        table.add_column(column, justify=justify)

    for name, rows in sorted(_by_check(results).items()):
        scores = [row.score for row in rows if row.score is not None]
        passed = sum(1 for row in rows if row.passed)
        warned = sum(1 for row in rows if not row.passed and row.severity == "warn")
        thresholds = {row.threshold for row in rows if row.threshold is not None}
        table.add_row(
            name,
            str(len(rows)),
            str(passed),
            f"{passed / len(rows):.0%}",
            str(warned),
            f"{min(scores):.4g}" if scores else "-",
            f"{statistics.median(scores):.4g}" if scores else "-",
            f"{max(scores):.4g}" if scores else "-",
            f"{next(iter(thresholds)):.4g}" if len(thresholds) == 1 else "-",
        )
    console.print(table)

    counts = rt.repo.counts_by_status(target.id)
    console.print("  ".join(f"{status}={count}" for status, count in sorted(counts.items())))


@qc_app.command("calibrate")
def qc_calibrate(ctx: typer.Context, batch: BatchOption, config_file: ConfigOption = None) -> None:
    """Score quantiles per check plus the would-fail count at candidate thresholds."""
    state = get_state(ctx)
    rt = open_runtime(resolve_config_file(ctx, config_file), log_level=state.log_level)
    try:
        target = rt.repo.find_batch(batch)
    except SkuaError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc

    results = rt.repo.qc_results(target.id)
    if not results:
        console.print(
            f"[yellow]no qc results for {target.name}; run `pipeline qc auto` first[/yellow]"
        )
        raise typer.Exit(1)

    table = Table(title=f"{target.name} - threshold calibration (run {results[0].run_id})")
    for column in ("check", "n", "min", "p25", "median", "p75", "max", "threshold", "dir"):
        table.add_column(column, justify="right" if column != "check" else "left")
    for step in CALIBRATION_STEPS:
        table.add_column(f"fail@{step:g}x", justify="right")

    for name, rows in sorted(_by_check(results).items()):
        scores = sorted(row.score for row in rows if row.score is not None)
        if not scores:
            continue
        thresholds = {row.threshold for row in rows if row.threshold is not None}
        threshold = next(iter(thresholds)) if len(thresholds) == 1 else None
        direction = DIRECTIONS.get(name, "min")
        if len(scores) >= 2:
            p25, _, p75 = statistics.quantiles(scores, n=4, method="inclusive")
        else:
            p25 = p75 = statistics.median(scores)

        row_cells = [
            name,
            str(len(scores)),
            f"{scores[0]:.4g}",
            f"{p25:.4g}",
            f"{statistics.median(scores):.4g}",
            f"{p75:.4g}",
            f"{scores[-1]:.4g}",
            f"{threshold:.4g}" if threshold is not None else "-",
            direction,
        ]
        for step in CALIBRATION_STEPS:
            if threshold is None:
                row_cells.append("-")
            else:
                row_cells.append(str(_would_fail(scores, threshold * step, direction)))
        table.add_row(*row_cells)

    console.print(table)
    console.print(
        "[dim]dir=min fails below the threshold, dir=max fails above it; "
        "fail@Nx = images rejected if the threshold were multiplied by N[/dim]"
    )
