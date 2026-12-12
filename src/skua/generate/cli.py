"""`pipeline generate` - plan a batch from a spec and run it against ComfyUI."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from skua.cli_utils import get_state, resolve_config_file
from skua.comfy.http_client import RealComfyClient
from skua.errors import SkuaError
from skua.generate.matrix import expand
from skua.generate.runner import DRY_RUN_BATCH_ID, plan_batch, plan_from_fix, run_batch
from skua.generate.spec import load_spec
from skua.runtime import open_runtime, utc_now_iso
from skua.storage import paths

console = Console()


def _dry_run(spec_path: Path) -> None:
    """Print the expansion table without touching the DB.

    The file-name column uses the all-zero placeholder batch id and today's date: the
    real batch id and `created_at` only exist once the batch is created.  seq, seed and
    the variable columns are exactly what planning will write.
    """
    spec = load_spec(spec_path)
    planned = expand(spec)
    now = utc_now_iso()
    var_keys = [k for k, v in spec.variables.items() if len(v) > 1] or list(spec.variables)

    table = Table(title=f"{spec.name} - dry run ({spec.expand})")
    table.add_column("seq", justify="right")
    table.add_column("seed", justify="right")
    for key in var_keys:
        table.add_column(key, overflow="fold")
    table.add_column("filename", overflow="fold")

    for item in planned:
        filename = paths.image_filename(
            item.vars["character"], now, DRY_RUN_BATCH_ID, item.seq, item.seed
        )
        table.add_row(
            str(item.seq),
            str(item.seed),
            *[item.vars.get(key, "") for key in var_keys],
            filename,
        )
    console.print(table)
    console.print(f"[bold]{len(planned)} image(s)[/bold] - dry run, nothing written")


def generate_command(
    ctx: typer.Context,
    spec: Annotated[Path | None, typer.Argument(help="Batch spec YAML")] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print the expansion and exit")
    ] = False,
    new_batch: Annotated[
        bool, typer.Option("--new-batch", help="Fork a new batch instead of resuming")
    ] = False,
    from_fix: Annotated[
        str | None, typer.Option("--from-fix", help="Regenerate the qc_fix images of a batch")
    ] = None,
    plan_only: Annotated[bool, typer.Option("--plan-only", help="Plan without generating")] = False,
    config_file: Annotated[
        Path | None, typer.Option("--config", help="Config file override")
    ] = None,
) -> None:
    if (spec is None) == (from_fix is None):
        console.print("[red]give exactly one of SPEC or --from-fix BATCH[/red]")
        raise typer.Exit(2)

    if dry_run:
        if spec is None:
            console.print("[red]--dry-run needs a SPEC[/red]")
            raise typer.Exit(2)
        _dry_run(spec)
        raise typer.Exit(0)

    state = get_state(ctx)
    resolved_config = resolve_config_file(ctx, config_file)
    rt = open_runtime(resolved_config, log_level=state.log_level)
    try:
        if from_fix is not None:
            batch = plan_from_fix(rt.repo, from_fix, rt.config)
        else:
            assert spec is not None
            batch = plan_batch(
                rt.repo, load_spec(spec), rt.config, spec_path=str(spec), new_batch=new_batch
            )

        console.print(
            f"batch [bold]{batch.id}[/bold] ({batch.name}) - {batch.planned_count} planned"
        )
        if plan_only:
            raise typer.Exit(0)

        client = RealComfyClient(rt.config.comfy.base_url, rt.config.comfy)
        report = run_batch(rt.repo, rt.storage, client, batch.id, rt.config)
    except SkuaError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc

    console.print(
        f"generated [green]{report.generated}[/green]  "
        f"failed [red]{report.failed}[/red]  skipped [yellow]{report.skipped}[/yellow]"
        + (f"  lost [yellow]{report.lost}[/yellow]" if report.lost else "")
    )
    if report.skipped:
        console.print(
            f"[yellow]{report.skipped} row(s) exhausted generate.max_attempts "
            f"({rt.config.generate.max_attempts}); inspect images.error, then retry with "
            f"`pipeline admin set-status <id> planned`[/yellow]"
        )
    if report.settled_unwritten:
        console.print(
            f"[yellow]{report.settled_unwritten} row(s) settled as generated but their file"
            " failed to write; run `pipeline doctor` (add --repair to reclaim them for"
            " regeneration)[/yellow]"
        )

    all_skipped = report.skipped > 0 and not (
        report.generated or report.failed or report.lost or report.settled_unwritten
    )
    raise typer.Exit(1 if (report.failed or report.lost or all_skipped) else 0)
