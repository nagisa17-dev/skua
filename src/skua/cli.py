"""`pipeline` CLI root. Sub-apps are registered here; commands live in this module."""

import json as _json
import webbrowser
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated

import typer
import uvicorn

from skua import __version__
from skua.cli_utils import CLIState, get_state, handle_errors
from skua.config import Config, effective_sources, load_config
from skua.db.doctor import run_doctor
from skua.db.engine import connect, init_data_root
from skua.db.repo import Repo
from skua.errors import SkuaError
from skua.runtime import load_and_configure, open_runtime
from skua.storage.base import Storage
from skua.storage.local import LocalStorage
from skua.storage.sync import sync_storage

app = typer.Typer(
    name="pipeline",
    help="Skua — ComfyUI batch generation + QC pipeline.",
    no_args_is_help=True,
    add_completion=False,
)

config_app = typer.Typer(help="Inspect configuration.", no_args_is_help=True)
dev_app = typer.Typer(help="Developer tooling (mock ComfyUI server).", no_args_is_help=True)
comfy_app = typer.Typer(help="Talk to ComfyUI: ping, render a workflow.", no_args_is_help=True)
admin_app = typer.Typer(help="Escape hatches. Every change is audited.", no_args_is_help=True)
storage_app = typer.Typer(help="Storage materialisation.", no_args_is_help=True)

app.add_typer(config_app, name="config")
app.add_typer(dev_app, name="dev")
app.add_typer(comfy_app, name="comfy")
app.add_typer(admin_app, name="admin")
app.add_typer(storage_app, name="storage")


@app.callback()
def main(
    ctx: typer.Context,
    config: Annotated[
        Path | None,
        typer.Option("--config", help="Extra config file, highest-priority file layer."),
    ] = None,
    log_level: Annotated[
        str | None,
        typer.Option("--log-level", help="Override [logging].level (DEBUG/INFO/WARNING/ERROR)."),
    ] = None,
) -> None:
    """Skua pipeline."""
    ctx.obj = CLIState(config_file=config, log_level=log_level)


@app.command("version")
def version_cmd() -> None:
    """Print the package version."""
    typer.echo(__version__)


@config_app.callback()
def config_callback() -> None:
    """Configuration commands."""


@dev_app.callback()
def dev_callback() -> None:
    """Developer commands."""


@dev_app.command("mock-comfy")
def dev_mock_comfy(
    host: Annotated[str, typer.Option("--host", help="Bind address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind port.")] = 8190,
) -> None:
    """Run the mock ComfyUI server (same contract as the real one)."""
    from skua.comfy.mock.server import create_mock_app

    typer.echo(f"mock ComfyUI on http://{host}:{port}")
    uvicorn.run(create_mock_app(), host=host, port=port, log_level="info")


@comfy_app.callback()
def comfy_callback() -> None:
    """ComfyUI commands."""


@comfy_app.command("ping")
def comfy_ping(ctx: typer.Context) -> None:
    """Check that the configured ComfyUI server answers."""
    from skua.comfy.http_client import RealComfyClient

    cfg = load_config_from_ctx(ctx)
    with RealComfyClient(cfg.comfy.base_url, cfg.comfy) as client:
        ok = client.health()
    typer.echo(f"{cfg.comfy.base_url}: {'ok' if ok else 'UNREACHABLE'}")
    raise typer.Exit(0 if ok else 1)


@comfy_app.command("render-workflow")
@handle_errors
def comfy_render_workflow(
    ctx: typer.Context,
    spec: Annotated[Path, typer.Argument(help="Batch spec YAML.")],
    index: Annotated[int, typer.Option("--index", help="Expansion index to render.")] = 0,
) -> None:
    """Render one image's workflow graph and print it. Nothing is submitted."""
    from skua.comfy.preview import load_preview_params
    from skua.comfy.workflow import canonical_json, load_template

    cfg = load_config_from_ctx(ctx)
    params = load_preview_params(spec, index)
    template = load_template(cfg.generate.default_workflow)
    typer.echo(canonical_json(template.render(params)), nl=False)


@admin_app.callback()
def admin_callback() -> None:
    """Administrative commands."""


@storage_app.callback()
def storage_callback() -> None:
    """Storage commands."""


def load_config_from_ctx(ctx: typer.Context) -> Config:
    """Load config honouring the root callback's global flags, and install logging."""
    state = get_state(ctx)
    return load_and_configure(state.config_file, state.log_level)


@config_app.command("show")
def config_show(
    ctx: typer.Context,
    effective: Annotated[
        bool,
        typer.Option("--effective", help="Show merged values with the layer each came from."),
    ] = False,
) -> None:
    """Print the resolved configuration."""
    state = get_state(ctx)
    cfg = load_config(config_file=state.config_file)
    if not effective:
        typer.echo(_json.dumps(cfg.model_dump(mode="json"), indent=2, sort_keys=True))
        return
    sources = effective_sources(config_file=state.config_file)
    flat = dict(_flatten_json(cfg.model_dump(mode="json")))
    width = max(len(key) for key in flat)
    for key in sorted(flat):
        typer.echo(f"{key.ljust(width)}  {flat[key]!r:<40} ({sources.get(key, 'default')})")


def _flatten_json(data: dict[str, object], prefix: str = "") -> Iterator[tuple[str, object]]:
    for key, value in data.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, dict):
            yield from _flatten_json(value, f"{dotted}.")
        else:
            yield dotted, value


@app.command("init")
def init_cmd(ctx: typer.Context) -> None:
    """Create the data root and the SQLite database (idempotent)."""
    cfg = load_config_from_ctx(ctx)
    dirs = init_data_root(cfg)
    conn = connect(Path(cfg.paths.db_path))
    tables = conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table'").fetchone()[0]
    conn.close()
    typer.echo(f"data_root: {cfg.paths.data_root}")
    for path in dirs:
        typer.echo(f"  {path}")
    typer.echo(f"db: {cfg.paths.db_path} ({tables} tables)")


@app.command("doctor")
def doctor_cmd(
    ctx: typer.Context,
    repair: Annotated[
        bool,
        typer.Option(
            "--repair",
            help="Also reclaim 'generated' rows with a missing file back to 'planned'"
            " (default: report-only).",
        ),
    ] = False,
) -> None:
    """Reclaim crashed generation leases and report missing artifacts."""
    cfg = load_config_from_ctx(ctx)
    conn = connect(Path(cfg.paths.db_path))
    try:
        report = run_doctor(Repo(conn), _storage_for(cfg), repair=repair)
    finally:
        conn.close()
    typer.echo(f"reclaimed {len(report.reclaimed)} expired lease(s)")
    for image_id in report.reclaimed:
        typer.echo(f"  {image_id} generating -> planned")
    typer.echo(f"missing files: {len(report.missing_files)}")
    for image_id, key in report.missing_files:
        typer.echo(f"  {image_id} {key}")
    if repair:
        typer.echo(f"repaired {len(report.repaired)} generated row(s) with a missing file")
        for image_id in report.repaired:
            typer.echo(f"  {image_id} generated -> planned")


def _storage_for(cfg: Config) -> Storage:
    """The configured storage backend (local filesystem for now)."""
    return LocalStorage(Path(cfg.paths.data_root))


@admin_app.command("set-status")
@handle_errors
def admin_set_status(
    ctx: typer.Context,
    image_id: Annotated[str, typer.Argument(help="Image id (full ULID).")],
    status: Annotated[str, typer.Argument(help="Target status, any value from the enum.")],
    reason: Annotated[str | None, typer.Option("--reason", help="Audit note.")] = None,
) -> None:
    """Force an image into any status (audited as actor 'cli.admin')."""
    cfg = load_config_from_ctx(ctx)
    conn = connect(Path(cfg.paths.db_path))
    try:
        repo = Repo(conn)
        image = repo.get_image(image_id)
        if image is None:
            typer.echo(f"no image {image_id}", err=True)
            raise typer.Exit(1)
        before = image.status
        repo.force_status(image_id, status, actor="cli.admin", reason=reason)
    finally:
        conn.close()
    typer.echo(f"{image_id}: {before} -> {status}")


from skua.export.exporter import export_batch  # noqa: E402
from skua.generate.cli import generate_command  # noqa: E402
from skua.playground.app import create_app as create_playground_app  # noqa: E402
from skua.qc.cli import qc_app  # noqa: E402
from skua.review.app import create_app  # noqa: E402
from skua.train.cli import dataset_app, train_app  # noqa: E402

app.command("generate")(generate_command)
app.add_typer(qc_app, name="qc")
app.add_typer(dataset_app, name="dataset")
app.add_typer(train_app, name="lora")


@qc_app.command("review")
@handle_errors
def qc_review(
    ctx: typer.Context,
    batch: str = typer.Option(..., "--batch", help="Batch id, id-prefix, or name"),
    port: int = typer.Option(None, "--port", help="Port to bind (defaults to config.review.port)"),
    open_browser: bool = typer.Option(False, "--open", help="Open the review page in a browser"),
) -> None:
    """Serve the grid/focus QC review web UI for a batch."""
    state = get_state(ctx)
    rt = open_runtime(state.config_file, log_level=state.log_level)
    try:
        resolved_batch = rt.repo.find_batch(batch)
    finally:
        rt.conn.close()
    review_app = create_app(Path(rt.config.paths.db_path), rt.storage, rt.config)
    bound_port = port if port is not None else rt.config.review.port
    if open_browser:
        webbrowser.open(
            f"http://{rt.config.review.host}:{bound_port}/review?batch={resolved_batch.id}"
        )
    uvicorn.run(review_app, host=rt.config.review.host, port=bound_port)


@app.command("playground")
@handle_errors
def playground_cmd(
    ctx: typer.Context,
    port: int = typer.Option(
        None, "--port", help="Port to bind (defaults to config.playground.port)"
    ),
    open_browser: bool = typer.Option(False, "--open", help="Open the playground in a browser"),
) -> None:
    """Serve the local prompt-to-image Playground web UI."""
    from skua.comfy.http_client import RealComfyClient
    from skua.playground.preflight import detail_preflight

    state = get_state(ctx)
    rt = open_runtime(state.config_file, log_level=state.log_level)
    try:
        with RealComfyClient(rt.config.comfy.base_url, rt.config.comfy) as client:
            if not client.health():
                raise SkuaError(
                    f"ComfyUI is unreachable at {rt.config.comfy.base_url}"
                    " - start it before running `pipeline playground`"
                )
            detail_available, detail_reason = detail_preflight(client, rt.config)
        if not detail_available and detail_reason is not None:
            # Loud on the console (this is a "you are missing a file" message a user must
            # actually read), and carried into the UI so the disabled toggle can explain
            # itself instead of just looking broken.
            typer.secho(f"경고: {detail_reason}", fg=typer.colors.YELLOW, err=True)
        playground_app = create_playground_app(
            Path(rt.config.paths.db_path),
            rt.storage,
            rt.config,
            detail_available=detail_available,
            detail_unavailable_reason=detail_reason,
        )
    finally:
        rt.conn.close()
    bound_port = port if port is not None else rt.config.playground.port
    if open_browser:
        webbrowser.open(f"http://{rt.config.playground.host}:{bound_port}/")
    uvicorn.run(playground_app, host=rt.config.playground.host, port=bound_port)


@app.command("export")
@handle_errors
def export_cmd(
    ctx: typer.Context,
    batch: str = typer.Option(..., "--batch", help="Batch id, id-prefix, or name"),
    format: str = typer.Option(None, "--format", help="Output format: png|jpg|webp"),
    quality: int = typer.Option(None, "--quality", help="Encoder quality (jpeg/webp)"),
    max_edge: int = typer.Option(
        None, "--max-edge", help="Downscale long edge to this many pixels (0=off)"
    ),
) -> None:
    """Export QC-passed images with embedded/sidecar metadata, transitioning to 'exported'."""
    state = get_state(ctx)
    rt = open_runtime(state.config_file, log_level=state.log_level)
    try:
        resolved_batch = rt.repo.find_batch(batch)
        report = export_batch(
            rt.repo,
            rt.storage,
            resolved_batch.id,
            rt.config,
            fmt=format,
            quality=quality,
            max_edge=max_edge,
        )
    finally:
        rt.conn.close()
    typer.echo(f"exported={report.exported} skipped={report.skipped} failed={report.failed}")
    raise typer.Exit(1 if report.failed else 0)


@storage_app.command("sync")
@handle_errors
def storage_sync_cmd(
    ctx: typer.Context,
    prune: bool = typer.Option(
        False, "--prune", help="Remove files whose DB row no longer has that status"
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print actions without writing"),
) -> None:
    """Materialize qc_pass/ and rejected/ trees from DB state."""
    state = get_state(ctx)
    rt = open_runtime(state.config_file, log_level=state.log_level)
    try:
        report = sync_storage(rt.repo, rt.storage, prune=prune, dry_run=dry_run)
    finally:
        rt.conn.close()
    if dry_run:
        for line in report.actions:
            typer.echo(line)
    typer.echo(
        f"copied={report.copied} skipped={report.skipped}"
        f" pruned={report.pruned} failed={report.failed}"
    )
    raise typer.Exit(1 if report.failed else 0)
