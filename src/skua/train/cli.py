"""`pipeline dataset build`, `pipeline lora train`, `pipeline lora test`.

Every command's first action is `require_train_extra(...)`: the [train] extra is optional
and absent by default, and an operator who forgot it must get one line telling them the
command to run, not a six-frames-deep ImportError from inside diffusers.
"""

from __future__ import annotations

import functools
import hashlib
import json
import re
import shlex
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from skua.cli_utils import get_state, handle_errors, resolve_config_file
from skua.config import TrainConfig
from skua.db.models import Image
from skua.errors import SkuaError
from skua.logging import get_logger
from skua.runtime import Runtime, open_runtime, utc_now_iso
from skua.train import import_dataset
from skua.train._deps import require_train_extra
from skua.train.captions import CHARACTER
from skua.train.curate import CurationReport
from skua.train.evaluate import EVAL_PROMPTS, QC_PASS_MIN, EvalReport

console = Console()
log = get_logger(__name__)

# The LoRA must be evaluated against the checkpoint it was trained on; the dataset specs
# and train.base_model both pin SDXL base 1.0, and its ComfyUI file name is this.
EVAL_BASE_MODEL = "sd_xl_base_1.0.safetensors"

# `pipeline lora train --dataset-name`'s default - the one dataset this pipeline built
# before `--dataset-name` existed (`export_dataset.DATASET_DIRNAME`, mirrored here as a
# literal rather than a top-level import so this module doesn't need to pull in
# `export_dataset.py` just for one constant - see that module's own top-level-import
# note next to `dataset_content_dir`/`dataset_root` inside `lora_train`).
DEFAULT_DATASET_NAME = "char01_lora"

# `--name`/`--dataset-name` both end up as a path component under data/train/ - this is
# the safety net against a path-traversal-shaped value (`../x`, an absolute path, a
# name containing `/`) ever reaching `Path.mkdir`/`Path.rename` unchecked. Deliberately
# narrower than every filesystem-legal name: lowercase-only keeps a dataset name and its
# derived `<name>.safetensors` output name predictable to type back on a command line.
_DATASET_NAME_RE = re.compile(r"^[a-z0-9_-]{1,64}$")


def _validate_dataset_name(name: str, *, option: str) -> str:
    if not _DATASET_NAME_RE.match(name):
        raise SkuaError(
            f"{option} {name!r} is not a valid dataset name - must match"
            f" {_DATASET_NAME_RE.pattern!r} (lowercase letters, digits, '_' and '-',"
            " 1-64 characters; no path separators)"
        )
    return name


# `_resolve_reference`'s two tiers: a human already vetted these (exported/published), vs.
# these are only auto/manually QC-passed and still sitting in the same in-flight pool that
# curation is about to score against this very reference - using one of them as the anchor
# risks the dataset partially anchoring against itself.
_REVIEWED_REFERENCE_STATUSES = {"exported", "published"}
_UNREVIEWED_REFERENCE_STATUSES = {"qc_pass", "qc_auto_pass"}

dataset_app = typer.Typer(help="LoRA training-set construction.", no_args_is_help=True)
train_app = typer.Typer(help="LoRA training and evaluation.", no_args_is_help=True)


@dataset_app.callback()
def dataset_callback() -> None:
    """Dataset commands."""


@train_app.callback()
def train_callback() -> None:
    """LoRA commands."""


def _load_candidates(rt: Runtime, batch_refs: Sequence[str]) -> tuple[list[Image], int]:
    """Every `qc_auto_pass` image with a file, across the named batches, seq-ordered.

    Returns `(rows, excluded_dropped)` -- the second value is how many otherwise-eligible
    rows were dropped because a reviewer marked them ✕ in Playground. A human ✕ outranks
    auto-QC in the same way a ★ does, just in the other direction: an image a reviewer
    explicitly rejected must never re-enter a LoRA dataset through the batch path.
    """
    rows: list[Image] = []
    seen: set[str] = set()
    excluded_dropped = 0
    for ref in batch_refs:
        batch = rt.repo.find_batch(ref)
        for row in rt.repo.images(batch_id=batch.id, status="qc_auto_pass"):
            if not row.file_key or row.id in seen:
                continue
            if row.excluded:
                excluded_dropped += 1
                continue
            seen.add(row.id)
            rows.append(row)
    return rows, excluded_dropped


def _load_favorite_candidates(rt: Runtime, character: str) -> tuple[list[Image], int]:
    """Every human-favourited image with a file, regardless of QC status.

    `--favorites` sources from `images.favorite` instead of a named batch's
    `qc_auto_pass` rows: a reviewer starring an image in Playground is an explicit
    "재학습 후보" judgment that outranks auto-QC, so a favourite that never passed (or
    was never even run through) automatic QC is still included here. The caller reports
    how many of them lack `qc_auto_pass` (via the second return value) so that fact is
    visible in the curation output rather than silently smoothed over.

    `character`: restricts to that character (the CLI default is `CHARACTER`, preserving
    the original char01-only behavior); an empty string means no character filter at all
    -- character-agnostic sourcing, for a future style-only dataset that isn't anchored
    to one identity.

    `excluded=False`: `Repo.set_favorite`/`Repo.set_excluded` enforce mutual exclusion
    going forward, so `favorite=True` already implies `excluded=0` for any row written
    through the app. This filter is a second safety net for rows that predate that
    invariant -- e.g. a legacy row with `favorite=1 AND excluded=1` written directly to
    the database before 0004 existed. The resolution for that conflict is ✕ wins: such a
    row fails this query's `excluded = 0` clause and is silently dropped, the same as any
    other excluded image.
    """
    rows = [
        row
        for row in rt.repo.images(character=character or None, favorite=True, excluded=False)
        if row.file_key
    ]
    missing_qc_auto_pass = sum(1 for row in rows if row.status != "qc_auto_pass")
    return rows, missing_qc_auto_pass


def _newest_image_with_status(rt: Runtime, statuses: set[str]) -> Image | None:
    """The newest candidate reference image in one of `statuses`.

    Filters `excluded` too: the reference is the identity anchor curation measures every
    candidate against, and an image a reviewer explicitly threw out is not a defensible
    "정본 룩" -- the same reasoning as dropping ✕'d rows from the candidate pool itself,
    just applied to the one row this function singles out.
    """
    rows = [
        row
        for row in rt.repo.images(character=CHARACTER, status=statuses)
        if row.file_key and not row.excluded
    ]
    if not rows:
        return None
    return max(rows, key=lambda row: (row.created_at, row.id))


@dataclass(frozen=True)
class ReferenceResolution:
    """What `_resolve_reference` picked (spec §0 row 5), and how much to trust it."""

    path: Path
    # None only for an explicit `train.reference_image` file path, which is not
    # necessarily one of this run's candidate rows - there is nothing to exclude.
    image_id: str | None
    # True iff drawn from the qc_pass/qc_auto_pass fallback tier (I4): the reference is
    # itself sitting in the in-flight candidate pool this run is about to curate.
    unreviewed: bool


def _resolve_reference(rt: Runtime) -> ReferenceResolution:
    """The identity anchor (spec §0 row 5). Explicit config wins; otherwise the newest
    exported/published char01 on record, which is the "정본 룩" the spec means.

    Tiered, not a single query across every plausible status: an exported/published image
    was reviewed by a human and is the actual "canonical look" the spec means. A
    qc_pass/qc_auto_pass image has not been reviewed - it is still sitting in the very
    candidate pool this run is about to curate. Picking one of those as the reference lets
    the in-flight pool anchor against itself (whatever CLIP quirk or lucky seed made it
    score highest becomes the target everything else is measured against), so it is only
    ever a last resort, and a loud one - the caller excludes it from its own candidate
    pool and stamps the exported manifest `reference_unreviewed: true` accordingly.
    """
    configured = rt.config.train.reference_image
    if configured:
        path = Path(configured).expanduser()
        if not path.is_file():
            raise SkuaError(f"train.reference_image does not exist: {path}")
        return ReferenceResolution(path=path, image_id=None, unreviewed=False)

    newest = _newest_image_with_status(rt, _REVIEWED_REFERENCE_STATUSES)
    if newest is not None:
        path = rt.storage.local_path(str(newest.file_key))
        if not path.is_file():
            raise SkuaError(f"reference image row {newest.id} points at a missing file: {path}")
        return ReferenceResolution(path=path, image_id=newest.id, unreviewed=False)

    newest = _newest_image_with_status(rt, _UNREVIEWED_REFERENCE_STATUSES)
    if newest is None:
        raise SkuaError(
            f"no reference image: set train.reference_image, or export a {CHARACTER!r} image first"
        )
    log.warning(
        "curate: no exported/published reference image; falling back to an unreviewed"
        " qc-passed candidate as the identity anchor - the curated dataset may"
        " partially anchor against itself and is NOT fit for a production LoRA."
        " Export/publish a reviewed image and set train.reference_image once one"
        " exists, then rebuild before training anything you intend to ship.",
        character=CHARACTER,
        reference_image_id=newest.id,
    )
    path = rt.storage.local_path(str(newest.file_key))
    if not path.is_file():
        raise SkuaError(f"reference image row {newest.id} points at a missing file: {path}")
    return ReferenceResolution(path=path, image_id=newest.id, unreviewed=True)


def _print_curation(
    report: CurationReport,
    pool: int,
    favorites_missing_qc_auto_pass: int | None = None,
    excluded_dropped: int = 0,
) -> None:
    table = Table(title="curation")
    table.add_column("metric")
    table.add_column("value", justify="right")
    table.add_row("candidate pool", str(pool))
    if favorites_missing_qc_auto_pass is not None:
        table.add_row("favorites without qc_auto_pass", str(favorites_missing_qc_auto_pass))
    if excluded_dropped:
        table.add_row("excluded (제외)", str(excluded_dropped))
    table.add_row("selected", str(len(report.selected)))
    table.add_row("target", str(report.target_count))
    table.add_row("mean identity similarity", f"{report.mean_similarity:.4f}")
    if report.selected:
        table.add_row("min identity similarity", f"{report.selected[-1].similarity:.4f}")
        table.add_row("max identity similarity", f"{report.selected[0].similarity:.4f}")
    table.add_row(
        f"rejected < identity_min {report.identity_min}",
        str(len(report.rejected_by("identity_min"))),
    )
    table.add_row(
        f"rejected near-dup >= {report.near_dup_max}", str(len(report.rejected_by("near_dup")))
    )
    table.add_row("rejected: no valid pHash", str(len(report.rejected_by("no_phash"))))
    console.print(table)
    if report.shortfall:
        console.print(
            f"[yellow]{len(report.selected)} of {report.target_count} images - short by"
            f" {report.shortfall}. Generate more candidates (another"
            f" specs/dataset_char01_*.yaml batch, or new seed bases on the existing ones)"
            f" and re-run; or lower train.identity_min if the pool is genuinely"
            f" consistent and the cut is too tight.[/yellow]"
        )


def _print_eval(report: EvalReport, identity_pass: float) -> None:
    table = Table(
        title=(
            f"LoRA evaluation (dataset {report.dataset_count} images"
            + (f", checkpoint-{report.checkpoint}" if report.checkpoint else "")
            + ")"
        )
    )
    table.add_column("strength", justify="right")
    for test_id, _ in EVAL_PROMPTS:
        table.add_column(test_id, justify="right")
    table.add_column("mean identity", justify="right")
    table.add_column("QC pass", justify="right")
    table.add_column("verdict")

    colours = {"PASS": "green", "BORDERLINE": "yellow", "FAIL": "red"}
    for strength in report.strengths:
        by_test = {item.test_id: item for item in strength.scores}
        cells = []
        for test_id, _ in EVAL_PROMPTS:
            item = by_test.get(test_id)
            if item is None:
                cells.append("-")
            else:
                cells.append(f"{item.identity:.3f}" + ("" if item.qc_passed else " ✗"))
        table.add_row(
            f"{strength.strength:.2f}",
            *cells,
            f"{strength.mean_identity:.4f}",
            f"{strength.qc_pass_rate:.0%}",
            f"[{colours[strength.verdict]}]{strength.verdict}[/{colours[strength.verdict]}]",
        )
    console.print(table)
    console.print(
        f"identity_score threshold {identity_pass} (train.identity_pass, original spec"
        f" §7.4: face match ~4/5); QC pass floor {QC_PASS_MIN:.0%}; ✗ marks an image"
        " that failed automatic QC"
    )
    for strength in report.strengths:
        if strength.integrity_error is not None:
            console.print(
                f"[red]strength {strength.strength:.2f}: FAIL - {strength.integrity_error}"
                " - never averaged as a partial result[/red]"
            )

    best = report.best
    if best is None:
        console.print("[red]no results[/red]")
        return
    console.print(
        f"best strength [bold]{best.strength:.2f}[/bold]"
        f" - overall [{colours[report.overall_verdict]}]{report.overall_verdict}"
        f"[/{colours[report.overall_verdict]}]"
    )
    if report.overall_verdict != "PASS":
        console.print(
            "[yellow]below threshold. In order: re-evaluate an earlier checkpoint"
            " (`pipeline lora test --checkpoint 1500`, then 1200, 900 - late checkpoints"
            " overfit the pool's backgrounds before they lose the face); if every"
            " checkpoint is short, the training set is the problem - raise"
            " train.identity_min, regenerate candidates near the reference image's seed,"
            " and rebuild.[/yellow]"
        )


@dataset_app.command("build")
@handle_errors
def dataset_build(
    ctx: typer.Context,
    batches: Annotated[
        str | None,
        typer.Option("--batches", help="Comma-separated batch ids, id-prefixes or names."),
    ] = None,
    favorites: Annotated[
        bool,
        typer.Option(
            "--favorites",
            help=(
                "Source candidates from favourited images (any QC status) instead of"
                " --batches. Mutually exclusive with --batches."
            ),
        ),
    ] = False,
    character: Annotated[
        str,
        typer.Option(
            "--character",
            help=(
                "Restrict --favorites sourcing to this character (default: the pipeline's"
                " CHARACTER constant, i.e. today's char01-only behavior). Pass --character"
                ' "" for character-agnostic sourcing (e.g. a future style-only dataset not'
                " anchored to one identity). Ignored when using --batches."
            ),
        ),
    ] = CHARACTER,
    count: Annotated[
        int | None,
        typer.Option("--count", help="Target image count (default train.dataset_count)."),
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Curate and report without writing the dataset.")
    ] = False,
    config_file: Annotated[
        Path | None, typer.Option("--config", help="Config file override")
    ] = None,
) -> None:
    """Curate qc-passed (or favourited) candidates into data/train/char01_lora/
    (spec §1.2-1.3)."""
    require_train_extra("`pipeline dataset build`")
    if bool(batches) == favorites:
        raise SkuaError(
            "dataset build needs exactly one of --batches or --favorites, not both (or neither)"
        )

    from skua.train import embed
    from skua.train.curate import Candidate, select_dataset
    from skua.train.export_dataset import dataset_root, export_dataset

    state = get_state(ctx)
    rt = open_runtime(resolve_config_file(ctx, config_file), log_level=state.log_level)
    try:
        favorites_missing_qc_auto_pass: int | None = None
        excluded_dropped = 0
        if favorites:
            rows, favorites_missing_qc_auto_pass = _load_favorite_candidates(rt, character)
            source_desc = "favourited images"
            if not rows:
                scope = f"{character!r} " if character else ""
                raise SkuaError(f"no favourited (favorite=1) {scope}images with a file found")
            if favorites_missing_qc_auto_pass:
                log.warning(
                    "curate: favourited images included despite not being qc_auto_pass"
                    " -- an explicit human 재학습 후보 mark outranks auto-QC",
                    count=favorites_missing_qc_auto_pass,
                    total=len(rows),
                )
        else:
            assert batches is not None  # bool(batches) == favorites (False) guard above
            refs = [ref.strip() for ref in batches.split(",") if ref.strip()]
            if not refs:
                raise SkuaError("--batches needs at least one batch id, prefix or name")
            rows, excluded_dropped = _load_candidates(rt, refs)
            source_desc = ", ".join(refs)
            if not rows:
                raise SkuaError(f"no qc_auto_pass images in {source_desc}")

        ref_resolution = _resolve_reference(rt)
        reference_path = ref_resolution.path
        # I4: the reference image never candidates against itself, whether or not it
        # is the unreviewed fallback - it is a no-op for a reviewed reference (those
        # aren't qc_auto_pass, so _load_candidates never returns them anyway; a
        # favourited reference image, however, CAN show up in `rows` via --favorites).
        if ref_resolution.image_id is not None:
            before = len(rows)
            rows = [row for row in rows if row.id != ref_resolution.image_id]
            if len(rows) != before:
                log.info(
                    "curate: excluded the reference image from its own candidate pool",
                    reference_image_id=ref_resolution.image_id,
                )
            if not rows:
                raise SkuaError(
                    f"no candidates in {source_desc} once the reference image itself"
                    " was excluded from its own candidate pool"
                )
        if ref_resolution.unreviewed:
            console.print(
                "[yellow]reference image is unreviewed (qc_pass/qc_auto_pass, not"
                " exported/published) - excluded from its own candidate pool, but the"
                " curated dataset may still partially anchor against itself. NOT fit"
                " for a production LoRA until a reviewed reference exists (see the"
                " warning above).[/yellow]"
            )
        target = count if count is not None else rt.config.train.dataset_count

        console.print(
            f"embedding {len(rows)} candidate(s) with {rt.config.train.clip_model}"
            f" against {reference_path.name}"
        )
        embedder = embed.load_clip_embedder(rt.config.train.clip_model)
        detector = embed.open_face_detector(rt.config.qc.face.model_path)
        margin = rt.config.train.face_crop_margin

        reference = embed.embed_files([reference_path], embedder, detector=detector, margin=margin)[
            0
        ]
        vectors = embed.embed_files(
            [rt.storage.local_path(str(row.file_key)) for row in rows],
            embedder,
            detector=detector,
            margin=margin,
        )

        candidates = [
            Candidate(
                image_id=row.id,
                file_key=str(row.file_key),
                seed=row.seed,
                prompt=row.prompt,
                variables=json.loads(row.vars_json or "{}"),
                phash=row.phash,
                embedding=vector,
            )
            for row, vector in zip(rows, vectors, strict=True)
        ]
        report = select_dataset(
            candidates,
            reference,
            identity_min=rt.config.train.identity_min,
            near_dup_max=rt.config.train.near_dup_max,
            count=target,
        )
        _print_curation(report, len(rows), favorites_missing_qc_auto_pass, excluded_dropped)

        if dry_run:
            console.print("[yellow]--dry-run: nothing written[/yellow]")
            raise typer.Exit(0)

        result = export_dataset(
            report,
            storage=rt.storage,
            root=dataset_root(Path(rt.config.paths.data_root)),
            instance_prompt=rt.config.train.instance_prompt,
            now=utc_now_iso(),
            reference_unreviewed=ref_resolution.unreviewed,
        )
        console.print(
            f"exported [green]{result.count}[/green] image(s) -> {result.image_dir}\n"
            f"captions -> {result.caption_dir}\nmanifest -> {result.manifest_path}"
        )
    finally:
        rt.conn.close()

    raise typer.Exit(1 if report.shortfall else 0)


def _print_import_plan(plan: import_dataset.ImportPlan) -> None:
    table = Table(title="dataset import")
    table.add_column("file")
    table.add_column("status")
    table.add_column("detail")
    for accepted in plan.accepted:
        width, height = accepted.image.size
        table.add_row(
            accepted.source_path.name,
            "[green]accept[/green]",
            f"{width}x{height}, phash {accepted.phash_hex}",
        )
    for rejected in plan.rejected:
        table.add_row(rejected.source_path.name, "[red]reject[/red]", rejected.reason)
    console.print(table)
    console.print(f"accepted {len(plan.accepted)}, rejected {len(plan.rejected)}")


@dataset_app.command("import")
@handle_errors
def dataset_import(
    ctx: typer.Context,
    src_dir: Annotated[
        Path,
        typer.Argument(
            help="Directory of external images to import (png/jpg/jpeg/webp, non-recursive)."
        ),
    ],
    name: Annotated[
        str, typer.Option("--name", help="Dataset name; writes to data/train/<name>/current/.")
    ],
    trigger: Annotated[
        str, typer.Option("--trigger", help="Trigger token, emitted first in every caption.")
    ],
    min_edge: Annotated[
        int,
        typer.Option(
            "--min-edge", help="Minimum of width/height in pixels to accept a source image."
        ),
    ] = import_dataset.DEFAULT_MIN_EDGE,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run", help="Validate and print the accept/reject table without writing."
        ),
    ] = False,
    config_file: Annotated[
        Path | None, typer.Option("--config", help="Config file override")
    ] = None,
) -> None:
    """Import an external image folder into data/train/<name>/current/, captioned by the
    WD14 tagger (SmilingWolf/wd-swinv2-tagger-v3)."""
    require_train_extra("`pipeline dataset import`")
    _validate_dataset_name(name, option="--name")

    state = get_state(ctx)
    rt = open_runtime(resolve_config_file(ctx, config_file), log_level=state.log_level)
    try:
        plan = import_dataset.plan_import(src_dir, min_edge=min_edge)
        _print_import_plan(plan)

        if dry_run:
            for item in plan.accepted:
                item.image.close()
            console.print("[yellow]--dry-run: nothing written[/yellow]")
            raise typer.Exit(0)

        if not plan.accepted:
            raise SkuaError(f"no images accepted from {src_dir}; nothing to import")

        console.print(
            f"tagging {len(plan.accepted)} image(s) with WD14 (SmilingWolf/wd-swinv2-tagger-v3)"
        )
        from skua.train import tagger as tagger_mod

        data_root = Path(rt.config.paths.data_root)
        tg = tagger_mod.load_tagger(data_root)
        result = import_dataset.write_import(
            plan, name=name, trigger=trigger, data_root=data_root, tagger=tg, now=utc_now_iso()
        )
        console.print(
            f"imported [green]{len(result.accepted)}[/green] image(s) -> {result.image_dir}\n"
            f"captions -> {result.caption_dir}\nmanifest -> {result.manifest_path}"
        )
    finally:
        rt.conn.close()


def _resolve_train_overrides(
    cfg: TrainConfig,
    *,
    dataset_name: str,
    output_name: str | None,
    base_model: str | None,
    instance_prompt: str | None,
    steps: int | None,
    rank: int | None,
    learning_rate: float | None,
    train_text_encoder: bool | None,
) -> TrainConfig:
    """Apply `pipeline lora train`'s CLI overrides onto `cfg`. Every option except
    `dataset_name` defaults to `None` ("keep cfg's own value" -
    `train.lora_output_name`/`train.base_model`/`train.instance_prompt`/
    `train.max_train_steps`/`train.rank`/`train.learning_rate`/
    `train.train_text_encoder`), so an invocation with every override omitted
    (and `dataset_name` at its own default, `DEFAULT_DATASET_NAME`) returns `cfg`
    unchanged: the exact same `trainer.build_command(...)` argv as before these options
    existed.

    Output-name collision guard: `--dataset-name` pointed at anything other than the
    default `char01_lora`, with `--output-name` omitted, does NOT fall through to
    `cfg.lora_output_name` (`train.lora_output_name`, itself defaulting to
    `char01_lora.safetensors`) - that would let training a second, unrelated dataset
    silently overwrite the first one's published LoRA the moment `publish_lora` runs.
    It derives `<dataset-name>.safetensors` instead, logged so the choice is visible.

    Every merged field is re-validated through `TrainConfig.model_validate` (not
    `model_copy`, which does NOT re-run field validators) - `--rank -3`/`--steps 0`/
    `--output-name ""` must fail cleanly here, not deep inside `build_command` or the
    launched subprocess.
    """
    overrides: dict[str, object] = {}
    if output_name is not None:
        overrides["lora_output_name"] = output_name
    elif dataset_name != DEFAULT_DATASET_NAME:
        derived_output_name = f"{dataset_name}.safetensors"
        log.info(
            "train: --dataset-name differs from the default and --output-name was not"
            " given; publishing as <dataset-name>.safetensors instead of"
            " train.lora_output_name to avoid overwriting the default LoRA",
            dataset_name=dataset_name,
            output_name=derived_output_name,
        )
        overrides["lora_output_name"] = derived_output_name
    if base_model is not None:
        overrides["base_model"] = base_model
    if instance_prompt is not None:
        overrides["instance_prompt"] = instance_prompt
    if steps is not None:
        overrides["max_train_steps"] = steps
    if rank is not None:
        overrides["rank"] = rank
    if learning_rate is not None:
        overrides["learning_rate"] = learning_rate
    if train_text_encoder is not None:
        overrides["train_text_encoder"] = train_text_encoder
    if not overrides:
        return cfg
    try:
        return TrainConfig.model_validate({**cfg.model_dump(), **overrides})
    except ValidationError as exc:
        errors = "; ".join(
            f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}" for err in exc.errors()
        )
        raise SkuaError(f"invalid lora train override(s): {errors}") from exc


@train_app.command("train")
@handle_errors
def lora_train(
    ctx: typer.Context,
    resume: Annotated[
        bool, typer.Option("--resume", help="Resume from the latest checkpoint in output/.")
    ] = False,
    dataset_name: Annotated[
        str,
        typer.Option(
            "--dataset-name",
            help="Training-set name; trains on data/train/<name>/current/img.",
        ),
    ] = DEFAULT_DATASET_NAME,
    output_name: Annotated[
        str | None,
        typer.Option(
            "--output-name",
            help="Published LoRA file name (default: train.lora_output_name).",
        ),
    ] = None,
    base_model: Annotated[
        str | None,
        typer.Option(
            "--base-model",
            help="Base SDXL checkpoint, any HF repo id (default: train.base_model).",
        ),
    ] = None,
    instance_prompt: Annotated[
        str | None,
        typer.Option(
            "--instance-prompt",
            help="Training instance prompt (default: train.instance_prompt).",
        ),
    ] = None,
    steps: Annotated[
        int | None,
        typer.Option("--steps", help="Max training steps (default: train.max_train_steps)."),
    ] = None,
    rank: Annotated[
        int | None, typer.Option("--rank", help="LoRA rank (default: train.rank).")
    ] = None,
    learning_rate: Annotated[
        float | None,
        typer.Option(
            "--learning-rate", help="Optimizer learning rate (default: train.learning_rate)."
        ),
    ] = None,
    train_text_encoder: Annotated[
        bool | None,
        typer.Option(
            "--train-text-encoder/--no-train-text-encoder",
            help=(
                "Also train the text encoder, not just the UNet LoRA (default: off /"
                " train.train_text_encoder)."
            ),
        ),
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print the full accelerate command and exit.")
    ] = False,
    config_file: Annotated[
        Path | None, typer.Option("--config", help="Config file override")
    ] = None,
) -> None:
    """Train the SDXL LoRA by wrapping diffusers' train_dreambooth_lora_sdxl.py (spec §2).

    `--dataset-name`/`--output-name`/`--base-model`/`--instance-prompt`/`--steps`/
    `--rank`/`--learning-rate`/`--train-text-encoder` all default to reproducing
    exactly the pre-existing behavior (the `char01_lora` dataset, `train.*` config
    values) - passing none of them is byte-identical to every invocation before these
    options existed.
    """
    require_train_extra("`pipeline lora train`")
    _validate_dataset_name(dataset_name, option="--dataset-name")

    from skua.train import trainer
    from skua.train.export_dataset import dataset_content_dir, dataset_root

    state = get_state(ctx)
    rt = open_runtime(resolve_config_file(ctx, config_file), log_level=state.log_level)
    try:
        cfg = _resolve_train_overrides(
            rt.config.train,
            dataset_name=dataset_name,
            output_name=output_name,
            base_model=base_model,
            instance_prompt=instance_prompt,
            steps=steps,
            rank=rank,
            learning_rate=learning_rate,
            train_text_encoder=train_text_encoder,
        )
        data_root = Path(rt.config.paths.data_root)
        root = dataset_root(data_root, dataset_name)
        content_dir = dataset_content_dir(root)
        image_dir = content_dir / "img"
        output_dir = root / "output"  # a sibling of current/, never touched by export
        dataset_manifest_path = content_dir / "manifest.json"
        log_path = data_root / "logs" / "lora_train.log"

        count = trainer.preflight_dataset(image_dir)
        if not dataset_manifest_path.is_file():
            raise SkuaError(
                f"no training manifest at {dataset_manifest_path} - build the"
                f" {dataset_name!r} dataset first: `pipeline dataset build` (curated"
                " in-pipeline candidates) if this is the default char01_lora dataset,"
                f" or `pipeline dataset import SRC_DIR --name {dataset_name} --trigger"
                " TRIGGER` (external images) otherwise"
            )
        # Checked up front, dry-run included: `publish_lora` only discovers a missing
        # `comfy_loras_dir` after the (up to 12h) training run finishes, which is much
        # too late to tell an operator they misconfigured a path.
        comfy_loras_dir = Path(cfg.comfy_loras_dir)
        if not comfy_loras_dir.is_dir():
            raise SkuaError(f"train.comfy_loras_dir does not exist: {comfy_loras_dir}")
        script = trainer.resolve_script(data_root)

        if dry_run:
            # A non-mutating peek (never quarantines anything): --dry-run must not have
            # side effects. resolved_rank mirrors what run_training would actually use -
            # the live run manifest's rank if one exists (it may have drifted to 8 after
            # an OOM fallback), else cfg.rank (which already carries --rank, if given)
            # for a fresh launch.
            resolved_rank = cfg.rank
            resume_from = None
            if resume:
                existing_manifest = trainer.load_run_manifest(output_dir)
                if existing_manifest is not None:
                    resolved_rank = existing_manifest.rank
                resume_from = trainer.newest_complete_checkpoint(output_dir)
                if resume_from is None:
                    raise SkuaError(
                        f"--resume requested but {output_dir} has no complete checkpoint"
                        " to resume from"
                    )
            cmd = trainer.build_command(
                cfg,
                script=script,
                image_dir=image_dir,
                output_dir=output_dir,
                rank=resolved_rank,
                resume_from=resume_from,
            )
            console.print(f"[bold]{count}[/bold] training image(s) in {image_dir}")
            console.print(f"comfy_loras_dir: {comfy_loras_dir}")
            # markup=False: the command line itself can contain [] (e.g. a prompt or
            # path) that Rich would otherwise try to parse as markup. soft_wrap=True:
            # this is meant to be copy-pasted into a terminal, not reflowed.
            console.print(shlex.join(cmd), markup=False, soft_wrap=True)
            env = trainer.training_env({}, mps_high_watermark_ratio=cfg.mps_high_watermark_ratio)
            console.print("env: " + " ".join(f"{k}={v}" for k, v in sorted(env.items())))
            console.print(f"log: {log_path}")
            raise typer.Exit(0)

        total_steps = cfg.max_train_steps
        console.print(
            f"training on [bold]{count}[/bold] image(s), rank {cfg.rank}, {total_steps} steps,"
            f" checkpoint every {cfg.checkpoint_every}\nlog -> {log_path}"
        )

        def on_progress(done: int, total: int) -> None:
            if done and done % 50 == 0:
                console.print(f"  step {done}/{total} ({done / total:.0%})")

        result = trainer.run_training(
            cfg,
            script=script,
            image_dir=image_dir,
            output_dir=output_dir,
            dataset_manifest_path=dataset_manifest_path,
            log_path=log_path,
            resume=resume,
            runner=functools.partial(trainer.subprocess_runner, on_progress=on_progress),
        )
        if result.oom_retried:
            console.print(
                f"[yellow]OOM at rank {cfg.rank}; retried at rank {result.rank}."
                f" The rank-{cfg.rank} output was moved to"
                f" {result.oom_salvage_dir}[/yellow]"
            )
        if result.returncode != 0:
            tail_lines = [line for line in result.tail.splitlines() if line.strip()][-5:]
            if tail_lines:
                console.print("\n".join(tail_lines), markup=False, soft_wrap=True)
            raise SkuaError(
                f"training failed (exit {result.returncode}, rank {result.rank},"
                f" {result.attempts} attempt(s)). See {log_path}."
            )

        published = trainer.publish_lora(output_dir, comfy_loras_dir, cfg.lora_output_name)
        console.print(f"trained at rank [bold]{result.rank}[/bold] -> [green]{published}[/green]")
        console.print("next: `uv run pipeline lora test`")
    finally:
        rt.conn.close()


@train_app.command("test")
@handle_errors
def lora_test(
    ctx: typer.Context,
    checkpoint: Annotated[
        int | None,
        typer.Option(
            "--checkpoint", help="Evaluate output/checkpoint-N instead of the final LoRA."
        ),
    ] = None,
    config_file: Annotated[
        Path | None, typer.Option("--config", help="Config file override")
    ] = None,
) -> None:
    """Generate T1-T3 x strength, score identity against the dataset centroid (spec §3)."""
    require_train_extra("`pipeline lora test`")

    from skua.comfy.http_client import RealComfyClient
    from skua.generate.runner import plan_batch, run_batch
    from skua.generate.spec import load_spec
    from skua.qc.engine import run_qc
    from skua.train import embed, evaluate, trainer
    from skua.train.export_dataset import dataset_content_dir, dataset_root

    state = get_state(ctx)
    rt = open_runtime(resolve_config_file(ctx, config_file), log_level=state.log_level)
    try:
        cfg = rt.config.train
        root = dataset_root(Path(rt.config.paths.data_root))
        content_dir = dataset_content_dir(root)
        manifest_path = content_dir / "manifest.json"
        if not manifest_path.is_file():
            raise SkuaError(
                f"no training manifest at {manifest_path} - run `pipeline dataset build` first"
            )

        # A checkpoint is published under its own name so the final LoRA is never
        # clobbered by an intermediate evaluation.
        lora_name = cfg.lora_output_name
        if checkpoint is not None:
            stem = Path(cfg.lora_output_name).stem
            lora_name = f"{stem}_ckpt{checkpoint}.safetensors"
            published = trainer.publish_lora(
                root / "output", cfg.comfy_loras_dir, lora_name, checkpoint=checkpoint
            )
            console.print(f"evaluating checkpoint-{checkpoint} -> {published}")
        else:
            published = Path(cfg.comfy_loras_dir) / lora_name
            if not published.is_file():
                raise SkuaError(f"{published} does not exist - run `pipeline lora train` first")

        # C3: fold the actual weights' sha256 into the eval spec name (and therefore
        # spec_hash) - `lora_name` alone is not a stable identity for a batch. Two
        # different training runs with the same train.lora_output_name would otherwise
        # produce byte-different weights behind an *identical* spec, and plan_batch
        # would reuse the previous run's stale batch/images instead of evaluating this
        # artifact. See evaluate.build_eval_spec's docstring.
        lora_digest = hashlib.sha256(published.read_bytes()).hexdigest()[:12]

        embedder = embed.load_clip_embedder(cfg.clip_model)
        detector = embed.open_face_detector(rt.config.qc.face.model_path)
        centroid = evaluate.load_dataset_centroid(
            manifest_path,
            content_dir / "img",
            embedder,
            detector=detector,
            margin=cfg.face_crop_margin,
            cache_path=root / "centroid.json",
        )
        dataset_count = int(json.loads(manifest_path.read_text(encoding="utf-8"))["count"])

        specs = evaluate.write_eval_specs(
            root / "eval",
            lora_name=lora_name,
            model=EVAL_BASE_MODEL,
            strengths=cfg.eval_strengths,
            lora_digest=lora_digest,
        )

        client = RealComfyClient(rt.config.comfy.base_url, rt.config.comfy)
        per_strength: dict[float, list[evaluate.ImageScore]] = {}
        for strength, spec_path in specs:
            console.print(f"strength {strength}: generating 3 image(s)")
            batch = plan_batch(rt.repo, load_spec(spec_path), rt.config, spec_path=str(spec_path))
            run_batch(rt.repo, rt.storage, client, batch.id, rt.config)
            run_qc(rt.repo, rt.storage, batch.id, rt.config)

            rows = [
                row
                for row in rt.repo.images(batch_id=batch.id)
                if row.file_key and row.status in {"qc_auto_pass", "qc_auto_fail"}
            ]
            if not rows:
                raise SkuaError(f"strength {strength} produced no images; see the batch log")
            vectors = embed.embed_files(
                [rt.storage.local_path(str(row.file_key)) for row in rows],
                embedder,
                detector=detector,
                margin=cfg.face_crop_margin,
            )
            per_strength[strength] = [
                evaluate.ImageScore(
                    image_id=row.id,
                    test_id=evaluate.test_id_for(json.loads(row.vars_json or "{}")),
                    identity=embed.cosine(vector, centroid),
                    qc_passed=row.status == "qc_auto_pass",
                    file_key=str(row.file_key),
                )
                for row, vector in zip(rows, vectors, strict=True)
            ]

        report = evaluate.build_report(
            per_strength,
            dataset_count=dataset_count,
            checkpoint=checkpoint,
            identity_pass=cfg.identity_pass,
        )
        _print_eval(report, cfg.identity_pass)
    finally:
        rt.conn.close()

    raise typer.Exit(0 if report.overall_verdict == "PASS" else 1)
