"""Planning and execution of a generation batch.

Planning is idempotent on `spec_hash`: the same spec always resolves to the same
batch, and a re-run only fills in the rows that are still `planned`/`gen_failed`.
Every seed and every file name is decided here, at plan time, and written to the DB -
so a partially generated batch can be resumed without recomputing anything.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from ulid import ULID

import skua.comfy as _comfy_pkg
from skua.comfy.client import ComfyClient, Progress
from skua.comfy.workflow import LoraSpec, RenderParams, WorkflowTemplate, load_template
from skua.config import Config
from skua.db.engine import tx
from skua.db.models import Batch, Image
from skua.db.repo import Increment, Repo
from skua.errors import ComfyError, GenerationCancelled, IllegalTransition, SkuaError
from skua.generate.detail import detail_params
from skua.generate.matrix import PlannedImage, expand
from skua.generate.spec import BatchSpec, RenderExtraSpec, spec_hash
from skua.logging import get_logger
from skua.runtime import utc_now_iso
from skua.storage import paths
from skua.storage.base import Storage

log = get_logger(__name__)

DRY_RUN_BATCH_ID = "0" * 26  # placeholder ULID for --dry-run file names
TEMPLATES_DIR = Path(_comfy_pkg.__file__).resolve().parent / "templates"

_CLAIMABLE = {"planned", "gen_failed"}
_MAX_ERROR_CHARS = 2000
_MAX_MESSAGE_DIGEST_CHARS = 1500
_LEASE_MARGIN_S = 60.0
_LEASE_RENEW_INTERVAL_S = 30.0
FIX_SEED_OFFSET = 1_000_000
_MAX_FORK_ATTEMPTS = 10_000


@dataclass(frozen=True)
class RunReport:
    generated: int
    failed: int
    skipped: int
    lost: int = 0
    settled_unwritten: int = 0
    cancelled: int = 0


class _SettledUnwrittenError(Exception):
    """Internal signal: the DB settle to `generated` committed, but writing the fetched
    bytes to storage failed afterward. The row is correctly `generated` in the DB, so
    this must NOT be routed through the generic gen_failed/lost handling in `run_batch`
    (both would try - and fail - a `generating -> ...` transition on a row that is no
    longer `generating`, mislabeling it `lost`). It is its own RunReport bucket instead;
    `pipeline doctor` already detects (and, with `--repair`, fixes) a `generated` row
    with a missing file."""


def build_spec_json(spec: BatchSpec, config: Config) -> str:
    """Snapshot stored in `batches.spec_json`: the spec, the full effective config and
    the batch-level QC config after the spec's `qc:` block is deep-merged in."""
    return json.dumps(
        {
            "spec": spec.model_dump(mode="json"),
            "config": config.model_dump(mode="json"),
            "effective_qc": config.qc.merged_with(spec.qc).model_dump(mode="json"),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def batch_render_extra(batch: Batch) -> RenderExtraSpec:
    """Read a batch's optional render parameters back out of its `spec_json` snapshot.

    Batches planned before `render_extra` existed simply have no such key; an all-None
    RenderExtraSpec is exactly right for them (every optional binding then keeps its
    template default), so a legacy or malformed snapshot degrades instead of raising.
    """
    try:
        snapshot = json.loads(batch.spec_json)
        raw = snapshot.get("spec", {}).get("render_extra") or {}
    except (json.JSONDecodeError, AttributeError):  # pragma: no cover - defensive
        return RenderExtraSpec()
    if not isinstance(raw, dict):  # pragma: no cover - defensive
        return RenderExtraSpec()
    try:
        return RenderExtraSpec.model_validate(raw)
    except ValidationError:  # pragma: no cover - defensive
        return RenderExtraSpec()


def _resolve_identity(repo: Repo, spec: BatchSpec, new_batch: bool) -> tuple[BatchSpec, str]:
    """Return the spec variant to record and its hash.

    Without `--new-batch` that is the spec as written.  With `--new-batch` the spec is
    renamed to `{name}#2`, `#3`, ... until the resulting hash is free; the name suffix
    *is* the hash salt, because `name` is part of the canonical JSON.

    Note: renaming does not change `fixed`/`incrementing` seeds, so a forked batch
    regenerates identical images under those policies (the pHash check will flag them).
    Only `seeds.policy = random` derives fresh seeds, since it hashes the spec hash.
    """
    if not new_batch:
        return spec, spec_hash(spec)
    attempt = 2
    while True:
        candidate = spec.model_copy(update={"name": f"{spec.name}#{attempt}"})
        candidate_hash = spec_hash(candidate)
        if repo.get_batch_by_hash(candidate_hash) is None:
            return candidate, candidate_hash
        attempt += 1


def image_row(
    planned: PlannedImage,
    *,
    spec: BatchSpec,
    batch_id: str,
    batch_created_at: str,
) -> dict[str, object]:
    """One `images` insert payload with the storage key already decided."""
    character = planned.vars["character"]
    filename = paths.image_filename(
        character, batch_created_at, batch_id, planned.seq, planned.seed
    )
    return {
        "id": str(ULID()),
        "batch_id": batch_id,
        "seq": planned.seq,
        "parent_image_id": None,
        "character": character,
        "style": planned.vars.get("style"),
        "content_grade": spec.content_grade,
        "model": spec.model,
        "lora_json": json.dumps(
            [{"name": lora.name, "strength": lora.strength} for lora in spec.loras]
        ),
        "prompt": planned.prompt,
        "negative_prompt": planned.negative_prompt,
        "vars_json": json.dumps(planned.vars, sort_keys=True, ensure_ascii=False),
        "seed": planned.seed,
        "cfg": planned.cfg,
        "steps": planned.steps,
        "sampler": planned.sampler,
        "scheduler": planned.scheduler,
        "width": planned.width,
        "height": planned.height,
        "file_key": paths.generated_key(batch_created_at, batch_id, filename),
    }


def plan_batch(
    repo: Repo,
    spec: BatchSpec,
    config: Config,
    spec_path: str | None = None,
    new_batch: bool = False,
) -> Batch:
    """Create (or reuse) the batch for `spec` and insert its `planned` image rows.

    Idempotent: an existing batch with the same `spec_hash` is returned untouched.
    Batch row and image rows are written in one transaction, so "batch exists" always
    implies "its planned rows exist".
    """
    effective_spec, effective_hash = _resolve_identity(repo, spec, new_batch)
    existing = repo.get_batch_by_hash(effective_hash)
    if existing is not None:
        return existing

    planned = expand(effective_spec)
    with tx(repo.conn):
        batch = repo.create_batch(
            name=effective_spec.name,
            spec_path=spec_path,
            spec_json=build_spec_json(effective_spec, config),
            spec_hash=effective_hash,
            workflow_template=effective_spec.workflow or config.generate.default_workflow,
            planned_count=len(planned),
        )
        repo.insert_planned_images(
            [
                image_row(
                    item,
                    spec=effective_spec,
                    batch_id=batch.id,
                    batch_created_at=batch.created_at,
                )
                for item in planned
            ]
        )
    return batch


def _lease_until(seconds: float) -> str:
    """A future timestamp in the same shape as `utc_now_iso()` (microsecond precision,
    `Z`-suffixed) - `lease_expires_at` is compared lexicographically against it."""
    return (datetime.now(UTC) + timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"


def _lease_seconds(config: Config) -> float:
    """The lease must cover the *whole* claimed operation, not just the job itself:
    `submit()`'s own retry budget (`submit_timeout_s * (retries + 1)`) plus
    `job_timeout_s`, plus a fixed margin for scheduling/network jitter. It is also
    renewed from the progress callback (`_progress_relay`) so a job that legitimately
    runs long never falls victim to `doctor`'s expired-lease reclaim."""
    return (
        config.comfy.submit_timeout_s * (config.comfy.retries + 1)
        + config.comfy.job_timeout_s
        + _LEASE_MARGIN_S
    )


def _render_params(row: Image, batch_id: str, extra: RenderExtraSpec) -> RenderParams:
    loras = [
        LoraSpec(name=str(item["name"]), strength=float(item["strength"]))
        for item in json.loads(row.lora_json)
    ]
    return RenderParams(
        prompt=row.prompt,
        negative_prompt=row.negative_prompt,
        seed=row.seed,
        steps=row.steps,
        cfg=row.cfg,
        sampler=row.sampler,
        scheduler=row.scheduler,
        width=row.width,
        height=row.height,
        model=row.model,
        filename_prefix=f"{batch_id}/{row.seq:04d}",
        loras=loras,
        rescale_multiplier=extra.rescale_multiplier,
        style_prompt=extra.style_prompt,
        detail=detail_params(extra),
    )


def _message_digest(messages: list[Any]) -> str:
    """Truncated JSON rendering of a `HistoryEntry.messages` list (e.g. the
    `execution_error` payload), so a failed row's `error` column carries the actual
    reason ComfyUI gave, not just the bare terminal status string."""
    try:
        text = json.dumps(messages, default=str, ensure_ascii=False)
    except (TypeError, ValueError):  # pragma: no cover - defensive, messages is our own data
        text = str(messages)
    return text[:_MAX_MESSAGE_DIGEST_CHARS]


def _settle_generated(
    repo: Repo, row: Image, storage: Storage, data: bytes, claim_token: str
) -> None:
    """Mark a row generated, then - only once that commits - write its bytes.

    The DB transition happens *first*, guarded by `claim_token`: a worker whose claim
    was reclaimed by `doctor` (expired lease) and re-issued to a second claimant loses
    the conditional UPDATE and raises `IllegalTransition` before ever touching storage,
    so two workers racing on the same row can never overwrite each other's file. A
    crash between the transition committing and the write happening leaves a
    `generated` row with a missing file - `doctor`'s orphan scan
    (`find_missing_files`) already reports exactly that.

    `uq_images_sha256` is a real constraint: two batches can legitimately produce
    byte-identical output (same seed, or MOCK_DUP_RATE). The image is still good, so we
    keep it and drop only the duplicate hash, recording why - the pHash check reports
    the duplication properly a stage later.
    """
    assert row.file_key is not None  # set at plan time
    sha256 = hashlib.sha256(data).hexdigest()
    fields: dict[str, Any] = {
        "file_key": row.file_key,
        "file_bytes": len(data),
        "sha256": sha256,
        "generated_at": utc_now_iso(),
        "error": None,
    }
    guard = {"claim_token": claim_token}
    try:
        repo.transition(
            row.id,
            allowed_from={"generating"},
            to="generated",
            actor="generate",
            guard=guard,
            **fields,
        )
    except sqlite3.IntegrityError as exc:
        # SQLite's IntegrityError text never includes the index name, only
        # "UNIQUE constraint failed: <table>.<column>" - match on the column instead.
        if "images.sha256" not in str(exc):
            raise
        fields["sha256"] = None
        fields["error"] = f"duplicate_sha256:{sha256}"
        repo.transition(
            row.id,
            allowed_from={"generating"},
            to="generated",
            actor="generate",
            guard=guard,
            **fields,
        )
    try:
        storage.write(row.file_key, data, content_type="image/png", overwrite=True)
    except Exception as exc:
        raise _SettledUnwrittenError(str(exc)) from exc


def _progress_relay(
    repo: Repo,
    row: Image,
    claim_token: str,
    lease_seconds: float,
    on_progress: Callable[[Progress], None] | None,
) -> Callable[[Progress], None]:
    """Wrap the caller's `on_progress` so every progress event also pushes the row's
    lease out, throttled to at most once per `_LEASE_RENEW_INTERVAL_S` - otherwise the
    lease only ever reflects the estimate made at claim time."""
    state = {"last_renew": 0.0}

    def _relay(progress: Progress) -> None:
        now = time.monotonic()
        if now - state["last_renew"] >= _LEASE_RENEW_INTERVAL_S:
            repo.renew_lease(row.id, claim_token, _lease_until(lease_seconds))
            state["last_renew"] = now
        if on_progress is not None:
            on_progress(progress)

    return _relay


def _generate_one(
    repo: Repo,
    storage: Storage,
    client: ComfyClient,
    template: WorkflowTemplate,
    row: Image,
    batch_id: str,
    config: Config,
    client_id: str,
    claim_token: str,
    on_progress: Callable[[Progress], None] | None,
    *,
    render_extra: RenderExtraSpec,
    cancel_event: threading.Event | None = None,
) -> None:
    """Submit one row and persist its bytes.  Everything here is per-image and
    side-effect-free apart from the DB writes at its edges - this is the unit a
    future `max_inflight > 1` would run in a thread pool.

    `cancel_event`, when given, is threaded straight through to `client.wait()` -
    checkpoint (b) of the status/cancel design's three cancellation points - so a
    cooperative client (`RealComfyClient`) can exit a long wait within roughly one
    `poll_interval_s` of the event firing, instead of riding out the full
    `job_timeout_s`. A client that ignores the argument (e.g. a fake in a test with no
    cancellation support) simply never observes it.
    """
    graph = template.render(_render_params(row, batch_id, render_extra))
    prompt_id = client.submit(graph, client_id)
    repo.set_prompt_id(row.id, prompt_id)

    relay = _progress_relay(repo, row, claim_token, _lease_seconds(config), on_progress)
    try:
        entry = client.wait(
            prompt_id,
            timeout_s=config.comfy.job_timeout_s,
            on_progress=relay,
            cancel_event=cancel_event,
        )
    except ComfyError as exc:
        if "timeout" in str(exc).lower():
            # Free the GPU for the retry instead of leaving an orphaned job running
            # server-side while this attempt settles as failed.
            try:
                client.interrupt()
            except Exception as interrupt_exc:  # best effort, never fatal
                log.warning(
                    "interrupt after wait timeout failed",
                    prompt_id=prompt_id,
                    error=str(interrupt_exc),
                )
        raise

    if entry.status != "success":
        raise ComfyError(
            f"prompt {prompt_id} finished with status={entry.status}: "
            f"{_message_digest(entry.messages)}"
        )
    if not entry.outputs:
        raise ComfyError(f"prompt {prompt_id} produced no outputs")

    data = client.fetch_output(entry.outputs[0])
    if not data:
        raise ComfyError(f"prompt {prompt_id} returned an empty image")
    _settle_generated(repo, row, storage, data, claim_token)


def run_batch(
    repo: Repo,
    storage: Storage,
    client: ComfyClient,
    batch_id: str,
    config: Config,
    on_progress: Callable[[Progress], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> RunReport:
    """Generate every claimable row of `batch_id`, sequentially (`max_inflight = 1`).

    Claimable = `planned` or `gen_failed` with `attempts < generate.max_attempts`. The
    attempt is charged at *claim* time (not on failure), so a row interrupted mid-flight
    keeps the attempt it already spent instead of getting a free retry on resume. Rows
    that exhausted their attempts are reported as `skipped`, never retried. Rows stuck
    in `generating` after a hard kill are `pipeline doctor`'s business (lease reclaim);
    a clean interrupt releases its own row back to `planned` here.

    Every settle/failure/release transition carries a `claim_token` guard: if this
    row's lease was reclaimed by `doctor` mid-job and re-claimed by a second worker,
    *this* worker's transition loses the conditional UPDATE (`IllegalTransition`)
    instead of clobbering the second worker's result. That is reported as `lost`, not
    `failed` - the row's actual fate now belongs to whoever holds the current claim.

    A row whose DB settle to `generated` commits but whose storage write then fails is
    reported as `settled_unwritten`, never `lost`/`failed`: the row is correctly
    `generated`, only the file is missing, and `pipeline doctor` already detects (and,
    with `--repair`, fixes) exactly that.

    `cancel_event` is optional and `None` by default -- every CLI caller keeps today's
    behaviour untouched. When a caller (the playground) supplies one,
    docs/superpowers/plans/2026-08-28-status-cancel.md's cooperative cancellation kicks
    in at two checkpoints here (the third lives inside `RealComfyClient.wait()`, via
    `_generate_one`): (1) at the top of this loop, before claiming the next row -- so a
    cancel that lands between two images stops the batch without submitting another
    `/prompt`; (2) via the `GenerationCancelled` raised out of `_generate_one` when
    `wait()` notices the event mid-job. Either path settles the in-flight row (if any)
    to `cancelled` with its `claim_token` guard, sweeps every still-`planned` row of
    this batch to `cancelled` too (`gen_failed` rows are left alone -- there is no
    `gen_failed -> cancelled` edge; a failed row keeps its failure), and marks the batch
    `cancelled`. If cancellation is requested but nothing was actually cancellable
    (everything already settled), the batch's fate is decided normally by
    `_finish_batch` instead -- a late cancel never overwrites a completed result
    (decision 9).
    """
    batch = repo.get_batch(batch_id)
    if batch is None:
        raise SkuaError(f"unknown batch {batch_id}")

    template = load_template(batch.workflow_template, TEMPLATES_DIR)
    render_extra = batch_render_extra(batch)
    rows = sorted(repo.images(batch_id=batch_id, status=_CLAIMABLE), key=lambda r: r.seq)
    lease_seconds = _lease_seconds(config)

    generated = failed = skipped = lost = settled_unwritten = cancelled = 0
    if rows:
        repo.set_batch_status(batch_id, "running")

    cancel_triggered = False
    for row in rows:
        if cancel_event is not None and cancel_event.is_set():
            cancel_triggered = True
            break
        if row.attempts >= config.generate.max_attempts:
            skipped += 1
            continue
        claim_token = uuid.uuid4().hex
        try:
            repo.transition(
                row.id,
                allowed_from=_CLAIMABLE,
                to="generating",
                actor="generate",
                lease_expires_at=_lease_until(lease_seconds),
                claim_token=claim_token,
                attempts=Increment(1),
            )
        except IllegalTransition:
            skipped += 1  # claimed by someone else between the SELECT and here
            continue

        # A fresh client_id per submit: the real server keys WS broadcast routing by
        # client_id, so reusing one across jobs would let a later submit's WS
        # connection steal an earlier waiter's socket (RealComfyClient.submit docstring).
        client_id = str(uuid.uuid4())
        try:
            _generate_one(
                repo,
                storage,
                client,
                template,
                row,
                batch_id,
                config,
                client_id,
                claim_token,
                on_progress,
                render_extra=render_extra,
                cancel_event=cancel_event,
            )
            generated += 1
        except GenerationCancelled:
            cancel_triggered = True
            try:
                repo.cancel_settle(row.id, "generating", claim_token=claim_token)
                cancelled += 1
            except IllegalTransition:
                # Lost the race to a settle that already won (e.g. `generated` committed
                # just before this row's cancel landed) -- same "lost claim" bucket as
                # every other settle race, not a crash.
                lost += 1
                log.warning("lost claim cancelling row", image_id=row.id, batch_id=batch_id)
            break
        except _SettledUnwrittenError as exc:
            # The row IS `generated` in the DB - only the file write failed after that
            # committed. Its own bucket, deliberately not `lost` or `failed`: no further
            # transition is attempted here, since one already succeeded.
            settled_unwritten += 1
            log.warning(
                "settled as generated but storage write failed - file is missing;"
                " run `pipeline doctor` to detect/repair",
                image_id=row.id,
                batch_id=batch_id,
                error=str(exc),
            )
        except IllegalTransition:
            lost += 1
            log.warning("lost claim settling row as generated", image_id=row.id, batch_id=batch_id)
        except Exception as exc:  # every other failure mode lands in gen_failed
            try:
                repo.transition(
                    row.id,
                    allowed_from={"generating"},
                    to="gen_failed",
                    actor="generate",
                    reason=type(exc).__name__,
                    error=str(exc)[:_MAX_ERROR_CHARS],
                    guard={"claim_token": claim_token},
                )
                failed += 1
            except IllegalTransition:
                lost += 1
                log.warning(
                    "lost claim settling row as gen_failed", image_id=row.id, batch_id=batch_id
                )
        except BaseException:
            try:
                repo.transition(
                    row.id,
                    allowed_from={"generating"},
                    to="planned",
                    actor="generate",
                    reason="interrupted",
                    lease_expires_at=None,
                    prompt_id=None,
                    claim_token=None,
                    guard={"claim_token": claim_token},
                )
            except IllegalTransition:
                log.warning(
                    "lost claim releasing row after interrupt",
                    image_id=row.id,
                    batch_id=batch_id,
                )
            raise

    if cancel_triggered or (cancel_event is not None and cancel_event.is_set()):
        cancelled += _settle_cancellation(repo, batch_id)
    _finish_batch(repo, batch_id)

    return RunReport(
        generated=generated,
        failed=failed,
        skipped=skipped,
        lost=lost,
        settled_unwritten=settled_unwritten,
        cancelled=cancelled,
    )


def _settle_cancellation(repo: Repo, batch_id: str) -> int:
    """Sweep every still-`planned` row of `batch_id` to `cancelled`. Returns how many
    actually moved. `gen_failed` rows are deliberately left untouched -- there is no
    `gen_failed -> cancelled` edge in `TRANSITIONS` (a failed row keeps its failure
    record rather than being disguised as a user cancellation)."""
    moved = 0
    for row in repo.images(batch_id=batch_id, status="planned"):
        try:
            repo.cancel_settle(row.id, "planned")
            moved += 1
        except IllegalTransition:
            # Raced with something else touching this row between the SELECT and the
            # conditional UPDATE (e.g. doctor's expired-lease reclaim); leave it be.
            log.warning("lost race cancelling planned row", image_id=row.id, batch_id=batch_id)
    return moved


def _finish_batch(repo: Repo, batch_id: str) -> None:
    counts = repo.counts_by_status(batch_id)
    outstanding = counts.get("planned", 0) + counts.get("generating", 0)
    if counts.get("gen_failed", 0):
        repo.set_batch_status(batch_id, "failed")
    elif outstanding:
        repo.set_batch_status(batch_id, "running")
    elif counts.get("cancelled", 0):
        repo.set_batch_status(batch_id, "cancelled")
    else:
        repo.set_batch_status(batch_id, "completed")


def _fork_ordinal_free(repo: Repo, fork_hash: str, fork_name: str) -> bool:
    """True when neither the candidate `spec_hash` nor the candidate batch `name` is
    already taken. Checked up front to avoid burning ordinals on the common case; the
    actual insert is still guarded by `sqlite3.IntegrityError` for the race window
    between this check and the write (see `plan_from_fix`)."""
    if repo.get_batch_by_hash(fork_hash) is not None:
        return False
    try:
        repo.find_batch(fork_name)
    except SkuaError as exc:
        return "no batch matches" in str(exc)
    return False


def plan_from_fix(repo: Repo, source_ref: str, config: Config) -> Batch:
    """Fork a new batch from the `qc_fix` images of `source_ref`.

    `qc_fix` is terminal (spec §3 decision 11): the retry is a *new* image row with
    `parent_image_id` set, which keeps the state graph acyclic and leaves the
    regeneration lineage in the data.

    Seed choice: `parent.seed + attempt * 1_000_000`, where `attempt` is the fork
    ordinal (1 for `#fix1`, 2 for `#fix2`, ...). It is derived (so a child's seed is
    readable from its parent's and its fork ordinal, and the whole fork is still
    reproducible from the DB), it is far outside any plausible `incrementing` run -
    combinations x per_variant stays orders of magnitude below 1e6 - so a fix batch
    never collides with the seed range its parent batch occupies, and multiplying by
    `attempt` keeps repeated forks of the same source from colliding with each other
    too. Batch identity is `sha256("{source_hash}:from_fix:{n}")` with the smallest
    ordinal `n` for which *both* that hash and the `#fix{n}` name are free; the insert
    itself is still guarded by `IntegrityError` for the race window between that check
    and the write, retrying the next ordinal, bounded by `_MAX_FORK_ATTEMPTS`.
    """
    source = repo.find_batch(source_ref)
    parents = sorted(repo.images(batch_id=source.id, status="qc_fix"), key=lambda r: r.seq)
    if not parents:
        raise SkuaError(f"batch {source.name} has no qc_fix images to regenerate")

    attempt = 1
    while attempt <= _MAX_FORK_ATTEMPTS:
        fork_hash = hashlib.sha256(f"{source.spec_hash}:from_fix:{attempt}".encode()).hexdigest()
        fork_name = f"{source.name}#fix{attempt}"
        if not _fork_ordinal_free(repo, fork_hash, fork_name):
            attempt += 1
            continue

        rows: list[dict[str, object]] = []
        try:
            with tx(repo.conn):
                batch = repo.create_batch(
                    name=fork_name,
                    spec_path=source.spec_path,
                    spec_json=source.spec_json,
                    spec_hash=fork_hash,
                    workflow_template=source.workflow_template,
                    planned_count=len(parents),
                )
                for seq, parent in enumerate(parents, start=1):
                    seed = parent.seed + attempt * FIX_SEED_OFFSET
                    filename = paths.image_filename(
                        parent.character, batch.created_at, batch.id, seq, seed
                    )
                    rows.append(
                        {
                            "id": str(ULID()),
                            "batch_id": batch.id,
                            "seq": seq,
                            "parent_image_id": parent.id,
                            "character": parent.character,
                            "style": parent.style,
                            "content_grade": parent.content_grade,
                            "model": parent.model,
                            "lora_json": parent.lora_json,
                            "prompt": parent.prompt,
                            "negative_prompt": parent.negative_prompt,
                            "vars_json": parent.vars_json,
                            "seed": seed,
                            "cfg": parent.cfg,
                            "steps": parent.steps,
                            "sampler": parent.sampler,
                            "scheduler": parent.scheduler,
                            "width": parent.width,
                            "height": parent.height,
                            "file_key": paths.generated_key(batch.created_at, batch.id, filename),
                        }
                    )
                repo.insert_planned_images(rows)
        except sqlite3.IntegrityError:
            # Lost a race against a concurrent fork of the same source between the
            # freedom check above and this write - retry with the next ordinal.
            attempt += 1
            continue
        return batch

    raise SkuaError(
        f"could not find a free fork ordinal for batch {source.name}"
        f" after {_MAX_FORK_ATTEMPTS} attempts"
    )
