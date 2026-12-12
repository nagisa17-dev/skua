"""Playground — a single-page "type a prompt, see images" web UI.

Mirrors `skua.review.app`'s shape (per-request sqlite connection via `Depends`,
templates + static mounted alongside this module) with one addition: `POST
/api/generate` plans a batch synchronously (fast — it is just DB writes) and then
runs it — which talks to ComfyUI and takes on the order of minutes per image — on a
background thread, so the HTTP request returns immediately with the planned image
ids to poll.

Only one `run_batch` call is ever in flight (docs/superpowers/plans/
2026-09-04-generation-queue.md, Task 1): a lock-protected, bounded FIFO queue of
`QueueEntry` records (one normal generation, or one atomic A/B pair) is drained by a
single background worker. A `POST /api/generate` / `POST /api/ab` while another
generation is running no longer 409s — it enqueues (default behaviour, no opt-in
flag) and returns `queued`/`position` metadata alongside the existing response
fields. The waiting queue is bounded to `MAX_QUEUE_DEPTH` entries (current excluded);
beyond that, admission fails with a structured Korean `429`. An identical (non-rerun)
request already current or waiting is deduplicated back to the existing entry rather
than admitted twice; `rerun=True` always forks a new batch and a new entry.

Task 2 of that same design adds `POST /api/queue/{entry_id}/cancel` (idempotent,
race-safe per-waiting-entry cancellation -- an entry that has just been promoted to
`current` is cancelled via its `cancel_event` instead of being removed from a deque it
is no longer in) and restart recovery: `GET /api/status`'s new `recoverable` list
surfaces playground batches an earlier server process planned but never started
(`status == "pending"`, every image still `planned`, not tracked by this process's
queue), and `POST /api/queue/recover/{batch_id}` admits exactly one of those through
the normal queue path -- no auto-resume on boot, never a reconstructed A/B pair, never
a batch with any `generating` row (that stays doctor's job).
"""

from __future__ import annotations

import hashlib
import io
import mimetypes
import random
import threading
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image as PILImage
from pydantic import BaseModel, ConfigDict, Field, model_validator

from skua.comfy.detailer import (
    DENOISE_MAX,
    DENOISE_MIN,
    DENOISE_STEP,
    DETAILER_STAGES,
    GUIDE_SIZE_OPTIONS,
)
from skua.comfy.http_client import RealComfyClient
from skua.config import Config
from skua.db.engine import connect
from skua.db.repo import Repo
from skua.errors import IllegalTransition, SpecError
from skua.generate.runner import plan_batch, run_batch
from skua.generate.spec import BatchSpec, canonical_json, spec_hash
from skua.logging import get_logger
from skua.playground.artist_styles import load_registry as load_artist_style_registry
from skua.playground.artists import (
    MAX_ARTISTS,
    MAX_WEIGHT,
    MIN_WEIGHT,
    delete_combo,
    load_combos,
    save_combo,
)
from skua.playground.history import (
    BATCH_NAME_PREFIX,
    DEFAULT_LIMIT,
    CursorError,
    gallery_page,
    history_entries,
    load_request,
    record_request,
)
from skua.playground.presets import find_preset, resolve_presets
from skua.playground.saved import delete_saved, load_saved, save_saved
from skua.playground.spec_builder import (
    DetailRequest,
    DetailStageRequest,
    PromptBlocks,
    Size,
    Style,
    build_batch_spec,
)
from skua.playground.tag_data import load_categories, load_favorites, save_favorites
from skua.storage.base import Storage
from skua.storage.paths import thumb_key
from skua.util import utc_now_iso

log = get_logger(__name__)

_BASE_DIR = Path(__file__).resolve().parent
_TEMPLATES_DIR = _BASE_DIR / "templates"
_STATIC_DIR = _BASE_DIR / "static"
_THUMB_SIZE = 512
_SEED_UPPER_BOUND = 2**31

# Last model this process actually ran a generation for, tracked across every
# `POST /api/generate` / `POST /api/ab` call — including between the two legs of one A/B
# request, which run sequentially on the same background thread (see `_start`). ComfyUI
# never evicts a checkpoint it has loaded on its own, so a playground session that cycles
# through several configured models over a long-running process saturates its cache (and,
# eventually, swap — see CLAUDE.md). `None` means "unknown" (fresh process, or the model of
# whatever ran before this process started), which deliberately suppresses the guard on the
# very first generation: there is nothing to free relative to yet.
#
# Process-local and module-level by design, not per-`create_app()` instance: it isn't part
# of any request/response contract, doesn't need to survive a restart (a fresh process
# starts against a ComfyUI whose cache we know nothing about anyway), and the CLI batch path
# doesn't share this module, doesn't need the guard (see generate/cli.py: one model per
# process), and is unaffected by it.
_last_model: str | None = None


class DetailerStageBody(BaseModel):
    """One detail stage as the UI sends it. Every value is optional; omitted means default.

    `guide_size` and `denoise` are validated against the same constants the UI renders its
    control from, so a hand-rolled client cannot smuggle in a value the slider could never
    produce -- the server, not the JS, owns the contract (CLAUDE.md: JS has no test harness).
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    denoise: float | None = Field(default=None, ge=DENOISE_MIN, le=DENOISE_MAX)
    guide_size: float | None = None
    wildcard: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _guide_size_is_offered(self) -> DetailerStageBody:
        if self.guide_size is not None and self.guide_size not in GUIDE_SIZE_OPTIONS:
            raise ValueError(f"guide_size must be one of {list(GUIDE_SIZE_OPTIONS)}")
        return self


class DetailBody(BaseModel):
    """Sent whenever the request wants the high-quality (hires + detailer) pipeline.

    Keyed by stage rather than by named `hand`/`face` fields so a third stage is one row in
    `comfy.detailer.DETAILER_STAGES` and zero changes here.
    """

    model_config = ConfigDict(extra="forbid")

    stages: dict[str, DetailerStageBody] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _stages_are_known(self) -> DetailBody:
        known = {stage.key for stage in DETAILER_STAGES}
        unknown = sorted(set(self.stages) - known)
        if unknown:
            raise ValueError(f"unknown detailer stage(s) {unknown}; known: {sorted(known)}")
        return self


class StyleLoraSelection(BaseModel):
    """A request's selection of at most one trained artist-style LoRA (design decision 21:
    one trained style LoRA per request; the existing `lora_strength` field still controls
    its strength, so this carries only the registry `id` to look up -- the actual filename
    is never trusted from the client, only resolved server-side against the registry
    (skua.playground.artist_styles), matching how `preset` is a name the server resolves
    rather than a client-supplied model/workflow bundle.
    """

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=100)


class GenerateBody(BaseModel):
    prompt: str | None = Field(default=None, max_length=8000)
    blocks: PromptBlocks | None = None
    negative: str | None = None
    # DEPRECATED: the UI no longer exposes a style control (it removed the radios in
    # favour of the preset dropdown, whose fallback presets already bake in one legacy
    # style each). Kept only for API back-compat with direct callers that skip presets
    # entirely; ignored whenever `preset` is given (build_batch_spec only reads it through
    # `legacy_preset(model, style)`, taken when `preset is None`).
    style: Style = "none"
    model: str | None = None
    preset: str | None = None
    lora_strength: float = Field(default=0.70, ge=0.0, le=1.0)
    seed: int | None = Field(default=None, ge=0)
    count: int = Field(default=1, ge=1, le=4)
    size: Size = "1024x1024"
    detail: DetailBody | None = None
    style_lora: StyleLoraSelection | None = None
    rerun: bool = False

    @model_validator(mode="after")
    def _needs_some_prompt(self) -> GenerateBody:
        """Either the single `prompt` box or the 3-way `blocks` — but at least one.

        `prompt` stays first-class rather than being folded into `blocks.content` so every
        existing client, test and recorded history body keeps working untouched.
        """
        has_prompt = bool(self.prompt and self.prompt.strip())
        has_blocks = self.blocks is not None and bool(self.blocks.content.strip())
        if not has_prompt and not has_blocks:
            raise ValueError("either `prompt` or `blocks.content` is required")
        return self


class FavoritesBody(BaseModel):
    tags: list[str] = Field(max_length=200)


class ArtistEntry(BaseModel):
    tag: str = Field(min_length=1, max_length=200)
    weight: float = Field(ge=MIN_WEIGHT, le=MAX_WEIGHT)


class ArtistComboBody(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    artists: list[ArtistEntry] = Field(min_length=1, max_length=MAX_ARTISTS)


class ABBody(BaseModel):
    seed: int | None = Field(default=None, ge=0)
    a: GenerateBody
    b: GenerateBody


class SavedBody(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    memo: str = Field(default="", max_length=1000)
    body: dict[str, Any]


class FavoriteBody(BaseModel):
    value: bool


def _image_to_status(image: Any) -> dict[str, Any]:
    return {
        "id": image.id,
        "seq": image.seq,
        "seed": image.seed,
        "status": image.status,
        "favorite": bool(image.favorite),
        "excluded": bool(image.excluded),
    }


def _content_stable_spec(spec: BatchSpec) -> BatchSpec:
    """Replace `build_batch_spec`'s fresh `new_batch_name()` uuid with a name derived from
    the spec's own content, so `spec_hash` idempotency (the whole reason `rerun` exists)
    actually holds for Playground.

    `spec_hash` hashes the full spec, `name` included. For the CLI that is exactly right --
    a spec file's `name:` is stable across reposts, so the same file always resolves to the
    same batch. Playground has no spec file: every `build_batch_spec` call mints a fresh
    random name, so without this, two `/api/generate` calls with byte-identical bodies would
    *never* collide on `spec_hash`, and `rerun=True` vs `rerun=False` would be indistinguishable
    (both would always create a new batch). Re-deriving the name from content restores the
    real idempotency: the same request resolves to the same batch, and `rerun=True` still
    forks a fresh one via `plan_batch`'s `#2`/`#3` renaming regardless of the starting name.
    """
    digest = hashlib.sha256(
        canonical_json(spec.model_copy(update={"name": ""})).encode("utf-8")
    ).hexdigest()[:16]
    return spec.model_copy(update={"name": f"playground-{digest}"})


_THREAD_ERROR_CHARS = 2000


def _mark_image_failed(repo: Repo, image: Any, error: str) -> None:
    """Flip one image to `gen_failed`, claiming it first if it is still `planned`.

    `TRANSITIONS` has no direct `planned -> gen_failed` edge (only `generating ->
    gen_failed`), so a still-`planned` row is claimed through `generating` first —
    mirroring `run_batch`'s own claim-then-settle shape, just without a `claim_token`
    guard: the single-generation lock means the thread that just died is the only writer
    that could have touched this batch, so there is no concurrent claimant to race.
    """
    try:
        if image.status == "planned":
            repo.transition(
                image.id, allowed_from={"planned"}, to="generating", actor="playground.error"
            )
        repo.transition(
            image.id,
            allowed_from={"generating"},
            to="gen_failed",
            actor="playground.error",
            reason="playground_thread_error",
            error=error[:_THREAD_ERROR_CHARS],
        )
    except IllegalTransition:
        pass  # already settled (or reclaimed) by something else; leave it alone


def _maybe_free_comfy_memory(client: RealComfyClient, model: str) -> None:
    """Best-effort `/free` before a run whose model differs from the last one this process
    actually ran. See `_last_model` for why this exists and why it is process-global.

    Free-then-track unconditionally: even if `client.free_memory()` itself failed (server
    down, no `/free` route — it never raises, just returns False), `_last_model` still
    advances to `model`. Retrying the same free() call on every subsequent generation until
    it happens to succeed would be strictly worse than trying once per actual switch: on a
    server that will never have `/free` (an old ComfyUI build), that would mean silently
    eating one extra HTTP round trip on every single model switch forever.
    """
    global _last_model
    if _last_model is not None and _last_model != model:
        log.info("model switch, freeing ComfyUI memory", previous=_last_model, next=model)
        client.free_memory()
    _last_model = model


def _run_generation(
    db_path: Path,
    storage: Storage,
    config: Config,
    batch_id: str,
    cancel_event: threading.Event | None = None,
) -> None:
    """Background-thread body: its own sqlite connection, its own ComfyUI client.

    Errors are logged, never raised — nothing downstream is waiting on this thread's
    return value; the poll endpoint is how the UI learns what happened, and each
    image row already carries its own `error` on failure (`run_batch`/`generate.cli`'s
    contract).

    `run_batch` itself already settles every row it claims to `generated`/`gen_failed`/
    `planned` (interrupted) on any per-row exception, so nothing extra is needed there. But
    an exception *outside* that loop — `RealComfyClient` failing to connect, `run_batch`
    raising before claiming anything — leaves every row of this batch sitting in
    `planned`/`generating` forever, and the UI poller never stops for a status it never
    sees change. On that path, mark whatever is still unsettled `gen_failed` here so the
    poller's `PENDING_STATUSES` check actually clears and the card shows a failure instead
    of spinning indefinitely.

    `cancel_event` is threaded straight through to `run_batch` (docs/superpowers/plans/
    2026-08-28-status-cancel.md's cooperative cancellation) — `None` here would just mean
    "this batch can never be cancelled", which never happens in practice since `_start`
    always supplies the active run's real event.
    """
    conn = connect(db_path)
    try:
        repo = Repo(conn)
        with RealComfyClient(config.comfy.base_url, config.comfy) as client:
            images = repo.images(batch_id=batch_id)
            if images:
                _maybe_free_comfy_memory(client, images[0].model)
            report = run_batch(repo, storage, client, batch_id, config, cancel_event=cancel_event)
        log.info(
            "playground batch finished",
            batch_id=batch_id,
            generated=report.generated,
            failed=report.failed,
        )
    except Exception as exc:
        log.exception("playground generation failed", batch_id=batch_id)
        try:
            repo = Repo(conn)
            for image in repo.images(batch_id=batch_id):
                if image.status in {"planned", "generating"}:
                    _mark_image_failed(repo, image, str(exc))
        except Exception:
            log.exception("failed to mark stalled images gen_failed", batch_id=batch_id)
    finally:
        conn.close()


MAX_QUEUE_DEPTH = 10
"""Maximum *waiting* queue entries, `current` excluded (design §4). Server-owned, not
configurable -- exposed read-only through `GET /api/status.max_queue_depth`."""


@dataclass
class QueueEntry:
    """One admitted unit of playground work: one `/api/generate` batch (`kind="generate"`,
    one `batch_ids` element), or one atomic A/B pair (`kind="ab"`, two ordered
    `batch_ids`, run sequentially and never interleaved with any other entry).

    `id` doubles as the API-facing `entry_id`. The first batch id is already a stable,
    unique identifier, so no separate id generator is needed (design: "first batch ID
    is sufficient").

    `cancel_event` is created at admission time (`generate`/`ab_compare`), not when the
    entry is promoted to `current` -- so `POST /api/cancel` and (Task 2's) per-entry
    queued-cancel always set the *same* object this entry's legs will eventually check,
    regardless of whether it has started running yet.
    """

    id: str
    batch_ids: list[str]
    enqueued_at: str
    cancel_event: threading.Event
    kind: Literal["generate", "ab"]


@dataclass
class QueueState:
    """Process-local FIFO of playground generation work, protected end-to-end by the
    surrounding `lock` (docs/superpowers/plans/2026-09-04-generation-queue.md §1-2).

    `current` is the *only* authority on whether a generation is running right now --
    deliberately not derived from `worker.is_alive()` (design decision "status_running_
    depends_on_current_entry_not_idle_worker_liveness"): the worker thread is an
    implementation detail that starts, drains, and exits per non-empty queue "epoch";
    `current`/`waiting` describe queue membership and order, which is what `GET
    /api/status` and admission need to reason about.

    `started_at`/`current_leg_index` describe `current` specifically (mirroring the
    old `ActiveRun` fields) and are meaningless while `current is None`.
    """

    current: QueueEntry | None = None
    waiting: deque[QueueEntry] = field(default_factory=deque)
    worker: threading.Thread | None = None
    started_at: str | None = None
    current_leg_index: int = 0


def _fail_entry(db_path: Path, entry: QueueEntry, exc: BaseException) -> None:
    """Backstop for the drain worker: something raised out of `_run_entry_legs` that
    was not one of `run_batch`'s own per-row settlements -- e.g. a DB error inside
    `_cancel_unstarted_leg` (`repo.cancel_settle`/`set_batch_status`) rather than the
    ComfyUI-facing code `_run_generation` already guards. Whatever the source, this
    entry's legs must not be left silently spinning forever in `planned`/`generating`.

    Mirrors `_run_generation`'s own outer-exception handling (same convention: mark
    whatever is still unsettled `gen_failed`, own connection, log and swallow -- never
    raise out of here, since the caller (`_worker_body`) must still reach its
    `current`/`worker` cleanup no matter what this does).

    `connect()` itself must be inside the `try` too, not just the code that uses its
    result -- a `connect()` that raises (e.g. the DB file briefly unavailable) would
    otherwise propagate straight out of this "never raise" backstop and back into
    `_worker_body`, skipping its `current`/`worker` cleanup and permanently wedging
    the queue in "생성 중" (the exact class of stuck-queue bug dcfe6ec fixed for the
    non-backstop path).
    """
    conn = None
    try:
        conn = connect(db_path, check_same_thread=False)
        repo = Repo(conn)
        for batch_id in entry.batch_ids:
            for image in repo.images(batch_id=batch_id):
                if image.status in {"planned", "generating"}:
                    _mark_image_failed(repo, image, str(exc))
    except Exception:
        log.exception("failed to settle failed queue entry's stalled images", entry_id=entry.id)
    finally:
        if conn is not None:
            conn.close()


def create_app(
    db_path: Path,
    storage: Storage,
    config: Config,
    detail_available: bool = True,
    detail_unavailable_reason: str | None = None,
) -> FastAPI:
    app = FastAPI(title="Skua Playground")
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.exception_handler(RequestValidationError)
    async def _validation_error_readable(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """pydantic 422의 detail은 배열이라 프론트 토스트가 아무것도 못 그린다 — 사용자에게는
        "버튼 무응답"으로 보인다(2026-09-04 실사고). 첫 에러를 한국어 한 줄로 요약해 기존
        {detail:{message}} 계약으로 돌려주고, 원본 에러와 요청 본문은 서버 로그에 남긴다."""
        errors = exc.errors()
        first = errors[0] if errors else {}
        loc = ".".join(str(part) for part in first.get("loc", []) if part != "body")
        msg = first.get("msg", "잘못된 요청입니다")
        log.warning(
            "request validation failed",
            path=str(request.url.path),
            errors=errors,
            body=exc.body,
        )
        return JSONResponse(
            status_code=422,
            content={
                "detail": {
                    "code": "validation_error",
                    "message": f"요청이 거부되었습니다: {loc + ': ' if loc else ''}{msg}",
                }
            },
        )

    templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))
    # 정적 자산 캐시 버스터: JS/CSS 파일 mtime 최대값을 쿼리 파라미터로 붙여, 서버가
    # 새 코드로 재시작될 때마다 브라우저가 강제 새로고침 없이도 새 자산을 받게 한다
    # (구버전 JS 캐시로 "버튼 무응답"처럼 보이는 사고 방지 — 2026-09-04).
    asset_version = str(
        int(
            max(
                (_STATIC_DIR / name).stat().st_mtime for name in ("playground.js", "playground.css")
            )
        )
    )

    lock = threading.Lock()
    queue_state = QueueState()
    # Introspection/test hook, mirrors `app.state.last_thread` below -- not part of any
    # HTTP contract.
    app.state.queue_state = queue_state

    def get_repo() -> Iterator[Repo]:
        # `check_same_thread=False`: Starlette runs a sync-generator `Depends` via
        # `contextmanager_in_threadpool`, which dispatches this generator's pre-`yield`
        # half (`connect()`) and its post-`yield` `finally` half (`conn.close()`) as two
        # independent `run_in_threadpool` calls -- anyio's worker pool does not promise
        # those land on the same OS thread. Without this, `conn.close()` can raise
        # `sqlite3.ProgrammingError: SQLite objects created in a thread can only be used
        # in that same thread` on an ordinary request (see the 2026-08-28 outage log and
        # skua/db/engine.py's `connect` docstring). The connection is still only ever
        # used serially within one request, never concurrently, so this is safe per
        # `connect`'s own contract.
        conn = connect(db_path, check_same_thread=False)
        try:
            yield Repo(conn)
        finally:
            conn.close()

    def _resolve_spec(repo: Repo, body: GenerateBody) -> tuple[BatchSpec, Any | None, bool]:
        """Validate `body` and build its content-stable spec. Caller holds `lock`. Never
        writes to the DB -- `repo.get_batch_by_hash` is a read.

        Returns `(spec, existing, fork_cancelled)`. `existing` is the batch `plan_batch`
        would idempotently resolve `spec` to right now (`None` when `body.rerun` is True,
        since a rerun always forks and so never looks itself up by hash). `fork_cancelled`
        mirrors the original `_plan_one`'s cancelled-batch-must-fork guard: resolving back
        to an all-cancelled batch would find zero claimable rows and silently relabel it
        completed (task sc-2 finding) instead of generating anything new.
        """
        if body.detail is not None and not detail_available:
            raise HTTPException(
                status_code=422,
                detail=detail_unavailable_reason or "디테일 보정을 사용할 수 없습니다",
            )

        preset = None
        if body.preset is not None:
            try:
                preset = find_preset(config.playground, body.preset)
            except KeyError:
                raise HTTPException(
                    status_code=422, detail=f"unknown preset {body.preset!r}"
                ) from None

        model = preset.model if preset is not None else (body.model or config.playground.models[0])
        if model not in config.playground.models:
            raise HTTPException(
                status_code=422, detail=f"unknown model {model!r}; not in config.playground.models"
            )

        selected_lora_name: str | None = None
        if body.style_lora is not None:
            registry = load_artist_style_registry(config)
            entry = next((s for s in registry if s.id == body.style_lora.id), None)
            if entry is None:
                raise HTTPException(
                    status_code=422, detail=f"unknown style_lora id {body.style_lora.id!r}"
                )
            if entry.lora_name is None:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"style_lora {entry.id!r} has no trained LoRA (native-tag-only artist"
                        " or its LoRA file is not installed)"
                    ),
                )
            selected_lora_name = entry.lora_name

        try:
            spec = build_batch_spec(
                prompt=(body.prompt or "").strip(),
                negative=body.negative,
                style=body.style,
                model=model,
                lora_strength=body.lora_strength,
                seed=body.seed,
                count=body.count,
                size=body.size,
                config=config.playground,
                preset=preset,
                blocks=body.blocks,
                lora_name=selected_lora_name,
                detail=(
                    None
                    if body.detail is None
                    else DetailRequest(
                        stages={
                            key: DetailStageRequest(**stage.model_dump())
                            for key, stage in body.detail.stages.items()
                        }
                    )
                ),
            )
        except SpecError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        spec = _content_stable_spec(spec)

        existing = None
        fork_cancelled = False
        if not body.rerun:
            existing = repo.get_batch_by_hash(spec_hash(spec))
            if existing is not None:
                existing_images = repo.images(batch_id=existing.id)
                fork_cancelled = any(img.status == "cancelled" for img in existing_images)

        return spec, existing, fork_cancelled

    @dataclass
    class _Classification:
        spec: BatchSpec
        existing: Any | None
        fork_cancelled: bool
        reused: bool
        tracked_entry: QueueEntry | None
        tracked_where: str  # "current" | "waiting" | ""

    def _classify(repo: Repo, body: GenerateBody) -> _Classification:
        """Caller holds `lock`. Determines, without writing anything, which of the design's
        §3 "Deduplication" buckets `body` falls into:

        - `reused`: an existing, already fully-generated batch -- no queue entry needed.
        - `tracked_entry`: the resolved batch is already `current` or `waiting` in *this*
          process's queue -- return the existing entry/position instead of admitting a
          second one for the same content.
        - neither: a new queue entry is needed (a genuinely new/forked batch, or an
          existing DB-pending batch this process's queue does not yet know about, e.g.
          after a restart -- design's "implicit recovery").
        """
        spec, existing, fork_cancelled = _resolve_spec(repo, body)
        reused = False
        tracked_entry: QueueEntry | None = None
        tracked_where = ""
        if existing is not None:
            existing_images = repo.images(batch_id=existing.id)
            reused = bool(existing_images) and all(
                img.status == "generated" for img in existing_images
            )
            if not reused and not fork_cancelled:
                tracked_entry, tracked_where = _find_entry_for_batch(existing.id)
        return _Classification(spec, existing, fork_cancelled, reused, tracked_entry, tracked_where)

    def _find_entry_for_batch(batch_id: str) -> tuple[QueueEntry | None, str]:
        """Caller holds `lock`. Returns `(entry, "current"|"waiting")`, or `(None, "")`."""
        current = queue_state.current
        if current is not None and batch_id in current.batch_ids:
            return current, "current"
        for entry in queue_state.waiting:
            if batch_id in entry.batch_ids:
                return entry, "waiting"
        return None, ""

    def _position_of(entry: QueueEntry, where: str) -> int:
        """Caller holds `lock`. Positions are recomputed on demand, never stored on the
        entry itself -- they shift whenever an earlier entry completes or is cancelled."""
        if where == "current":
            return 0
        for index, candidate in enumerate(queue_state.waiting):
            if candidate is entry:
                return index + 1
        return 0

    def _check_capacity() -> None:
        """Caller holds `lock`. Ten waiting entries max, `current` excluded (design §4).
        Called before committing a genuinely new admission (`plan_batch`/`record_request`
        for a new or forked batch), so a full queue never leaves a stray planned batch or
        history sidecar behind (design §3, "Admission logic should avoid creating a new
        pending batch only to discover the queue is full")."""
        if len(queue_state.waiting) >= MAX_QUEUE_DEPTH:
            raise HTTPException(
                status_code=429,
                detail={
                    "code": "generation_queue_full",
                    "message": "생성 대기열이 가득 찼습니다. 잠시 후 다시 시도해 주세요.",
                    "max_depth": MAX_QUEUE_DEPTH,
                    "queued_count": len(queue_state.waiting),
                },
            )

    def _ensure_worker() -> None:
        """Caller holds `lock`. Starts the one drain worker iff none is currently alive.
        Idempotent, so every `_admit_entry` branch can call it unconditionally -- "one
        drain worker per non-empty queue epoch" (design §2): the worker exits once the
        queue empties, and the next admission simply starts a fresh one.
        """
        worker = queue_state.worker
        if worker is not None and worker.is_alive():
            return
        thread = threading.Thread(target=_worker_body, name="playground-queue-worker", daemon=True)
        queue_state.worker = thread
        thread.start()
        app.state.last_thread = thread

    def _admit_entry(entry: QueueEntry) -> tuple[bool, int]:
        """Caller holds `lock`. Promotes `entry` straight to `current` if the queue is
        idle, else appends it to the waiting deque. Returns `(queued, position)` for the
        HTTP response -- `(False, 0)` for immediate promotion, `(True, position)`
        otherwise (design §3: "queued:false, position:0" / "queued:true, position:1").
        """
        if queue_state.current is None:
            queue_state.current = entry
            queue_state.started_at = utc_now_iso()
            queue_state.current_leg_index = 1
            _ensure_worker()
            return False, 0
        queue_state.waiting.append(entry)
        _ensure_worker()
        return True, len(queue_state.waiting)

    def _worker_body() -> None:
        """Drains the queue: runs `current`'s legs, then -- under `lock` -- either
        promotes the next waiting entry to `current` and loops, or clears `current`/
        `worker` and exits.

        Combining "finish current" and "promote-next-or-exit" into one lock hold is what
        keeps a concurrent `_admit_entry` from ever stranding an entry: whichever
        thread's critical section runs second necessarily observes the other's already
        up-to-date `current`/`waiting`/`worker` state, so an enqueue can never land in
        `waiting` right as this worker decides "empty, I'm exiting" and vice versa.
        """
        while True:
            entry = queue_state.current
            assert entry is not None  # set by our starter before this thread was spawned
            try:
                _run_entry_legs(entry)
            except Exception as exc:
                # `_run_entry_legs`/`_run_generation` are not supposed to raise (both
                # already catch their own per-batch failures), but if something outside
                # that -- e.g. a DB error inside `_cancel_unstarted_leg` -- escapes
                # anyway, it must never skip the `current`/`worker` cleanup below: doing
                # so would strand `current` non-None forever, lying about `running` and
                # causing the next admission's fresh worker to re-execute this same
                # stale entry ahead of the newly enqueued one.
                log.exception("playground queue entry failed", entry_id=entry.id)
                _fail_entry(db_path, entry, exc)
            with lock:
                if queue_state.waiting:
                    queue_state.current = queue_state.waiting.popleft()
                    queue_state.started_at = utc_now_iso()
                    queue_state.current_leg_index = 1
                    continue
                queue_state.current = None
                queue_state.worker = None
                return

    def _run_entry_legs(entry: QueueEntry) -> None:
        """Run `entry`'s ordered `batch_ids` sequentially, exactly like the old `_start`'s
        `_body`. `current_leg_index` advances at the top of each loop iteration, under
        `lock`, so a concurrent `GET /api/status` never observes a leg index that doesn't
        correspond to a batch actually being worked on right now.

        A cancel that lands between two A/B legs stops the run before the not-yet-started
        leg's `run_batch` ever begins -- its still-`planned` rows are swept to `cancelled`
        and the leg's own batch is marked `cancelled` too (docs/superpowers/plans/
        2026-08-28-status-cancel.md §2's "stops before un-started legs").
        """
        for index, batch_id in enumerate(entry.batch_ids):
            with lock:
                queue_state.current_leg_index = index + 1
            if entry.cancel_event.is_set():
                _cancel_unstarted_leg(batch_id)
                continue
            _run_generation(db_path, storage, config, batch_id, cancel_event=entry.cancel_event)

    def _cancel_unstarted_leg(batch_id: str) -> None:
        """Cancel a batch that was planned but whose `run_batch` never started -- an A/B
        leg skipped because cancellation was requested during (or before) an earlier
        leg. Own sqlite connection: this runs on the background thread, same as
        `_run_generation`, never on a request thread's connection.

        Same broad-catch discipline as `_run_generation`: a DB error here (lock
        contention, IO) must not escape onto the drain worker -- `_worker_body`'s
        `current`/`worker` cleanup has to run regardless of whether this leg actually
        settled cleanly. `_fail_entry` is the backstop if it ever does escape anyway,
        but this should not rely on that -- log and swallow here, same as
        `_run_generation` never raising out of its own body.
        """
        conn = connect(db_path, check_same_thread=False)
        try:
            repo = Repo(conn)
            for image in repo.images(batch_id=batch_id, status="planned"):
                try:
                    repo.cancel_settle(image.id, "planned")
                except IllegalTransition:
                    log.warning(
                        "lost race cancelling unstarted leg's planned row",
                        image_id=image.id,
                        batch_id=batch_id,
                    )
            repo.set_batch_status(batch_id, "cancelled")
        except Exception:
            log.exception("failed to cancel unstarted leg", batch_id=batch_id)
        finally:
            conn.close()

    def _tracked_batch_ids() -> set[str]:
        """Caller holds `lock`. Every batch id this process's queue currently knows
        about -- `current` plus every `waiting` entry -- used to exclude those from
        the restart-recovery listing (design §1: a batch this process is already
        running or has queued is never "recoverable", it is just queue membership).
        """
        ids: set[str] = set()
        if queue_state.current is not None:
            ids.update(queue_state.current.batch_ids)
        for entry in queue_state.waiting:
            ids.update(entry.batch_ids)
        return ids

    def _recoverable_payload(repo: Repo, tracked_batch_ids: set[str]) -> list[dict[str, Any]]:
        """Playground batches interrupted by a server restart before ever starting
        (docs/superpowers/plans/2026-09-04-generation-queue.md §1 "Restart policy",
        decision 2): no auto-resume, but these are exactly the batches eligible for
        one-click `POST /api/queue/recover/{batch_id}`.

        Eligible means, all at once: a playground batch (`playground-` name prefix),
        `status == "pending"` (never started, never cancelled/completed), every one
        of its images still `planned` (never `generating` -- doctor's job, never a
        terminal status), it has a recorded request sidecar (recovery reposts that
        body through normal admission, so a batch without one can never actually be
        recovered), and it is not already tracked by *this* process's queue --
        `tracked_batch_ids` is a snapshot taken under `lock` by the caller, not
        recomputed here, so this DB-only scan can run after `lock` is released
        (design: keep lock hold time short; GET stays read-only either way).
        """
        out: list[dict[str, Any]] = []
        for batch in repo.batches(name_prefix=BATCH_NAME_PREFIX, status="pending"):
            if batch.id in tracked_batch_ids:
                continue
            images = repo.images(batch_id=batch.id)
            if not images or any(img.status != "planned" for img in images):
                continue
            if load_request(config, batch.id) is None:
                continue
            out.append(
                {
                    "batch_id": batch.id,
                    "name": batch.name,
                    "created_at": batch.created_at,
                    "images": [_image_to_status(img) for img in images],
                }
            )
        return out

    def _batches_payload(repo: Repo, batch_ids: list[str]) -> list[dict[str, Any]]:
        """Same batch/image status shape used for both `status.batches` (current entry)
        and each `status.queue[].batches` (a waiting entry) -- one canonical shape."""
        out: list[dict[str, Any]] = []
        for batch_id in batch_ids:
            batch = repo.get_batch(batch_id)
            if batch is None:
                continue
            out.append(
                {
                    "id": batch.id,
                    "name": batch.name,
                    "status": batch.status,
                    "images": [_image_to_status(img) for img in repo.images(batch_id=batch.id)],
                }
            )
        return out

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/")
    def playground_shell(request: Request) -> Response:
        return templates.TemplateResponse(
            request, "playground.html", {"asset_version": asset_version}
        )

    @app.get("/api/config")
    def api_config() -> dict[str, Any]:
        return {
            "models": config.playground.models,
            "presets": [p.model_dump(mode="json") for p in resolve_presets(config.playground)],
            "artist_styles": [
                {
                    "id": s.id,
                    "label": s.label,
                    "prompt_tag": s.prompt_tag,
                    "lora_name": s.lora_name,
                    "default_strength": s.default_strength,
                    "trained": s.lora_name is not None,
                }
                for s in load_artist_style_registry(config)
            ],
            "detail": {
                "available": detail_available,
                "unavailable_reason": detail_unavailable_reason,
                "denoise": {"min": DENOISE_MIN, "max": DENOISE_MAX, "step": DENOISE_STEP},
                "stages": [
                    {
                        "key": stage.key,
                        "label": stage.label,
                        "tooltip": stage.tooltip,
                        "detector": config.playground.detail.detectors.get(stage.key),
                        "default_denoise": stage.default_denoise,
                        "default_guide_size": stage.default_guide_size,
                        "default_wildcard": stage.default_wildcard,
                        "guide_size_options": list(GUIDE_SIZE_OPTIONS),
                    }
                    for stage in DETAILER_STAGES
                ],
            },
        }

    @app.get("/api/tags")
    def api_tags() -> dict[str, Any]:
        return {
            "categories": [
                {"id": c.id, "label": c.label, "tags": c.tags} for c in load_categories(config)
            ],
            "favorites": load_favorites(config),
        }

    @app.post("/api/tags/favorites")
    def api_save_favorites(body: FavoritesBody) -> dict[str, Any]:
        return {"favorites": save_favorites(config, body.tags)}

    def _combos_payload() -> dict[str, Any]:
        return {"combos": [{"name": c.name, "artists": c.artists} for c in load_combos(config)]}

    @app.get("/api/artist-combos")
    def api_list_combos() -> dict[str, Any]:
        return _combos_payload()

    @app.post("/api/artist-combos")
    def api_save_combo(body: ArtistComboBody) -> dict[str, Any]:
        save_combo(config, body.name, [a.model_dump() for a in body.artists])
        return _combos_payload()

    @app.delete("/api/artist-combos/{name}")
    def api_delete_combo(name: str) -> dict[str, Any]:
        delete_combo(config, name)
        return _combos_payload()

    @app.post("/api/generate")
    def generate(body: GenerateBody, repo: Repo = Depends(get_repo)) -> dict[str, Any]:
        """Plans (or resolves) one batch and admits it to the queue. Never 409s while busy
        any more (docs/superpowers/plans/2026-09-04-generation-queue.md): a request while
        another entry is current or waiting enqueues by default and reports `queued`/
        `position` instead. `entry_id`/`queued`/`position`/`deduplicated` are added
        alongside every existing response field, which keep their exact prior shape and
        meaning.
        """
        with lock:
            c = _classify(repo, body)

            if c.reused or c.tracked_entry is not None:
                # Both branches below only ever resolve `plan_batch` back to an existing
                # row (idempotent, no write) -- `record_request` still records a fresh
                # history sidecar for *this* submission either way, matching the
                # pre-queue contract that every accepted request gets recorded.
                batch = plan_batch(repo, c.spec, config, new_batch=False)
                record_request(config, batch.id, body.model_dump(mode="json"))
                image_ids = [img.id for img in repo.images(batch_id=batch.id)]
                if c.reused:
                    return {
                        "batch_id": batch.id,
                        "image_ids": image_ids,
                        "prompt": body.prompt,
                        "reused": True,
                        "entry_id": None,
                        "queued": False,
                        "position": None,
                        "deduplicated": False,
                    }
                assert c.tracked_entry is not None  # for mypy: implied by the outer `or`
                return {
                    "batch_id": batch.id,
                    "image_ids": image_ids,
                    "prompt": body.prompt,
                    "reused": False,
                    "entry_id": c.tracked_entry.id,
                    "queued": c.tracked_where == "waiting",
                    "position": _position_of(c.tracked_entry, c.tracked_where),
                    "deduplicated": True,
                }

            _check_capacity()
            batch = plan_batch(repo, c.spec, config, new_batch=body.rerun or c.fork_cancelled)
            record_request(config, batch.id, body.model_dump(mode="json"))
            image_ids = [img.id for img in repo.images(batch_id=batch.id)]
            entry = QueueEntry(
                id=batch.id,
                batch_ids=[batch.id],
                enqueued_at=utc_now_iso(),
                cancel_event=threading.Event(),
                kind="generate",
            )
            queued, position = _admit_entry(entry)
        return {
            "batch_id": batch.id,
            "image_ids": image_ids,
            "prompt": body.prompt,
            "reused": False,
            "entry_id": entry.id,
            "queued": queued,
            "position": position,
            "deduplicated": False,
        }

    @app.post("/api/ab")
    def ab_compare(body: ABBody, repo: Repo = Depends(get_repo)) -> dict[str, Any]:
        """Two combos, one seed, side by side -- one atomic queue entry with both ordered
        `batch_ids`, so no unrelated entry can ever run between the two legs (design §2/
        §4). B always forks (`rerun=True`, same as before the queue existed) so an entry
        is always admitted for an accepted A/B request; A resolves the same way a plain
        `/api/generate` batch would (`plan_batch`'s own idempotency, not a fresh dedup
        lookup -- design §3 explicitly rejects deduplicating one A/B side independently).

        Unlike `/api/generate`, though, A is never *tracked-entry-deduplicated* onto an
        entry already `current`/`waiting`: doing so would embed one batch id in two
        `QueueEntry`s at once (this new AB entry, plus whatever already tracks A),
        breaking the one-entry-per-batch invariant `_find_entry_for_batch` relies on. B
        is always a fresh fork, so only A can collide -- when it does, the whole AB
        submission is rejected with a structured `422` rather than silently corrupting
        queue state; the caller can retry once A's existing entry has drained.
        """
        seed = body.seed if body.seed is not None else random.randrange(_SEED_UPPER_BOUND)
        body_a = body.a.model_copy(update={"seed": seed})
        body_b = body.b.model_copy(update={"seed": seed, "rerun": True})
        with lock:
            spec_a, existing_a, fork_cancelled_a = _resolve_spec(repo, body_a)
            spec_b, _existing_b, _fork_cancelled_b = _resolve_spec(repo, body_b)

            reused_a = False
            if existing_a is not None:
                existing_images_a = repo.images(batch_id=existing_a.id)
                reused_a = bool(existing_images_a) and all(
                    img.status == "generated" for img in existing_images_a
                )

            tracked_entry_a: QueueEntry | None = None
            tracked_where_a = ""
            if existing_a is not None and not reused_a:
                tracked_entry_a, tracked_where_a = _find_entry_for_batch(existing_a.id)
            if tracked_entry_a is not None:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "code": "ab_side_a_already_tracked",
                        "message": (
                            "A쪽과 동일한 요청이 이미 대기열에 있습니다. "
                            "해당 작업이 끝난 뒤 다시 시도해 주세요."
                        ),
                        "entry_id": tracked_entry_a.id,
                        "queued": tracked_where_a == "waiting",
                        "position": _position_of(tracked_entry_a, tracked_where_a),
                    },
                )

            # B's `rerun=True` means `_resolve_spec` never looks it up by hash, so it is
            # never `reused` -- an entry is therefore always needed, and it is safe to
            # capacity-check before committing either side's plan.
            _check_capacity()

            batch_a = plan_batch(repo, spec_a, config, new_batch=fork_cancelled_a)
            record_request(config, batch_a.id, body_a.model_dump(mode="json"))
            batch_b = plan_batch(repo, spec_b, config, new_batch=True)
            record_request(config, batch_b.id, body_b.model_dump(mode="json"))

            payload: dict[str, Any] = {
                "seed": seed,
                "a": {
                    "batch_id": batch_a.id,
                    "image_ids": [i.id for i in repo.images(batch_id=batch_a.id)],
                },
                "b": {
                    "batch_id": batch_b.id,
                    "image_ids": [i.id for i in repo.images(batch_id=batch_b.id)],
                },
            }
            to_run = [
                bid for bid, reused in ((batch_a.id, reused_a), (batch_b.id, False)) if not reused
            ]
            entry_id: str | None = None
            queued = False
            position: int | None = None
            if to_run:
                entry = QueueEntry(
                    id=to_run[0],
                    batch_ids=to_run,
                    enqueued_at=utc_now_iso(),
                    cancel_event=threading.Event(),
                    kind="ab",
                )
                queued, position = _admit_entry(entry)
                entry_id = entry.id
            payload.update(
                {
                    "entry_id": entry_id,
                    "queued": queued,
                    "position": position,
                    "deduplicated": False,
                }
            )
        return payload

    @app.get("/api/status")
    def api_status(repo: Repo = Depends(get_repo)) -> dict[str, Any]:
        """Run/queue visibility for boot-time reconnect -- `playground.js`'s
        `bootResults()` calls this and rebuilds run sections + queue cards via
        `restoreRunsFromStatus()` (docs/superpowers/plans/2026-09-04-generation-queue.md
        §5's "boot 시 대기 카드도 복원"). The old 409 toast's "진행 상황 보기" action is
        gone along with the busy 409 itself (same design doc, decision 5) -- this is
        now `restoreRunsFromStatus()`'s only caller.

        `running` reflects `current is not None` -- deliberately *not* the drain worker's
        thread liveness (design decision "status_running_depends_on_current_entry_not_
        idle_worker_liveness"): the worker is an implementation detail that starts and
        exits per queue epoch, while `current` is the actual authority on "is a
        generation this process admitted running right now". `batches` still describes
        only the current entry (unchanged shape/meaning for existing clients); `queue`
        is new and lists only the waiting entries, FIFO, with live 1-based positions.
        This GET never mutates DB state either way -- see the design doc's "GET 요청에서
        오래된 DB 상태를 자동 변경하지 않는다".
        """
        with lock:
            current = queue_state.current
            running = current is not None
            batch_ids: list[str] = []
            started_at: str | None = None
            current_leg_index: int | None = None
            cancel_requested = False
            if current is not None:
                # Snapshot process-local state under the lock, then release it before
                # doing DB reads -- the design doc calls out keeping lock hold time short.
                batch_ids = list(current.batch_ids)
                started_at = queue_state.started_at
                current_leg_index = queue_state.current_leg_index
                cancel_requested = current.cancel_event.is_set()
            waiting_snapshot = [
                (index + 1, entry) for index, entry in enumerate(queue_state.waiting)
            ]
            queued_count = len(queue_state.waiting)
            tracked_batch_ids = _tracked_batch_ids()

        # DB-only from here on -- lock already released (design: keep lock hold time
        # short). `recoverable` is additive and independent of `running`/`queue`: a
        # restart-orphaned batch can sit alongside current/queued work.
        recoverable = _recoverable_payload(repo, tracked_batch_ids)

        if not running:
            return {
                "running": False,
                "cancel_requested": False,
                "started_at": None,
                "current_leg_index": None,
                "leg_count": 0,
                "batches": [],
                "queue": [],
                "queued_count": queued_count,
                "max_queue_depth": MAX_QUEUE_DEPTH,
                "recoverable": recoverable,
            }

        return {
            "running": True,
            "cancel_requested": cancel_requested,
            "started_at": started_at,
            "current_leg_index": current_leg_index,
            "leg_count": len(batch_ids),
            "batches": _batches_payload(repo, batch_ids),
            "queue": [
                {
                    "entry_id": entry.id,
                    "position": position,
                    "enqueued_at": entry.enqueued_at,
                    "kind": entry.kind,
                    "batch_ids": list(entry.batch_ids),
                    "batches": _batches_payload(repo, entry.batch_ids),
                }
                for position, entry in waiting_snapshot
            ],
            "queued_count": queued_count,
            "max_queue_depth": MAX_QUEUE_DEPTH,
            "recoverable": recoverable,
        }

    @app.post("/api/cancel")
    def api_cancel() -> dict[str, Any]:
        """Cooperative cancellation of the *current* entry (docs/superpowers/plans/
        2026-08-28-status-cancel.md §2; per-waiting-entry cancellation is Task 2's `POST
        /api/queue/{entry_id}/cancel`). No request body. Idempotent and always `200`,
        running or not: a repeated click, a late network retry, or a request racing the
        run's own natural completion are all legitimate, not errors -- there is simply
        nothing left to cancel once the entry has settled, and setting an already-set
        `threading.Event` again is a harmless no-op.

        For an A/B entry this cancels the *whole* current entry, not merely its current
        leg: `_run_entry_legs` checks the same `cancel_event` at the top of every
        not-yet-started leg and skips straight to sweeping it cancelled.

        Only *sets* the event and returns immediately -- it does not wait for the worker
        to actually notice and settle. The worker exits its current `wait()` tick and
        settles affected rows shortly after (within roughly one `poll_interval_s`); the
        client keeps polling `GET /api/status` / `GET /api/batch/{id}` to observe that
        happening, exactly as it already does for ordinary progress.
        """
        with lock:
            current = queue_state.current
            if current is None:
                return {
                    "ok": True,
                    "cancel_requested": False,
                    "running": False,
                    "message": "취소할 생성 작업이 없습니다.",
                }
            current.cancel_event.set()
        return {
            "ok": True,
            "cancel_requested": True,
            "running": True,
            "message": "생성 취소를 요청했습니다.",
        }

    @app.post("/api/queue/{entry_id}/cancel")
    def api_queue_cancel_entry(entry_id: str) -> dict[str, Any]:
        """Cancel one specific *waiting* entry (docs/superpowers/plans/
        2026-09-04-generation-queue.md §2/§3, decisions 6-7). `POST /api/cancel`
        above always targets whatever is `current`; this targets a specific
        `entry_id` regardless of position, and is the only way to cancel a queued
        entry without cancelling everything ahead of it.

        Three cases, all `200`, idempotent and race-safe (decision 7 explicitly
        rejects a conflict/409 "merely because position changed"):

        - `entry_id` is `current`: this entry has already been promoted (or was
          promoted at admission and never left `current`) -- there is nothing to
          remove from a deque, so this sets its `cancel_event` exactly like `POST
          /api/cancel` does, and says so via `promoted: true`. A concurrent click
          racing the worker's own promotion (waiting -> current, between this
          request reading `queue_state.waiting` and finding nothing) is exactly
          why this check runs *before* the waiting-deque search below, both inside
          the same `lock` hold -- there is no window where the entry is neither.
        - `entry_id` is in `waiting`: removed from the deque under `lock`, then
          every one of its batches' still-`planned` rows settled to `cancelled`
          via `_cancel_unstarted_leg` (the exact same settlement `_run_entry_legs`
          uses for a not-yet-started A/B leg -- an admitted-but-never-started entry
          is never in any other state than "every row planned", so this is always
          safe and total for it). One `_cancel_unstarted_leg` call per batch id
          covers the A/B case (two ordered `batch_ids`) atomically under the same
          lock hold.
        - Neither (already cancelled by an earlier call to this same endpoint, or
          `entry_id` was never valid): a no-op, `cancelled: false` -- matching
          decision 7's idempotency requirement verbatim.
        """
        with lock:
            current = queue_state.current
            if current is not None and current.id == entry_id:
                current.cancel_event.set()
                return {
                    "ok": True,
                    "entry_id": entry_id,
                    "cancelled": True,
                    "promoted": True,
                    "message": "이미 진행 중인 작업이라 생성 취소로 처리했습니다.",
                }

            target: QueueEntry | None = None
            for candidate in queue_state.waiting:
                if candidate.id == entry_id:
                    target = candidate
                    break
            if target is None:
                return {
                    "ok": True,
                    "entry_id": entry_id,
                    "cancelled": False,
                    "promoted": False,
                    "message": "이미 취소되었거나 대기열에 없는 작업입니다.",
                }

            queue_state.waiting.remove(target)
            for batch_id in target.batch_ids:
                _cancel_unstarted_leg(batch_id)

        return {
            "ok": True,
            "entry_id": entry_id,
            "cancelled": True,
            "promoted": False,
            "message": "대기 중인 작업을 취소했습니다.",
        }

    @app.post("/api/queue/recover/{batch_id}")
    def api_queue_recover(batch_id: str, repo: Repo = Depends(get_repo)) -> dict[str, Any]:
        """One-click restart recovery for a playground batch a prior server process
        admitted/planned but never started running before the process exited
        (design §1 "Restart policy", decision 2): no automatic resume, only this
        explicit per-batch opt-in. Admits the *existing* batch through the normal
        queue path (bounded by `_check_capacity`, deduplicated by
        `_find_entry_for_batch` exactly like any other admission) -- it never plans
        a new batch, never forks, and never tries to reconstruct an A/B pair (the
        recovered entry is always `kind="generate"` with one batch id, even if the
        original request was one side of an A/B -- current persistence cannot
        prove the other side's identity after a restart, so it is deliberately not
        attempted here).

        Eligibility mirrors `_recoverable_payload`'s listing exactly, re-checked
        here rather than trusted from that earlier GET (the DB may have changed
        since, e.g. doctor already reclaimed a stalled row, or another recover
        call already admitted it): playground name prefix, a recorded request
        sidecar, `status == "pending"`, and every image still `planned`. A batch
        with any `generating` (or terminal) row is never eligible -- that is
        doctor/reconciliation's job, not this endpoint's (design: "A batch with
        any generating row is not eligible for this recovery endpoint").
        """
        with lock:
            batch = repo.get_batch(batch_id)
            if batch is None:
                raise HTTPException(status_code=404, detail="batch not found")
            if not batch.name.startswith(BATCH_NAME_PREFIX):
                raise HTTPException(
                    status_code=422,
                    detail={
                        "code": "recover_not_playground_batch",
                        "message": "플레이그라운드에서 만든 배치가 아닙니다.",
                    },
                )
            if load_request(config, batch_id) is None:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "code": "recover_missing_request",
                        "message": "복구할 수 있는 요청 기록이 없습니다.",
                    },
                )
            if batch.status != "pending":
                raise HTTPException(
                    status_code=422,
                    detail={
                        "code": "recover_not_pending",
                        "message": "이미 진행 중이거나 완료/취소된 배치입니다.",
                    },
                )
            images = repo.images(batch_id=batch_id)
            if not images or any(img.status != "planned" for img in images):
                raise HTTPException(
                    status_code=422,
                    detail={
                        "code": "recover_not_all_planned",
                        "message": "일부 이미지가 이미 생성 중이거나 완료된 배치입니다.",
                    },
                )

            tracked_entry, tracked_where = _find_entry_for_batch(batch_id)
            if tracked_entry is not None:
                return {
                    "batch_id": batch_id,
                    "entry_id": tracked_entry.id,
                    "queued": tracked_where == "waiting",
                    "position": _position_of(tracked_entry, tracked_where),
                    "deduplicated": True,
                }

            _check_capacity()
            entry = QueueEntry(
                id=batch_id,
                batch_ids=[batch_id],
                enqueued_at=utc_now_iso(),
                cancel_event=threading.Event(),
                kind="generate",
            )
            queued, position = _admit_entry(entry)

        return {
            "batch_id": batch_id,
            "entry_id": entry.id,
            "queued": queued,
            "position": position,
            "deduplicated": False,
        }

    @app.get("/api/history")
    def api_history(
        limit: int = DEFAULT_LIMIT,
        cursor: str | None = None,
        repo: Repo = Depends(get_repo),
    ) -> dict[str, Any]:
        try:
            return history_entries(repo, config, limit=limit, cursor=cursor)
        except CursorError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/gallery")
    def api_gallery(
        limit: int = DEFAULT_LIMIT,
        cursor: str | None = None,
        favorite: bool | None = None,
        excluded: bool = False,
        model: str | None = None,
        repo: Repo = Depends(get_repo),
    ) -> dict[str, Any]:
        try:
            return gallery_page(
                repo,
                config,
                limit=limit,
                cursor=cursor,
                favorite=favorite,
                excluded=excluded,
                model=model,
            )
        except CursorError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    def _saved_payload() -> dict[str, Any]:
        return {
            "combos": [
                {"name": c.name, "memo": c.memo, "body": c.body, "saved_at": c.saved_at}
                for c in load_saved(config)
            ]
        }

    @app.get("/api/saved")
    def api_list_saved() -> dict[str, Any]:
        return _saved_payload()

    @app.post("/api/saved")
    def api_save(body: SavedBody) -> dict[str, Any]:
        save_saved(config, body.name, body.memo, body.body)
        return _saved_payload()

    @app.delete("/api/saved/{name}")
    def api_delete_saved(name: str) -> dict[str, Any]:
        delete_saved(config, name)
        return _saved_payload()

    @app.get("/api/batch/{batch_id}")
    def batch_status(batch_id: str, repo: Repo = Depends(get_repo)) -> list[dict[str, Any]]:
        batch = repo.get_batch(batch_id)
        if batch is None:
            raise HTTPException(status_code=404, detail="batch not found")
        return [_image_to_status(img) for img in repo.images(batch_id=batch_id)]

    @app.post("/api/images/{image_id}/favorite")
    def set_favorite(
        image_id: str, body: FavoriteBody, repo: Repo = Depends(get_repo)
    ) -> dict[str, Any]:
        """Mark/unmark an image as a retraining-candidate favourite (재학습 후보).

        `Repo.set_favorite` already 404s-shaped-as-SkuaError on an unknown id, but that
        would surface as a 500 through FastAPI's default handler -- so the existence
        check happens here first, same as every other `/api/images/{image_id}/...`
        endpoint in this codebase (see `review.app.submit_verdict`).
        """
        image = repo.get_image(image_id)
        if image is None:
            raise HTTPException(status_code=404, detail="image not found")
        repo.set_favorite(image_id, body.value)
        updated = repo.get_image(image_id)
        assert updated is not None
        return {
            "ok": True,
            "id": image_id,
            "favorite": bool(updated.favorite),
            "excluded": bool(updated.excluded),
        }

    @app.post("/api/images/{image_id}/excluded")
    def set_excluded(
        image_id: str, body: FavoriteBody, repo: Repo = Depends(get_repo)
    ) -> dict[str, Any]:
        """Mark/unmark an image as 제외 -- the opposite of the ★ retraining-candidate mark.

        Reuses `FavoriteBody` -- the request shape (`{"value": bool}`) is identical, so a
        second model would just be a rename. The response echoes BOTH flags because
        setting one clears the other server-side (Repo._set_mark): the UI has two controls
        on one card and would otherwise have to guess what happened to the one it did not
        click.
        """
        if repo.get_image(image_id) is None:
            raise HTTPException(status_code=404, detail="image not found")
        repo.set_excluded(image_id, body.value)
        updated = repo.get_image(image_id)
        assert updated is not None
        return {
            "ok": True,
            "id": image_id,
            "excluded": bool(updated.excluded),
            "favorite": bool(updated.favorite),
        }

    @app.get("/media/{image_id}")
    def media(
        image_id: str,
        size: Literal["thumb", "full"] = "full",
        repo: Repo = Depends(get_repo),
    ) -> Response:
        image = repo.get_image(image_id)
        if image is None or image.file_key is None:
            raise HTTPException(status_code=404, detail="image not found")
        if size == "full":
            data = storage.read(image.file_key)
            content_type = mimetypes.guess_type(image.file_key)[0] or "application/octet-stream"
            return Response(content=data, media_type=content_type)
        key = thumb_key(image_id, _THUMB_SIZE)
        if not storage.exists(key):
            source = storage.read(image.file_key)
            pil_img = PILImage.open(io.BytesIO(source)).convert("RGB")
            pil_img.thumbnail((_THUMB_SIZE, _THUMB_SIZE), PILImage.Resampling.LANCZOS)
            buf = io.BytesIO()
            pil_img.save(buf, format="WEBP", quality=85)
            storage.write(key, buf.getvalue(), content_type="image/webp", overwrite=True)
        data = storage.read(key)
        return Response(content=data, media_type="image/webp")

    return app
