"""Playground history: DB rows for what happened, a sidecar for what was asked.

The `batches`/`images` tables already record everything the *pipeline* needs — name,
workflow template, created_at, and per image the prompt, seed, sampler settings and storage
key. They do not record the UI-level request (which preset, which chips, which A/B/C split,
which per-tag weights), and they should not: `images` is the schema `generate`, `qc` and
`export` all share, and widening it for playground UI state would be the tail wagging the dog.

So each generate additionally drops its validated request body at
`<data_root>/playground/history/<batch_id>.json`, and this module joins the two. Rerun then
reposts the recorded body verbatim rather than reconstructing it from columns — no lossy
round-trip, and a body recorded by an older version simply fails `GenerateBody` validation
with a normal 422 instead of silently reproducing something else.

Batches are found by the `playground-` name prefix that `spec_builder.new_batch_name`
guarantees, so a CLI batch never shows up here.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

from skua.config import Config
from skua.db.repo import Repo
from skua.playground.store import playground_dir, read_json, write_json_atomic

BATCH_NAME_PREFIX = "playground-"
DEFAULT_LIMIT = 20
MAX_LIMIT = 100

# Cursor namespace tags (encode_cursor's/decode_cursor's `kind`): `/api/history` and
# `/api/gallery` paginate different id spaces (batch vs. image) over different keyset
# queries, but both build their opaque cursor the same way via this module. Without a
# kind tag a syntactically-valid cursor from one endpoint would decode cleanly when fed
# to the other, silently returning the wrong page (200) instead of a 422 -- the tag
# turns that into a clean rejection at decode time.
HISTORY_CURSOR_KIND = "b"  # batch
GALLERY_CURSOR_KIND = "i"  # image


class CursorError(ValueError):
    """A `cursor` query param that isn't one this module ever produced, including one
    produced by this module for the *other* endpoint (wrong `kind`)."""


def _history_dir(config: Config) -> Path:
    directory = playground_dir(config) / "history"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _request_path(config: Config, batch_id: str) -> Path:
    return _history_dir(config) / f"{batch_id}.json"


def record_request(config: Config, batch_id: str, body: dict[str, Any]) -> None:
    """Snapshot the request that produced `batch_id`, for one-click rerun."""
    write_json_atomic(_request_path(config, batch_id), body)


def load_request(config: Config, batch_id: str) -> dict[str, Any] | None:
    """The recorded body, or None for a batch that predates this feature."""
    payload = read_json(_request_path(config, batch_id), default=None)
    return payload if isinstance(payload, dict) else None


def encode_cursor(kind: str, created_at: str, entry_id: str) -> str:
    """Opaque URL-safe keyset cursor over `(kind, created_at, id)` -- `kind` is
    `HISTORY_CURSOR_KIND` or `GALLERY_CURSOR_KIND`, first in the payload so a decode
    can reject a wrong-endpoint cursor before trusting `created_at`/`id` at all.
    `(created_at, id)` is the same pair `Repo.batches`/`Repo.gallery_images`'s
    `before` filters on and the same order each sorts by."""
    raw = json.dumps([kind, created_at, entry_id]).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def decode_cursor(kind: str, cursor: str) -> tuple[str, str]:
    """Inverse of `encode_cursor`. Raises `CursorError` for anything this module
    didn't produce for this exact `kind` -- including a well-formed cursor produced
    for the *other* endpoint -- so callers can turn it into a 422, never a 500 or a
    silently wrong page."""
    try:
        raw = base64.urlsafe_b64decode(cursor.encode("ascii"))
        payload = json.loads(raw)
    except ValueError as exc:
        raise CursorError(f"malformed cursor: {cursor!r}") from exc
    if (
        not isinstance(payload, list)
        or len(payload) != 3
        or not all(isinstance(item, str) for item in payload)
    ):
        raise CursorError(f"malformed cursor: {cursor!r}")
    got_kind, created_at, entry_id = payload
    if got_kind != kind:
        raise CursorError(f"cursor kind mismatch: expected {kind!r}, got {got_kind!r}")
    return created_at, entry_id


def history_entries(
    repo: Repo,
    config: Config,
    limit: int = DEFAULT_LIMIT,
    cursor: str | None = None,
) -> dict[str, Any]:
    """Newest-first playground batches, each with its images and its recorded
    request, as one keyset-paginated page.

    Fetches `limit + 1` rows from `Repo.batches` to decide `has_more` without a
    separate COUNT query, then trims back to `limit` before returning. `next_cursor`
    is the `(created_at, id)` of the last *returned* row, so re-requesting with it
    picks up exactly where this page left off regardless of batches inserted since
    (see `Repo.batches`' `before` keyset condition).
    """
    bounded = max(1, min(int(limit), MAX_LIMIT))
    before = decode_cursor(HISTORY_CURSOR_KIND, cursor) if cursor is not None else None
    fetched = repo.batches(name_prefix=BATCH_NAME_PREFIX, limit=bounded + 1, before=before)
    has_more = len(fetched) > bounded
    page = fetched[:bounded]
    next_cursor = (
        encode_cursor(HISTORY_CURSOR_KIND, page[-1].created_at, page[-1].id)
        if has_more and page
        else None
    )
    entries = [
        {
            "batch_id": batch.id,
            "name": batch.name,
            "created_at": batch.created_at,
            "workflow": batch.workflow_template,
            "status": batch.status,
            "request": load_request(config, batch.id),
            "images": [
                {
                    "id": image.id,
                    "seq": image.seq,
                    "seed": image.seed,
                    "status": image.status,
                    "favorite": bool(image.favorite),
                    "excluded": bool(image.excluded),
                }
                for image in repo.images(batch_id=batch.id)
            ],
        }
        for batch in page
    ]
    return {"entries": entries, "next_cursor": next_cursor, "has_more": has_more}


def gallery_page(
    repo: Repo,
    config: Config,
    limit: int = DEFAULT_LIMIT,
    cursor: str | None = None,
    favorite: bool | None = None,
    excluded: bool = False,
    model: str | None = None,
) -> dict[str, Any]:
    """Newest-first, images-first gallery page: playground images with an actual
    file, independent of batch boundaries. Batch-first `history_entries` pagination
    can't express an image-level filter or an image-level cursor without leaking
    partially-filtered batches across page boundaries, so this is a separate query
    (`Repo.gallery_images`) and a separate cursor space, even though it reuses this
    module's `encode_cursor`/`decode_cursor` and `BATCH_NAME_PREFIX`.

    `excluded` mirrors the UI's "제외한 이미지 표시" checkbox, not a generic
    tri-state filter: `False` (the default, box unchecked) hides excluded images;
    `True` (box checked) means "don't filter on excluded at all", so both excluded
    and non-excluded images show. There is deliberately no way to ask for *only*
    excluded images through this endpoint -- that's not a mode the UI offers.

    `preset` is resolved per batch from the recorded request sidecar
    (`load_request`), cached within this call so N images sharing one batch don't
    re-read the same sidecar file N times. A batch with no sidecar (predates the
    history feature, or was made outside Playground) resolves to `preset: None`.
    """
    bounded = max(1, min(int(limit), MAX_LIMIT))
    before = decode_cursor(GALLERY_CURSOR_KIND, cursor) if cursor is not None else None
    repo_excluded = None if excluded else False
    fetched = repo.gallery_images(
        BATCH_NAME_PREFIX,
        favorite=favorite,
        excluded=repo_excluded,
        model=model,
        limit=bounded + 1,
        before=before,
    )
    has_more = len(fetched) > bounded
    page = fetched[:bounded]
    next_cursor = (
        encode_cursor(GALLERY_CURSOR_KIND, page[-1].created_at, page[-1].id)
        if has_more and page
        else None
    )

    preset_cache: dict[str, Any] = {}
    images: list[dict[str, Any]] = []
    for image in page:
        if image.batch_id not in preset_cache:
            request = load_request(config, image.batch_id)
            preset_cache[image.batch_id] = request.get("preset") if request is not None else None
        images.append(
            {
                "id": image.id,
                "batch_id": image.batch_id,
                "seq": image.seq,
                "seed": image.seed,
                "created_at": image.created_at,
                "status": image.status,
                "favorite": bool(image.favorite),
                "excluded": bool(image.excluded),
                "model": image.model,
                "prompt": image.prompt,
                "preset": preset_cache[image.batch_id],
            }
        )
    return {
        "images": images,
        "next_cursor": next_cursor,
        "has_more": has_more,
        "available_models": repo.gallery_models(BATCH_NAME_PREFIX),
    }
