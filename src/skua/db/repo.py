"""Every SQL statement in the pipeline lives here — the single Postgres porting point."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from skua.db.engine import tx
from skua.db.models import Batch, Image, ImageEvent, QCResult
from skua.db.states import TRANSITIONS, ImageStatus
from skua.errors import IllegalTransition, SkuaError
from skua.util import json_default, new_id, sanitize_json_floats, utc_now_iso

IMAGE_COLUMNS: frozenset[str] = frozenset(
    {
        "id",
        "batch_id",
        "seq",
        "parent_image_id",
        "status",
        "character",
        "style",
        "content_grade",
        "model",
        "lora_json",
        "prompt",
        "negative_prompt",
        "vars_json",
        "seed",
        "cfg",
        "steps",
        "sampler",
        "scheduler",
        "width",
        "height",
        "prompt_id",
        "file_key",
        "file_bytes",
        "sha256",
        "phash",
        "export_key",
        "qc_score",
        "qc_auto_json",
        "qc_note",
        "error",
        "attempts",
        "lease_expires_at",
        "claim_token",
        "favorite",
        "excluded",
        "created_at",
        "updated_at",
        "generated_at",
        "qc_auto_at",
        "reviewed_at",
        "exported_at",
    }
)

# Columns `transition(**fields)` may touch. `status`/`updated_at` are set by the method
# itself; identity and lineage columns are deliberately immutable after planning.
UPDATABLE_COLUMNS: frozenset[str] = IMAGE_COLUMNS - {
    "id",
    "batch_id",
    "seq",
    "parent_image_id",
    "status",
    "updated_at",
    "created_at",
}

_BATCH_STATUSES = frozenset({"pending", "running", "completed", "failed", "cancelled"})
_TERMINAL_BATCH_STATUSES = frozenset({"completed", "failed", "cancelled"})


@dataclass(frozen=True, slots=True)
class Increment:
    """Sentinel for `transition(attempts=Increment(1))` -> `attempts = attempts + 1`."""

    by: int = 1


class CheckOutcomeLike(Protocol):
    """Structural view of `skua.qc.base.CheckOutcome`, declared read-only so the concrete
    dataclass (whose `severity` is a `Severity` StrEnum) satisfies it."""

    @property
    def name(self) -> str: ...
    @property
    def passed(self) -> bool: ...
    @property
    def severity(self) -> str: ...
    @property
    def score(self) -> float | None: ...
    @property
    def threshold(self) -> float | None: ...
    @property
    def detail(self) -> Mapping[str, Any]: ...


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class Repo:
    """Thin data-access object over an open connection."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    # ---------------------------------------------------------------- batches
    def create_batch(
        self,
        name: str,
        spec_path: str | None,
        spec_json: str,
        spec_hash: str,
        workflow_template: str,
        planned_count: int,
    ) -> Batch:
        batch_id = new_id()
        now = utc_now_iso()
        with tx(self.conn):
            self.conn.execute(
                "INSERT INTO batches (id, name, spec_path, spec_json, spec_hash,"
                " workflow_template, status, planned_count, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?)",
                (
                    batch_id,
                    name,
                    spec_path,
                    spec_json,
                    spec_hash,
                    workflow_template,
                    planned_count,
                    now,
                    now,
                ),
            )
        created = self.get_batch(batch_id)
        if created is None:  # pragma: no cover - defensive
            raise SkuaError(f"batch {batch_id} vanished after insert")
        return created

    def get_batch(self, batch_id: str) -> Batch | None:
        row = self.conn.execute("SELECT * FROM batches WHERE id = ?", (batch_id,)).fetchone()
        return Batch.from_row(row) if row else None

    def get_batch_by_hash(self, spec_hash: str) -> Batch | None:
        row = self.conn.execute(
            "SELECT * FROM batches WHERE spec_hash = ?", (spec_hash,)
        ).fetchone()
        return Batch.from_row(row) if row else None

    def batches(
        self,
        name_prefix: str | None = None,
        status: str | set[str] | None = None,
        limit: int | None = None,
        offset: int = 0,
        before: tuple[str, str] | None = None,
    ) -> list[Batch]:
        """Batches newest first. `name_prefix` reuses `_escape_like`, so a literal `%`
        or `_` in the prefix matches itself instead of acting as a wildcard. `status`
        mirrors `images()`'s own optional exact-match status filter (single value or
        a set) -- `None` means "no filter" for both.

        Ordered by `created_at DESC, id DESC`: `created_at` alone is not a total order
        (two batches planned in the same second tie), and ids are ULIDs, so the id
        tiebreak is still chronological rather than arbitrary.

        `before` is an optional `(created_at, id)` keyset cursor: only batches
        strictly older than that pair (by the same `created_at DESC, id DESC` order)
        are returned. Written as an explicit `(created_at < ?) OR (created_at = ? AND
        id < ?)` rather than a tuple/row-value comparison so the condition reads the
        same and uses a plain btree index on both SQLite and Postgres.
        """
        clauses: list[str] = []
        params: list[Any] = []
        if name_prefix is not None:
            clauses.append("name LIKE ? ESCAPE '\\'")
            params.append(_escape_like(name_prefix) + "%")
        if status is not None:
            wanted = {status} if isinstance(status, str) else set(status)
            clauses.append(f"status IN ({', '.join('?' for _ in wanted)})")
            params.extend(sorted(wanted))
        if before is not None:
            before_created_at, before_id = before
            clauses.append("((created_at < ?) OR (created_at = ? AND id < ?))")
            params.extend([before_created_at, before_created_at, before_id])
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM batches{where} ORDER BY created_at DESC, id DESC"
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params.extend([limit, offset])
        elif offset:
            sql += " LIMIT -1 OFFSET ?"
            params.append(offset)
        rows = self.conn.execute(sql, params).fetchall()
        return [Batch.from_row(row) for row in rows]

    def find_batch(self, ref: str) -> Batch:
        """Resolve a full id, a unique id prefix, or a unique name."""
        exact = self.get_batch(ref)
        if exact is not None:
            return exact
        rows = self.conn.execute(
            "SELECT * FROM batches WHERE id LIKE ? ESCAPE '\\' ORDER BY id",
            (_escape_like(ref) + "%",),
        ).fetchall()
        if len(rows) > 1:
            raise SkuaError(f"ambiguous batch ref {ref!r}: {len(rows)} id prefix matches")
        if len(rows) == 1:
            return Batch.from_row(rows[0])
        rows = self.conn.execute(
            "SELECT * FROM batches WHERE name = ? ORDER BY created_at", (ref,)
        ).fetchall()
        if len(rows) > 1:
            raise SkuaError(f"ambiguous batch ref {ref!r}: {len(rows)} batches share that name")
        if len(rows) == 1:
            return Batch.from_row(rows[0])
        raise SkuaError(f"no batch matches {ref!r}")

    def set_batch_status(self, batch_id: str, status: str) -> None:
        if status not in _BATCH_STATUSES:
            raise SkuaError(f"unknown batch status {status!r}")
        now = utc_now_iso()
        completed = now if status in _TERMINAL_BATCH_STATUSES else None
        with tx(self.conn):
            cur = self.conn.execute(
                "UPDATE batches SET status = ?, updated_at = ?,"
                " completed_at = COALESCE(?, completed_at) WHERE id = ?",
                (status, now, completed, batch_id),
            )
            if cur.rowcount != 1:
                raise SkuaError(f"no batch {batch_id!r}")

    # ----------------------------------------------------------------- images
    def insert_planned_images(self, rows: list[dict[str, Any]]) -> None:
        """Bulk-insert freshly planned images. Every row is forced to status 'planned'.

        Each row is inserted with only its own columns, so a row that omits a
        NOT-NULL-with-DEFAULT column (content_grade, lora_json, ...) gets the schema
        DEFAULT rather than an explicit NULL just because a sibling row supplied that
        key. Rows are grouped by column-shape so identical shapes still batch via
        `executemany`.
        """
        if not rows:
            return
        prepared: list[dict[str, Any]] = []
        now = utc_now_iso()
        for row in rows:
            unknown = set(row) - IMAGE_COLUMNS
            if unknown:
                raise SkuaError(f"unknown image columns: {sorted(unknown)}")
            item = dict(row)
            item["status"] = ImageStatus.PLANNED.value
            item.setdefault("id", new_id())
            item.setdefault("created_at", now)
            item.setdefault("updated_at", now)
            prepared.append(item)
        groups: dict[tuple[str, ...], list[dict[str, Any]]] = {}
        for item in prepared:
            shape = tuple(sorted(item))
            groups.setdefault(shape, []).append(item)
        with tx(self.conn):
            for shape, items in groups.items():
                sql = (
                    f"INSERT INTO images ({', '.join(shape)}) "
                    f"VALUES ({', '.join(':' + column for column in shape)})"
                )
                self.conn.executemany(sql, items)

    def get_image(self, image_id: str) -> Image | None:
        row = self.conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()
        return Image.from_row(row) if row else None

    def images(
        self,
        batch_id: str | None = None,
        status: str | set[str] | None = None,
        character: str | None = None,
        favorite: bool | None = None,
        excluded: bool | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[Image]:
        clauses: list[str] = []
        params: list[Any] = []
        if batch_id is not None:
            clauses.append("batch_id = ?")
            params.append(batch_id)
        if status is not None:
            wanted = {status} if isinstance(status, str) else set(status)
            clauses.append(f"status IN ({', '.join('?' for _ in wanted)})")
            params.extend(sorted(wanted))
        if character is not None:
            clauses.append("character = ?")
            params.append(character)
        if favorite is not None:
            clauses.append("favorite = ?")
            params.append(int(favorite))
        if excluded is not None:
            clauses.append("excluded = ?")
            params.append(int(excluded))
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM images{where} ORDER BY batch_id, seq"
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params.extend([limit, offset])
        elif offset:
            sql += " LIMIT -1 OFFSET ?"
            params.append(offset)
        rows = self.conn.execute(sql, params).fetchall()
        return [Image.from_row(row) for row in rows]

    def gallery_images(
        self,
        name_prefix: str,
        favorite: bool | None = None,
        excluded: bool | None = None,
        model: str | None = None,
        limit: int | None = None,
        before: tuple[str, str] | None = None,
    ) -> list[Image]:
        """File-backed images belonging to playground batches, newest first -- the
        images-first counterpart to `batches()` that the gallery endpoint needs.

        Joins `images i` to `batches b` so the `name_prefix` scope (and thus "is this
        a playground batch") is enforced in SQL rather than trusting a caller-supplied
        batch id list -- the same `_escape_like` convention `batches()` uses for its
        own `name_prefix`. `i.sha256 IS NOT NULL` is the status-independent way to say
        "there is an actual file to show": `file_key` alone is not enough -- it is a
        plan-time value set before generation even runs and `reclaim_missing_generated`
        deliberately keeps it when a file vanishes (doctor.py), so a `file_key IS NOT
        NULL` filter would still list planned/generating/gen_failed/cancelled rows with
        nothing behind them. `sha256` is only ever set by a real settled write and is
        the one column `doctor` clears when the file goes missing, so it tracks "file
        exists" precisely, independent of status -- an image that later moves through QC
        keeps appearing here as long as its file still exists.

        `favorite`/`excluded`/`model` are optional exact-match filters on `images`
        columns -- `None` means "no filter" for all three, matching `images()`'s own
        convention. `before`/`limit` mirror `batches()`'s keyset cursor exactly, just
        reading `i.created_at`/`i.id` instead of the batch columns, and ordered the
        same `created_at DESC, id DESC` way for the same total-order reason.
        """
        clauses: list[str] = ["b.name LIKE ? ESCAPE '\\'", "i.sha256 IS NOT NULL"]
        params: list[Any] = [_escape_like(name_prefix) + "%"]
        if favorite is not None:
            clauses.append("i.favorite = ?")
            params.append(int(favorite))
        if excluded is not None:
            clauses.append("i.excluded = ?")
            params.append(int(excluded))
        if model is not None:
            clauses.append("i.model = ?")
            params.append(model)
        if before is not None:
            before_created_at, before_id = before
            clauses.append("((i.created_at < ?) OR (i.created_at = ? AND i.id < ?))")
            params.extend([before_created_at, before_created_at, before_id])
        where = " AND ".join(clauses)
        sql = (
            "SELECT i.* FROM images i JOIN batches b ON i.batch_id = b.id"
            f" WHERE {where} ORDER BY i.created_at DESC, i.id DESC"
        )
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        rows = self.conn.execute(sql, params).fetchall()
        return [Image.from_row(row) for row in rows]

    def gallery_models(self, name_prefix: str) -> list[str]:
        """Distinct models among gallery-eligible images, same playground+file-backed
        scope as `gallery_images` (but never favorite/excluded/model-filtered --
        this backs the filter dropdown itself, so it must offer every model that
        *could* be selected, not just the ones matching the current selection)."""
        rows = self.conn.execute(
            "SELECT DISTINCT i.model FROM images i JOIN batches b ON i.batch_id = b.id"
            " WHERE b.name LIKE ? ESCAPE '\\' AND i.sha256 IS NOT NULL ORDER BY i.model",
            (_escape_like(name_prefix) + "%",),
        ).fetchall()
        return [row["model"] for row in rows]

    def expired_leases(self, now_iso: str) -> list[Image]:
        """Images stuck in 'generating' whose lease has run out (crashed workers)."""
        rows = self.conn.execute(
            "SELECT * FROM images WHERE status = 'generating'"
            " AND lease_expires_at IS NOT NULL AND lease_expires_at < ?"
            " ORDER BY created_at, id",
            (now_iso,),
        ).fetchall()
        return [Image.from_row(row) for row in rows]

    def force_status(
        self,
        image_id: str,
        to: str,
        actor: str = "cli.admin",
        reason: str | None = None,
    ) -> None:
        """Unconditional any->any status change. Bypasses TRANSITIONS on purpose;
        still audited, so `image_events` remains a complete history."""
        to_status = ImageStatus(to) if to in set(ImageStatus) else None
        if to_status is None:
            raise SkuaError(f"unknown image status {to!r}")
        now = utc_now_iso()
        with tx(self.conn):
            current = self.conn.execute(
                "SELECT status FROM images WHERE id = ?", (image_id,)
            ).fetchone()
            if current is None:
                raise SkuaError(f"no image {image_id!r}")
            cur = self.conn.execute(
                "UPDATE images SET status = ?, updated_at = ? WHERE id = ?",
                (to_status.value, now, image_id),
            )
            if cur.rowcount != 1:  # pragma: no cover - defensive
                raise SkuaError(f"failed to set status for {image_id!r}")
            self.conn.execute(
                "INSERT INTO image_events (id, image_id, from_status, to_status, actor,"
                " reason, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (new_id(), image_id, current["status"], to_status.value, actor, reason, now),
            )

    def set_prompt_id(self, image_id: str, prompt_id: str) -> None:
        """Persist the ComfyUI prompt_id for a row already claimed as `generating`.

        A field update inside a state, not a transition: it must not add a
        `generating -> generating` edge to TRANSITIONS nor an image_events row.
        """
        self.conn.execute(
            "UPDATE images SET prompt_id = ?, updated_at = ? "
            "WHERE id = ? AND status = 'generating'",
            (prompt_id, utc_now_iso(), image_id),
        )

    def renew_lease(self, image_id: str, claim_token: str, new_expiry: str) -> None:
        """Push `lease_expires_at` further out for a row this worker still owns.

        Called from the progress callback of a long-running job so the lease covers
        the whole operation rather than just the initial estimate. Best-effort and
        silent: a worker whose `claim_token` no longer matches (reclaimed by `doctor`
        and re-claimed by someone else) gets a no-op here — it only learns it lost
        ownership when it tries to settle, via `transition(..., guard=...)`.
        """
        self.conn.execute(
            "UPDATE images SET lease_expires_at = ?, updated_at = ? "
            "WHERE id = ? AND status = 'generating' AND claim_token = ?",
            (new_expiry, utc_now_iso(), image_id, claim_token),
        )

    def set_favorite(self, image_id: str, value: bool) -> None:
        """Mark (or unmark) an image as a retraining-candidate favourite.

        A plain UPDATE, not `transition()`: `favorite` is a human's judgment call the
        reviewer can flip at any point in an image's life, independent of (and orthogonal
        to) its pipeline status -- not a state the pipeline itself moves through -- so it
        never touches TRANSITIONS or writes an `image_events` row.

        Setting it clears `excluded` in the same statement: the two are opposite verdicts
        on one image, and letting both be 1 would leave the retraining pool in a state
        where `images(favorite=True)` and `images(excluded=False)` disagree about one row.
        Clearing it leaves `excluded` alone -- un-starring is not the same as excluding.
        """
        self._set_mark(image_id, column="favorite", other="excluded", value=value)

    def set_excluded(self, image_id: str, value: bool) -> None:
        """Mark (or unmark) an image as 제외 -- never a retraining candidate.

        The mirror of `set_favorite`, with the same non-transition semantics and the same
        mutual exclusion (setting it clears `favorite`; clearing it sets nothing).
        """
        self._set_mark(image_id, column="excluded", other="favorite", value=value)

    def _set_mark(self, image_id: str, *, column: str, other: str, value: bool) -> None:
        # `column`/`other` are module-private literals, never user input -- the two callers
        # above are the only ones, so the f-string cannot carry anything untrusted.
        now = utc_now_iso()
        with tx(self.conn):
            if value:
                sql = f"UPDATE images SET {column} = 1, {other} = 0, updated_at = ? WHERE id = ?"
                cur = self.conn.execute(sql, (now, image_id))
            else:
                sql = f"UPDATE images SET {column} = 0, updated_at = ? WHERE id = ?"
                cur = self.conn.execute(sql, (now, image_id))
            if cur.rowcount != 1:
                raise SkuaError(f"no image {image_id!r}")

    def transition(
        self,
        image_id: str,
        allowed_from: set[str],
        to: str,
        actor: str,
        reason: str | None = None,
        guard: Mapping[str, Any] | None = None,
        **fields: Any,
    ) -> None:
        """The one and only path that changes `images.status`.

        Guarded by TRANSITIONS, executed as a conditional UPDATE (so a lost race raises
        instead of clobbering), and audited into `image_events` in the same transaction.

        `guard` adds extra `AND col = ?` equality clauses to the same conditional
        UPDATE — e.g. `guard={"claim_token": token}` so a settle only applies while the
        caller's claim is still the row's current one; a stale worker (reclaimed by
        `doctor`'s expired-lease sweep and superseded by a second claimant) loses that
        race atomically and gets `IllegalTransition`, same as any other lost race.
        """
        if not allowed_from:
            raise SkuaError("allowed_from must not be empty")
        to_status = ImageStatus(to)
        froms = sorted({ImageStatus(value) for value in allowed_from})
        for frm in froms:
            if to_status not in TRANSITIONS[frm]:
                raise IllegalTransition(image_id, to_status.value)
        unknown = set(fields) - UPDATABLE_COLUMNS
        if unknown:
            raise SkuaError(f"columns not updatable via transition: {sorted(unknown)}")
        guard = guard or {}
        unknown_guard = set(guard) - UPDATABLE_COLUMNS
        if unknown_guard:
            raise SkuaError(f"columns not guardable via transition: {sorted(unknown_guard)}")

        now = utc_now_iso()
        assignments = ["status = ?", "updated_at = ?"]
        values: list[Any] = [to_status.value, now]
        for column in sorted(fields):
            value = fields[column]
            if isinstance(value, Increment):
                assignments.append(f"{column} = {column} + ?")
                values.append(value.by)
            else:
                assignments.append(f"{column} = ?")
                values.append(value)
        placeholders = ", ".join("?" for _ in froms)
        guard_clause = "".join(f" AND {column} = ?" for column in sorted(guard))
        guard_values = [guard[column] for column in sorted(guard)]
        sql = (
            f"UPDATE images SET {', '.join(assignments)}"
            f" WHERE id = ? AND status IN ({placeholders}){guard_clause}"
        )

        with tx(self.conn):
            # A SAVEPOINT around the UPDATE+INSERT pair, independent of whether this
            # `tx()` opened the outer transaction or is a re-entrant no-op wrapper. If a
            # caller further up the stack opened the transaction and swallows the
            # exception below, the outer commit must not persist a status change with no
            # matching audit row. Savepoints are Postgres-portable.
            self.conn.execute("SAVEPOINT sp_transition")
            try:
                current = self.conn.execute(
                    "SELECT status FROM images WHERE id = ?", (image_id,)
                ).fetchone()
                from_status = current["status"] if current else None
                cur = self.conn.execute(
                    sql, [*values, image_id, *(f.value for f in froms), *guard_values]
                )
                if cur.rowcount != 1:
                    raise IllegalTransition(image_id, to_status.value)
                self.conn.execute(
                    "INSERT INTO image_events (id, image_id, from_status, to_status, actor,"
                    " reason, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (new_id(), image_id, from_status, to_status.value, actor, reason, now),
                )
            except BaseException:
                self.conn.execute("ROLLBACK TO SAVEPOINT sp_transition")
                self.conn.execute("RELEASE SAVEPOINT sp_transition")
                raise
            else:
                self.conn.execute("RELEASE SAVEPOINT sp_transition")

    def cancel_settle(self, image_id: str, frm: str, *, claim_token: str | None = None) -> None:
        """Settle one row to `cancelled` via the single shape user-initiated
        cancellation always takes: actor `generate.cancel`, reason `user_cancelled`,
        and `lease_expires_at`/`prompt_id`/`claim_token` cleared.

        `frm` is the row's current status the caller believes it's cancelling from --
        `"generating"` for the in-flight row or `"planned"` for one that hasn't
        started. Pass `claim_token` only for `"generating"`: it becomes the same
        `guard={"claim_token": ...}` `_settle_generated` uses, so a worker whose lease
        was reclaimed by `doctor` and re-claimed by someone else loses this
        conditional UPDATE (`IllegalTransition`) instead of cancelling a row it no
        longer owns. A `"planned"` row has no in-flight claim to race against, so it
        needs no guard -- the status match in the conditional UPDATE is enough.

        Like every other `transition()` call, a lost race (already settled elsewhere
        -- e.g. `generating -> generated` won first) raises `IllegalTransition` rather
        than clobbering the winner; callers handle that exactly like any other lost
        claim.
        """
        if frm == "generating" and claim_token is None:
            raise ValueError(
                "cancel_settle: a 'generating' row must be cancelled with its claim_token guard"
            )
        guard = {"claim_token": claim_token} if claim_token is not None else None
        self.transition(
            image_id,
            {frm},
            ImageStatus.CANCELLED.value,
            actor="generate.cancel",
            reason="user_cancelled",
            guard=guard,
            lease_expires_at=None,
            prompt_id=None,
            claim_token=None,
        )

    # ------------------------------------------------------------- qc results
    def record_qc_results(
        self, image_id: str, run_id: str, outcomes: Sequence[CheckOutcomeLike]
    ) -> None:
        now = utc_now_iso()
        payload = []
        for outcome in outcomes:
            sanitized = sanitize_json_floats(dict(outcome.detail))
            try:
                detail_json = json.dumps(
                    sanitized, sort_keys=True, allow_nan=False, default=json_default
                )
            except (ValueError, TypeError) as exc:
                raise SkuaError(
                    f"qc check {outcome.name!r} for image {image_id!r} produced"
                    f" non-JSON-serializable detail: {exc}"
                ) from exc
            payload.append(
                (
                    new_id(),
                    image_id,
                    run_id,
                    outcome.name,
                    int(outcome.passed),
                    str(outcome.severity),
                    outcome.score,
                    outcome.threshold,
                    detail_json,
                    getattr(outcome, "duration_ms", None),
                    now,
                )
            )
        with tx(self.conn):
            self.conn.executemany(
                "INSERT INTO qc_results (id, image_id, run_id, check_name, passed, severity,"
                " score, threshold, detail_json, duration_ms, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT (image_id, run_id, check_name) DO UPDATE SET"
                " passed = excluded.passed, severity = excluded.severity,"
                " score = excluded.score, threshold = excluded.threshold,"
                " detail_json = excluded.detail_json, duration_ms = excluded.duration_ms,"
                " created_at = excluded.created_at",
                payload,
            )

    # ----------------------------------------------------------------- events
    def events(self, image_id: str) -> list[ImageEvent]:
        rows = self.conn.execute(
            "SELECT * FROM image_events WHERE image_id = ? ORDER BY created_at, id",
            (image_id,),
        ).fetchall()
        return [ImageEvent.from_row(row) for row in rows]

    def last_human_event(self, image_id: str) -> ImageEvent | None:
        row = self.conn.execute(
            "SELECT * FROM image_events WHERE image_id = ? AND actor = 'qc.review'"
            " ORDER BY created_at DESC, id DESC LIMIT 1",
            (image_id,),
        ).fetchone()
        return ImageEvent.from_row(row) if row else None

    # --------------------------------------------------------------- rollups
    def counts_by_status(self, batch_id: str | None = None) -> dict[str, int]:
        if batch_id is None:
            rows = self.conn.execute(
                "SELECT status, COUNT(*) AS n FROM images GROUP BY status"
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT status, COUNT(*) AS n FROM images WHERE batch_id = ? GROUP BY status",
                (batch_id,),
            ).fetchall()
        return {row["status"]: row["n"] for row in rows}

    def list_qc_results(self, image_id: str) -> list[QCResult]:
        rows = self.conn.execute(
            "SELECT * FROM qc_results WHERE image_id = ? ORDER BY created_at, check_name",
            (image_id,),
        ).fetchall()
        return [QCResult.from_row(row) for row in rows]

    def qc_results(self, batch_id: str, run_id: str | None = None) -> list[QCResult]:
        """QC rows for a batch, newest run by default (pass `run_id` to pin one)."""
        if run_id is None:
            row = self.conn.execute(
                "SELECT q.run_id FROM qc_results q JOIN images i ON i.id = q.image_id "
                "WHERE i.batch_id = ? ORDER BY q.created_at DESC, q.run_id DESC LIMIT 1",
                (batch_id,),
            ).fetchone()
            if row is None:
                return []
            run_id = str(row["run_id"])
        rows = self.conn.execute(
            "SELECT q.* FROM qc_results q JOIN images i ON i.id = q.image_id "
            "WHERE i.batch_id = ? AND q.run_id = ? ORDER BY i.seq, q.check_name",
            (batch_id, run_id),
        ).fetchall()
        return [QCResult.from_row(row) for row in rows]

    def phash_candidates(self, character: str, statuses: set[str]) -> list[tuple[str, str]]:
        if not statuses:
            return []
        placeholders = ", ".join("?" for _ in statuses)
        rows = self.conn.execute(
            f"SELECT id, phash FROM images WHERE character = ? AND phash IS NOT NULL"
            f" AND status IN ({placeholders}) ORDER BY created_at, id",
            (character, *sorted(statuses)),
        ).fetchall()
        return [(row["id"], row["phash"]) for row in rows]
