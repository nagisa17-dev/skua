"""Crash recovery: reclaim expired generation leases and report vanished artifacts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from skua.db.repo import Repo
from skua.db.states import ImageStatus
from skua.errors import IllegalTransition
from skua.util import utc_now_iso

_TRACKED_FILE_STATUSES = frozenset(
    {
        ImageStatus.GENERATED.value,
        ImageStatus.QC_AUTO_PASS.value,
        ImageStatus.QC_AUTO_FAIL.value,
        ImageStatus.QC_PASS.value,
        ImageStatus.QC_FIX.value,
        ImageStatus.QC_REJECT.value,
        ImageStatus.EXPORTED.value,
        ImageStatus.PUBLISHED.value,
    }
)


class ExistsChecker(Protocol):
    """The only part of the Storage protocol the doctor needs."""

    def exists(self, key: str) -> bool: ...


@dataclass(frozen=True, slots=True)
class DoctorReport:
    reclaimed: list[str]
    missing_files: list[tuple[str, str]]
    repaired: list[str] = field(default_factory=list)


def reclaim_expired_leases(repo: Repo, now_iso: str | None = None) -> list[str]:
    """Move `generating` images whose lease expired back to `planned`.

    Uses the normal guarded transition, so a worker that is actually still alive and
    commits first simply wins the conditional UPDATE and we skip that row.
    """
    now = now_iso or utc_now_iso()
    reclaimed: list[str] = []
    for image in repo.expired_leases(now):
        try:
            repo.transition(
                image.id,
                {ImageStatus.GENERATING.value},
                ImageStatus.PLANNED.value,
                actor="doctor",
                reason=f"lease expired at {image.lease_expires_at}",
                lease_expires_at=None,
                prompt_id=None,
                claim_token=None,
            )
        except IllegalTransition:
            continue
        reclaimed.append(image.id)
    return reclaimed


def find_missing_files(repo: Repo, storage: ExistsChecker) -> list[tuple[str, str]]:
    """Images whose `file_key` no longer resolves to a stored object."""
    missing: list[tuple[str, str]] = []
    for image in repo.images():
        if image.file_key is None or image.status not in _TRACKED_FILE_STATUSES:
            continue
        if not storage.exists(image.file_key):
            missing.append((image.id, image.file_key))
    return missing


def reclaim_missing_generated(repo: Repo, storage: ExistsChecker) -> list[str]:
    """Release `generated` rows whose file has gone missing on disk back to `planned`,
    so `pipeline generate` regenerates them.

    `file_key` is deliberately KEPT, not cleared: it is the plan-time value derived
    from the batch's `created_at`/id/seq/seed (`storage.paths.image_filename`), nothing
    recomputes it, and `_generate_one`/`_settle_generated` both require `row.file_key`
    to already be set. Regeneration therefore lands back at the exact same key -
    `run_batch`'s `storage.write(..., overwrite=True)` simply refills it. Everything
    that *did* describe the (now-missing) artifact is cleared: `file_bytes`, `sha256`,
    `generated_at` (a stale confirmation timestamp for a file that no longer exists),
    `prompt_id`, `lease_expires_at`, `claim_token`.

    Scoped to `generated` only (not the later QC/export statuses `find_missing_files`
    also tracks): those already carry review/export history that reclaiming to
    `planned` would discard, and `qc_fix`'s existing `plan_from_fix` path is the
    intended way to regenerate a reviewed image. Guarded by the normal conditional
    UPDATE, so a row a worker is concurrently re-settling simply wins the race and is
    skipped here.

    Race note: nothing stops a live `run_batch` worker from settling this same row as
    `generated` (successfully, or `_SettledUnwrittenError`) between this function's
    `storage.exists` check and its `transition` call - the conditional UPDATE just
    means whichever writer's transition lands second gets `IllegalTransition`. `doctor`
    and `pipeline generate` are not expected to run concurrently against the same batch
    (the CLI is a sequential, single-operator tool), so this is accepted rather than
    guarded against; a future concurrent-operator story would need `doctor` to take its
    own claim (e.g. a `doctor:<run>` token) before reclaiming.
    """
    repaired: list[str] = []
    for image in repo.images(status=ImageStatus.GENERATED.value):
        if image.file_key is None or storage.exists(image.file_key):
            continue
        try:
            repo.transition(
                image.id,
                {ImageStatus.GENERATED.value},
                ImageStatus.PLANNED.value,
                actor="doctor",
                reason="generated_file_missing",
                file_bytes=None,
                sha256=None,
                generated_at=None,
                prompt_id=None,
                lease_expires_at=None,
                claim_token=None,
            )
        except IllegalTransition:
            continue
        repaired.append(image.id)
    return repaired


def run_doctor(
    repo: Repo,
    storage: ExistsChecker | None = None,
    now_iso: str | None = None,
    repair: bool = False,
) -> DoctorReport:
    """Reclaim leases, then (if a storage backend is available) scan for missing files.

    `repair` defaults to False (report-only, the pre-existing behavior): when set, and
    a storage backend is available, `generated` rows found missing are additionally
    reclaimed back to `planned` via `reclaim_missing_generated`.
    """
    reclaimed = reclaim_expired_leases(repo, now_iso)
    missing = find_missing_files(repo, storage) if storage is not None else []
    repaired = reclaim_missing_generated(repo, storage) if storage is not None and repair else []
    return DoctorReport(reclaimed=reclaimed, missing_files=missing, repaired=repaired)
