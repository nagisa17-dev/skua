from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

from skua.db.models import Batch
from skua.db.repo import Repo
from skua.errors import SkuaError, StorageError
from skua.storage.base import Storage
from skua.storage.paths import qc_pass_key, rejected_key

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SyncReport:
    copied: int
    skipped: int
    pruned: int
    failed: int
    actions: list[str] = field(default_factory=list)


def _dest_key_for(
    status: str, batch_created_at: str, batch_id: str, character: str, filename: str
) -> str:
    if status == "qc_pass":
        return qc_pass_key(batch_created_at, character, filename)
    return rejected_key(batch_created_at, batch_id, filename)


def sync_storage(
    repo: Repo, storage: Storage, *, prune: bool = False, dry_run: bool = False
) -> SyncReport:
    copied = 0
    skipped = 0
    pruned = 0
    failed = 0
    actions: list[str] = []
    # Rows with a null file_key/sha256 are skipped below and never added to live_targets,
    # so a stale destination for such a row would be pruned. That is safe today only
    # because qc_pass/qc_reject are unreachable without a generated file: the image status
    # machine requires passing through 'generated' (which sets file_key/sha256) before
    # either verdict status, so this branch is currently unreachable in practice. If that
    # invariant ever changes, a prune run could delete a legitimately-live destination.
    live_targets: set[str] = set()
    batch_cache: dict[str, Batch] = {}

    for status in ("qc_pass", "qc_reject"):
        for image in repo.images(status=status):
            if image.file_key is None or image.sha256 is None:
                continue
            batch = batch_cache.get(image.batch_id)
            if batch is None:
                found = repo.get_batch(image.batch_id)
                if found is None:
                    raise SkuaError(f"batch not found: {image.batch_id}")
                batch = found
                batch_cache[image.batch_id] = batch
            filename = Path(image.file_key).name
            dest = _dest_key_for(status, batch.created_at, batch.id, image.character, filename)
            live_targets.add(dest)

            try:
                needs_copy = True
                if storage.exists(dest):
                    dest_size = storage.stat(dest).size
                    src_size = image.file_bytes
                    if src_size is None:
                        src_size = storage.stat(image.file_key).size
                    if dest_size == src_size:
                        # Sizes match: confirm identity with a hash before skipping.
                        existing_digest = hashlib.sha256(storage.read(dest)).hexdigest()
                        if existing_digest == image.sha256:
                            needs_copy = False
                    # Size mismatch: skip the hash read and fall through to overwrite.

                if not needs_copy:
                    skipped += 1
                    continue

                if dry_run:
                    actions.append(f"copy {image.file_key} -> {dest}")
                    copied += 1
                    continue

                storage.copy(image.file_key, dest)
                actions.append(f"copy {image.file_key} -> {dest}")
                copied += 1
            except StorageError as exc:
                logger.warning(
                    "storage sync: image %s (%s -> %s) failed: %s",
                    image.id,
                    image.file_key,
                    dest,
                    exc,
                )
                actions.append(f"failed image={image.id} {image.file_key} -> {dest}: {exc}")
                failed += 1

    if prune:
        for prefix in ("qc_pass/", "rejected/"):
            for existing_key in list(storage.list(prefix)):
                if existing_key not in live_targets:
                    actions.append(f"prune {existing_key}")
                    if not dry_run:
                        storage.delete(existing_key)
                    pruned += 1

    return SyncReport(copied=copied, skipped=skipped, pruned=pruned, failed=failed, actions=actions)
