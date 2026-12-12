"""Pure key/filename conventions (spec §8). No I/O, no config — safe to unit test alone."""

from __future__ import annotations

import re
import unicodedata

from skua.errors import StorageError

_SLUG_MAX = 24
_NON_SLUG = re.compile(r"[^a-z0-9]+")
_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})[T ]")
_KEY_SEGMENT = re.compile(r"^[A-Za-z0-9._-]+$")


def character_slug(name: str) -> str:
    """Lowercase ASCII `[a-z0-9-]`, at most 24 chars. Never empty, always key-safe."""
    folded = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    slug = _NON_SLUG.sub("-", folded.lower()).strip("-")
    slug = slug[:_SLUG_MAX].strip("-")
    return slug or "unnamed"


def batch_last6(batch_id: str) -> str:
    """Last 6 characters of the batch ULID, lowercased — the filename's batch marker."""
    return batch_id[-6:].lower()


def date_parts(batch_created_at: str) -> tuple[str, str, str]:
    """(yyyy, mm, yyyymmdd) taken from the batch's `created_at`.

    Dating by the batch, not by wall clock, keeps filenames stable across retries.
    """
    match = _DATE_RE.match(batch_created_at)
    if match is None:
        raise StorageError(f"unparseable batch created_at: {batch_created_at!r}")
    year, month, day = match.groups()
    return year, month, f"{year}{month}{day}"


def image_filename(
    character: str,
    batch_created_at: str,
    batch_id: str,
    seq: int,
    seed: int,
    ext: str = "png",
) -> str:
    """`{character_slug}_{YYYYMMDD}_{batch_last6}_{seq:04d}_{seed}.{ext}`."""
    if seq < 1:
        raise StorageError(f"seq must be 1-based, got {seq}")
    _, _, ymd = date_parts(batch_created_at)
    name = (
        f"{character_slug(character)}_{ymd}_{batch_last6(batch_id)}"
        f"_{seq:04d}_{seed}.{ext.lstrip('.')}"
    )
    return validate_key(name)


def generated_key(batch_created_at: str, batch_id: str, filename: str) -> str:
    year, month, _ = date_parts(batch_created_at)
    return validate_key(f"generated/{year}/{month}/{batch_id}/{filename}")


def qc_pass_key(batch_created_at: str, character: str, filename: str) -> str:
    year, month, _ = date_parts(batch_created_at)
    return validate_key(f"qc_pass/{year}/{month}/{character_slug(character)}/{filename}")


def rejected_key(batch_created_at: str, batch_id: str, filename: str) -> str:
    year, month, _ = date_parts(batch_created_at)
    return validate_key(f"rejected/{year}/{month}/{batch_id}/{filename}")


def exported_key(batch_created_at: str, character: str, filename: str) -> str:
    year, month, _ = date_parts(batch_created_at)
    return validate_key(f"exported/{year}/{month}/{character_slug(character)}/{filename}")


def thumb_key(image_id: str, size: int = 512) -> str:
    return validate_key(f".cache/thumbs/{image_id}_{size}.webp")


def validate_key(key: str) -> str:
    """Relative POSIX key, no traversal, no backslashes, no empty segments."""
    if not key or key.strip() != key or not key.strip():
        raise StorageError(f"invalid storage key: {key!r}")
    if "\\" in key:
        raise StorageError(f"backslash in storage key: {key!r}")
    if key.startswith("/"):
        raise StorageError(f"absolute storage key: {key!r}")
    segments = key.split("/")
    for segment in segments:
        if not segment:
            raise StorageError(f"empty segment in storage key: {key!r}")
        if segment in {".", ".."}:
            raise StorageError(f"traversal segment in storage key: {key!r}")
        if not _KEY_SEGMENT.match(segment):
            raise StorageError(f"illegal character in storage key segment: {segment!r}")
    return key
