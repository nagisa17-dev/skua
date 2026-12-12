"""Tiny shared primitives: UTC timestamps, ULID identifiers, and JSON-safety helpers.

The JSON helpers live here (rather than in `skua.db.repo`) because two independent
call sites need the exact same sanitization: `Repo.record_qc_results` (per-check
`detail_json`) and `skua.qc.engine`'s per-image `qc_auto_json` summary. Both persist
into columns with a `json_valid(...)` CHECK constraint, and both can receive numpy
scalars (np.float32 scores, np.int64 counts, ...) or non-finite floats straight out
of a QC check's measurement.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from ulid import ULID


def utc_now_iso() -> str:
    """Current UTC time as ISO-8601 with microseconds and Zulu suffix.

    Lexicographic ordering of these strings equals chronological ordering, which is
    what the schema relies on for `created_at` sorting (Postgres-portable TEXT).
    """
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"


def new_id() -> str:
    """New ULID as a 26-char uppercase Crockford base32 string."""
    return str(ULID())


def sanitize_json_floats(value: Any) -> Any:
    """Recursively replace non-finite floats (NaN, +/-Infinity) with None.

    `json.dumps(..., allow_nan=False)` would otherwise raise on these, and the bare
    `NaN`/`Infinity` tokens `allow_nan=True` emits fail a `json_valid(...)` CHECK.
    Real QC metrics should degrade to null rather than error the transaction.
    """
    if isinstance(value, float):
        return None if (value != value or value in (float("inf"), float("-inf"))) else value
    if isinstance(value, Mapping):
        return {key: sanitize_json_floats(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json_floats(item) for item in value]
    return value


def json_default(value: Any) -> Any:
    """`json.dumps` fallback for numpy scalars (np.float32, np.int64, ...): they are
    not `float`/`int` subclasses, so the encoder can't serialize them directly. Any
    object exposing `.item()` (the numpy scalar convention) is coerced through it;
    anything else still raises, same as the encoder's default behaviour.

    `.item()` can itself produce a non-finite `float` (a `np.float32(nan)`, say), which
    must go back through `sanitize_json_floats` before returning: it never gets a
    second look from the top-level `sanitize_json_floats(...)` call that runs before
    `json.dumps`, because at that point it was still a numpy scalar, not a `float`, and
    `allow_nan=False` would otherwise raise right back out of the fallback meant to fix
    exactly this.
    """
    if hasattr(value, "item"):
        return sanitize_json_floats(value.item())
    raise TypeError(f"object of type {type(value).__name__} is not JSON serializable")
