"""Row dataclasses. Field names mirror the columns 1:1 — `from_row` splats the row,
so any schema drift fails loudly in tests instead of silently dropping data."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Self


@dataclass(frozen=True, slots=True)
class Batch:
    id: str
    name: str
    spec_path: str | None
    spec_json: str
    spec_hash: str
    workflow_template: str
    status: str
    planned_count: int
    created_at: str
    updated_at: str
    completed_at: str | None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> Self:
        return cls(**dict(row))


@dataclass(frozen=True, slots=True)
class Image:
    id: str
    batch_id: str
    seq: int
    parent_image_id: str | None
    status: str
    character: str
    style: str | None
    content_grade: str
    model: str
    lora_json: str
    prompt: str
    negative_prompt: str
    vars_json: str
    seed: int
    cfg: float
    steps: int
    sampler: str
    scheduler: str | None
    width: int
    height: int
    prompt_id: str | None
    file_key: str | None
    file_bytes: int | None
    sha256: str | None
    phash: str | None
    export_key: str | None
    qc_score: int | None
    qc_auto_json: str | None
    qc_note: str | None
    error: str | None
    attempts: int
    lease_expires_at: str | None
    claim_token: str | None
    favorite: int
    excluded: int
    created_at: str
    updated_at: str
    generated_at: str | None
    qc_auto_at: str | None
    reviewed_at: str | None
    exported_at: str | None

    @property
    def resolution(self) -> str:
        """`"{width}x{height}"` — a model property, never a GENERATED column (Postgres)."""
        return f"{self.width}x{self.height}"

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> Self:
        return cls(**dict(row))


@dataclass(frozen=True, slots=True)
class QCResult:
    id: str
    image_id: str
    run_id: str
    check_name: str
    passed: int
    severity: str
    score: float | None
    threshold: float | None
    detail_json: str | None
    duration_ms: int | None
    created_at: str

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> Self:
        return cls(**dict(row))


@dataclass(frozen=True, slots=True)
class ImageEvent:
    id: str
    image_id: str
    from_status: str | None
    to_status: str
    actor: str
    reason: str | None
    created_at: str

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> Self:
        return cls(**dict(row))
