"""Helpers for building `ImageContext` objects around synthetic images."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image as PILImage
from ulid import ULID

from skua.db.models import Image
from skua.qc.base import ImageContext
from skua.storage.local import LocalStorage

DEFAULT_KEY = "generated/2026/08/01JTESTBATCH0000000000000/img_0001.png"


def make_image_row(**overrides: Any) -> Image:
    """An `images` row with every column populated; override what the test cares about."""
    row: dict[str, Any] = {
        "id": str(ULID()),
        "batch_id": "01JTESTBATCH0000000000000",
        "seq": 1,
        "parent_image_id": None,
        "status": "generated",
        "character": "char01",
        "style": None,
        "content_grade": "general",
        "model": "m.safetensors",
        "lora_json": "[]",
        "prompt": "p",
        "negative_prompt": "n",
        "vars_json": '{"character": "char01"}',
        "seed": 1234,
        "cfg": 6.0,
        "steps": 20,
        "sampler": "dpmpp_2m",
        "scheduler": "karras",
        "width": 1024,
        "height": 1024,
        "prompt_id": None,
        "file_key": DEFAULT_KEY,
        "file_bytes": None,
        "sha256": None,
        "phash": None,
        "export_key": None,
        "qc_score": None,
        "qc_auto_json": None,
        "qc_note": None,
        "error": None,
        "attempts": 0,
        "lease_expires_at": None,
        "claim_token": None,
        "favorite": 0,
        "excluded": 0,
        "created_at": "2026-08-24T00:00:00Z",
        "updated_at": "2026-08-24T00:00:00Z",
        "generated_at": None,
        "qc_auto_at": None,
        "reviewed_at": None,
        "exported_at": None,
    }
    row.update(overrides)
    return Image(**row)


def write_png(image: PILImage.Image, root: Path, key: str = DEFAULT_KEY) -> str:
    target = root / key
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, format="PNG")
    return key


def make_ctx(image: PILImage.Image, root: Path, **row_overrides: Any) -> ImageContext:
    key = row_overrides.pop("file_key", DEFAULT_KEY)
    write_png(image, root, key)
    meta = make_image_row(file_key=key, **row_overrides)
    return ImageContext(meta, LocalStorage(root), peers=[meta])
