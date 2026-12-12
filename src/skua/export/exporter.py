"""Batch export: encode qc_pass images to a delivery format and hand them off.

The JSON sidecar is written unconditionally alongside every export (spec §8: the
sidecar is authoritative provenance, not an optional convenience) — only embedding
the same metadata into the image file itself is configurable, via `embed_metadata`.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from PIL import Image as PILImage

from skua.config import Config
from skua.db.repo import Repo
from skua.errors import SkuaError
from skua.export.metadata import build_sidecar, embed_kwargs
from skua.logging import get_logger
from skua.storage.base import Storage
from skua.storage.paths import exported_key, image_filename

log = get_logger(__name__)

_PILLOW_FORMAT = {"png": "PNG", "jpg": "JPEG", "jpeg": "JPEG", "webp": "WEBP"}
_CONTENT_TYPE = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
}


@dataclass(frozen=True)
class ExportReport:
    exported: int
    skipped: int
    failed: int = 0


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def export_batch(
    repo: Repo,
    storage: Storage,
    batch_id: str,
    config: Config,
    fmt: str | None = None,
    quality: int | None = None,
    max_edge: int | None = None,
) -> ExportReport:
    batch = repo.get_batch(batch_id)
    if batch is None:
        raise SkuaError(f"batch not found: {batch_id}")

    resolved_fmt = (fmt or config.export.format).lower()
    if resolved_fmt not in _PILLOW_FORMAT:
        raise SkuaError(f"unsupported export format: {resolved_fmt}")
    resolved_quality = quality if quality is not None else config.export.quality
    resolved_max_edge = max_edge if max_edge is not None else config.export.max_edge
    ext = "jpg" if resolved_fmt == "jpeg" else resolved_fmt

    images = repo.images(batch_id=batch_id, status="qc_pass")
    exported = 0
    skipped = 0
    failed = 0

    for image in images:
        if image.file_key is None:
            skipped += 1
            continue

        # A single corrupt/unreadable source image must not sink the rest of the
        # batch: open/convert/encode/write is wrapped as one unit per image, and a
        # failure anywhere in it is logged and counted, not raised - matching the
        # per-image resilience pattern `storage.sync` and the QC engine already use.
        try:
            source_bytes = storage.read(image.file_key)
            pil_img: PILImage.Image = PILImage.open(io.BytesIO(source_bytes))
            if resolved_fmt in ("jpg", "jpeg"):
                # JPEG has no alpha channel; PNG/WebP keep the source mode (alpha intact).
                pil_img = pil_img.convert("RGB")

            if resolved_max_edge and resolved_max_edge > 0:
                width, height = pil_img.size
                long_edge = max(width, height)
                if long_edge > resolved_max_edge:
                    scale = resolved_max_edge / long_edge
                    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
                    pil_img = pil_img.resize(new_size, PILImage.Resampling.LANCZOS)

            filename = image_filename(
                image.character, batch.created_at, batch.id, image.seq, image.seed, ext=ext
            )
            dest_key = exported_key(batch.created_at, image.character, filename)

            sidecar = build_sidecar(image, batch, config)
            sidecar["filename"] = filename

            save_kwargs: dict[str, Any] = {}
            if config.export.embed_metadata:
                save_kwargs.update(embed_kwargs(resolved_fmt, sidecar))
            pillow_format = _PILLOW_FORMAT[resolved_fmt]
            if pillow_format in ("JPEG", "WEBP"):
                save_kwargs["quality"] = resolved_quality

            buf = io.BytesIO()
            pil_img.save(buf, format=pillow_format, **save_kwargs)
            storage.write(
                dest_key, buf.getvalue(), content_type=_CONTENT_TYPE[resolved_fmt], overwrite=True
            )

            storage.write(
                f"{dest_key}.json",
                json.dumps(sidecar, indent=2, sort_keys=True).encode("utf-8"),
                content_type="application/json",
                overwrite=True,
            )

            repo.transition(
                image.id,
                allowed_from={"qc_pass"},
                to="exported",
                actor="export",
                export_key=dest_key,
                exported_at=_now_iso(),
            )
        except Exception as exc:
            failed += 1
            log.warning(
                "export: image failed to export; skipping it and continuing the batch",
                image_id=image.id,
                file_key=image.file_key,
                error=str(exc),
            )
            continue
        exported += 1

    return ExportReport(exported=exported, skipped=skipped, failed=failed)
