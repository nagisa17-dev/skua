from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import piexif
import piexif.helper
from PIL.PngImagePlugin import PngInfo

from skua.config import Config
from skua.db.models import Batch, Image
from skua.errors import SpecError

_GRADE_ORDER = ["general", "premium"]


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def build_sidecar(image: Image, batch: Batch, config: Config) -> dict[str, Any]:
    sidecar: dict[str, Any] = {
        "id": image.id,
        "character": image.character,
        "style": image.style,
        "content_grade": image.content_grade,
        "model": image.model,
        "loras": json.loads(image.lora_json),
        "seed": image.seed,
        "cfg": image.cfg,
        "steps": image.steps,
        "sampler": image.sampler,
        "resolution": image.resolution,
        "qc_score": image.qc_score,
        "batch": batch.name,
        "created_at": image.created_at,
        "exported_at": _now_iso(),
    }

    threshold = config.export.strip_prompt_when_grade_above
    strip = _GRADE_ORDER.index(image.content_grade) > _GRADE_ORDER.index(threshold)
    if not strip:
        sidecar["prompt"] = image.prompt
        sidecar["negative_prompt"] = image.negative_prompt

    return sidecar


def _compat_parameters_string(sidecar: dict[str, Any]) -> str:
    prompt = sidecar.get("prompt", "")
    negative = sidecar.get("negative_prompt", "")
    return (
        f"{prompt}\n"
        f"Negative prompt: {negative}\n"
        f"Steps: {sidecar.get('steps')}, Sampler: {sidecar.get('sampler')}, "
        f"CFG scale: {sidecar.get('cfg')}, Seed: {sidecar.get('seed')}, "
        f"Size: {sidecar.get('resolution')}"
    )


def embed_kwargs(fmt: str, sidecar: dict[str, Any]) -> dict[str, Any]:
    payload = json.dumps(sidecar, sort_keys=True)
    normalized = "jpeg" if fmt == "jpg" else fmt

    if normalized == "png":
        pnginfo = PngInfo()
        pnginfo.add_text("skua:meta", payload)
        pnginfo.add_text("parameters", _compat_parameters_string(sidecar))
        return {"pnginfo": pnginfo}

    if normalized in ("jpeg", "webp"):
        exif_dict: dict[str, Any] = {"0th": {}, "Exif": {}, "GPS": {}, "1st": {}, "thumbnail": None}
        exif_dict["Exif"][piexif.ExifIFD.UserComment] = piexif.helper.UserComment.dump(
            payload, encoding="unicode"
        )
        exif_bytes = piexif.dump(exif_dict)
        return {"exif": exif_bytes}

    raise SpecError(f"unsupported export format: {fmt}")
