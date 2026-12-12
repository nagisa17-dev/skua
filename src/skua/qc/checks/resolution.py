"""Delivered resolution and aspect ratio versus what the batch planned."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

from skua.qc.base import CheckOutcome, ImageContext, register_check

DEFAULT_ASPECT_TOLERANCE = 0.02


@register_check
class ResolutionCheck:
    name: ClassVar[str] = "resolution"

    def __init__(self) -> None:
        self.min_width = 1024
        self.min_height = 1024
        self.aspect_tolerance = DEFAULT_ASPECT_TOLERANCE

    def configure(self, cfg: Mapping[str, Any]) -> None:
        self.min_width = int(cfg.get("min_width", 1024))
        self.min_height = int(cfg.get("min_height", 1024))
        self.aspect_tolerance = float(cfg.get("aspect_tolerance", DEFAULT_ASPECT_TOLERANCE))

    def run(self, ctx: ImageContext) -> CheckOutcome:
        width, height = ctx.pil.size
        declared_aspect = ctx.meta.width / ctx.meta.height
        actual_aspect = width / height
        aspect_error = abs(actual_aspect - declared_aspect) / declared_aspect

        detail: dict[str, Any] = {
            "width": width,
            "height": height,
            "declared": [ctx.meta.width, ctx.meta.height],
            "declared_aspect": round(declared_aspect, 6),
            "actual_aspect": round(actual_aspect, 6),
            "aspect_error": round(aspect_error, 6),
            "aspect_tolerance": self.aspect_tolerance,
        }
        score = float(min(width, height))
        threshold = float(min(self.min_width, self.min_height))

        if width < self.min_width or height < self.min_height:
            detail["reason"] = f"below minimum {self.min_width}x{self.min_height}"
            return CheckOutcome.failure(self.name, score=score, threshold=threshold, detail=detail)
        if aspect_error > self.aspect_tolerance:
            detail["reason"] = (
                f"aspect {actual_aspect:.4f} differs from declared {declared_aspect:.4f} "
                f"by {aspect_error:.2%}"
            )
            return CheckOutcome.failure(self.name, score=score, threshold=threshold, detail=detail)
        return CheckOutcome.ok(self.name, score=score, threshold=threshold, detail=detail)
