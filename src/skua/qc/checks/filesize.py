"""File size band.  The lower bound is the cheap detector for black frames, truncated
writes and 'the sampler produced nothing' - a 1024x1024 PNG of real content never
compresses below ~80KB."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

from skua.qc.base import CheckOutcome, ImageContext, register_check


@register_check
class FilesizeCheck:
    name: ClassVar[str] = "filesize"

    def __init__(self) -> None:
        self.min_bytes = 81_920
        self.max_bytes = 26_214_400

    def configure(self, cfg: Mapping[str, Any]) -> None:
        self.min_bytes = int(cfg.get("min_bytes", 81_920))
        self.max_bytes = int(cfg.get("max_bytes", 26_214_400))

    def run(self, ctx: ImageContext) -> CheckOutcome:
        size = len(ctx.data)
        detail: dict[str, Any] = {
            "bytes": size,
            "min_bytes": self.min_bytes,
            "max_bytes": self.max_bytes,
        }
        score = float(size)
        threshold = float(self.min_bytes)

        if size < self.min_bytes:
            detail["reason"] = "below min_bytes"
            return CheckOutcome.failure(self.name, score=score, threshold=threshold, detail=detail)
        if size > self.max_bytes:
            detail["reason"] = "above max_bytes"
            return CheckOutcome.failure(self.name, score=score, threshold=threshold, detail=detail)
        return CheckOutcome.ok(self.name, score=score, threshold=threshold, detail=detail)
