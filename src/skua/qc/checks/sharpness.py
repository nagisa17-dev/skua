"""Laplacian-variance sharpness, measured on a normalised center crop.

`cv2.Laplacian(...).var()` scales with resolution and is dragged down by out-of-focus
background at the frame edges, so a raw whole-image variance is not comparable between a
1024x1024 and a 1024x1536 render.  We downscale the long edge to
`normalize_long_edge` (never upscale) and measure the centered square crop.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import cv2
import numpy as np

from skua.qc.base import CheckOutcome, ImageContext, register_check


@register_check
class SharpnessCheck:
    name: ClassVar[str] = "sharpness"

    def __init__(self) -> None:
        self.min_laplacian_var = 100.0
        self.normalize_long_edge = 1024

    def configure(self, cfg: Mapping[str, Any]) -> None:
        self.min_laplacian_var = float(cfg.get("min_laplacian_var", 100.0))
        self.normalize_long_edge = int(cfg.get("normalize_long_edge", 1024))

    def _normalized(self, gray: np.ndarray) -> tuple[np.ndarray, float]:
        height, width = gray.shape[:2]
        scale = min(1.0, self.normalize_long_edge / max(height, width))
        if scale < 1.0:
            gray = cv2.resize(
                gray,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        height, width = gray.shape[:2]
        side = min(height, width)
        top = (height - side) // 2
        left = (width - side) // 2
        return gray[top : top + side, left : left + side], scale

    def run(self, ctx: ImageContext) -> CheckOutcome:
        crop, scale = self._normalized(ctx.gray)
        variance = float(cv2.Laplacian(crop, cv2.CV_64F).var())
        detail: dict[str, Any] = {
            "laplacian_var": round(variance, 3),
            "measured_on": [int(crop.shape[1]), int(crop.shape[0])],
            "scale": round(scale, 4),
            "normalize_long_edge": self.normalize_long_edge,
        }
        if variance < self.min_laplacian_var:
            detail["reason"] = "below min_laplacian_var"
            return CheckOutcome.failure(
                self.name, score=variance, threshold=self.min_laplacian_var, detail=detail
            )
        return CheckOutcome.ok(
            self.name, score=variance, threshold=self.min_laplacian_var, detail=detail
        )
