"""Watermark / caption heuristic: text detected in the outer border band.

Off by default (spec decision 17) and behind the `[ocr]` extra.  Text in the middle of
the frame is usually printed on clothing and is fine; text hugging the border is a
watermark, a caption or a UI artefact, and is not fine.

Concurrency: unlike `FaceCheck` (per-call detector, cheap once the model is cached) or
`PhashCheck` (prepare-then-read-only), a RapidOCR/onnxruntime session is expensive
enough to build (ONNX graph load + session init) that constructing one per `run()`
call would dominate the check's cost. Instead one engine is built lazily on first use
and reused for the life of the check, guarded by `self._lock` so the `Check` protocol's
"one shared instance, called concurrently from multiple worker threads" contract holds:
every `run()` call - both the lazy construction and the actual inference call - happens
inside the lock, serializing OCR calls across threads rather than racing a shared,
not-guaranteed-thread-safe session.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from skua.qc.base import CheckOutcome, ImageContext, register_check

try:  # pragma: no cover - import shape depends on the installed extra
    from rapidocr_onnxruntime import RapidOCR
except ImportError:  # pragma: no cover
    RapidOCR = None

DEFAULT_MIN_AREA_RATIO = 0.005


@register_check
class OcrCheck:
    name: ClassVar[str] = "ocr"

    def __init__(self) -> None:
        self.min_confidence = 0.5
        self.border_ratio = 0.15
        self.min_area_ratio = DEFAULT_MIN_AREA_RATIO
        self._engine: Any | None = None
        self._lock = threading.Lock()

    def configure(self, cfg: Mapping[str, Any]) -> None:
        self.min_confidence = float(cfg.get("min_confidence", 0.5))
        self.border_ratio = float(cfg.get("border_ratio", 0.15))
        self.min_area_ratio = float(cfg.get("min_area_ratio", DEFAULT_MIN_AREA_RATIO))
        self._engine = None

    def _in_border(self, box: Sequence[Sequence[float]], width: int, height: int) -> bool:
        xs = [float(point[0]) for point in box]
        ys = [float(point[1]) for point in box]
        return (
            min(xs) < width * self.border_ratio
            or max(xs) > width * (1.0 - self.border_ratio)
            or min(ys) < height * self.border_ratio
            or max(ys) > height * (1.0 - self.border_ratio)
        )

    def run(self, ctx: ImageContext) -> CheckOutcome:
        if RapidOCR is None:
            return CheckOutcome.ok(
                self.name,
                score=0.0,
                threshold=self.min_area_ratio,
                detail={"skipped": "rapidocr-onnxruntime not installed"},
            )
        height, width = ctx.bgr.shape[:2]
        with self._lock:
            if self._engine is None:
                self._engine = RapidOCR()
            results, _ = self._engine(ctx.bgr)

        border_boxes: list[dict[str, Any]] = []
        border_area = 0.0

        for box, text, confidence in results or []:
            if float(confidence) <= self.min_confidence:
                continue
            if not self._in_border(box, width, height):
                continue
            xs = [float(point[0]) for point in box]
            ys = [float(point[1]) for point in box]
            area = (max(xs) - min(xs)) * (max(ys) - min(ys))
            border_area += area
            border_boxes.append(
                {
                    "text": str(text),
                    "confidence": round(float(confidence), 4),
                    "area_ratio": round(area / (width * height), 5),
                }
            )

        ratio = border_area / float(width * height)
        detail: dict[str, Any] = {
            "border_ratio": self.border_ratio,
            "border_text_area_ratio": round(ratio, 5),
            "border_boxes": border_boxes,
        }
        if ratio > self.min_area_ratio:
            detail["reason"] = "text detected in the border band"
            return CheckOutcome.failure(
                self.name, score=ratio, threshold=self.min_area_ratio, detail=detail
            )
        return CheckOutcome.ok(self.name, score=ratio, threshold=self.min_area_ratio, detail=detail)
