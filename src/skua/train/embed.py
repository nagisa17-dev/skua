"""CLIP ViT-B/32 image embeddings over YuNet face crops (design spec §1.2, risk row 3).

Why crop first: CLIP on a full 1024x1024 portrait scores *style and composition* as much
as identity - two different faces in the same studio setup with the same outfit come out
more similar than the same face in a studio shot and a street shot. Cropping to the face
(with margin, so hairline and jaw survive) is what makes the cosine score actually mean
"is this the same character". The design spec calls this out explicitly as the mitigation
for "CLIP similarity measures style, not face". When detection fails the whole image is
used - a slightly noisier score beats dropping a candidate on the floor.

The detector is the *same* YuNet model the `face` QC check already downloads, cached in
the same place, resolved through `skua.qc.checks.face.resolve_model` - one asset, one
sha256, one cache, whether it is QC or curation asking.

[train] isolation: torch/transformers are imported inside `load_clip_embedder` only.
Everything else here (cropping, batching, cosine, centroid) runs on numpy/cv2/Pillow,
which are core dependencies, so the whole module is unit-testable against a stub
embedder without the extra installed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from PIL import Image as PILImage

from skua.errors import SkuaError
from skua.logging import get_logger
from skua.qc.checks.face import resolve_model
from skua.train._deps import require_train_extra

log = get_logger(__name__)

Vector = tuple[float, ...]

DEFAULT_BATCH_SIZE = 16
# YuNet's reference construction size; overridden per image via setInputSize().
_CREATE_INPUT_SIZE = (320, 320)
_NMS_THRESHOLD = 0.3
_TOP_K = 50
_SCORE_THRESHOLD = 0.6
# Below this many pixels on either side, a "detected" crop is unreliable as a CLIP input
# (a handful of pixels of face at CLIP's 224x224 resize is mostly upsampling noise) - treat
# it the same as no detection and fall back to the whole image, rather than feeding CLIP a
# crop that is more resize artifact than face.
MIN_CROP_PX = 48


class ImageEmbedder(Protocol):
    """Anything that turns PIL images into unit-length vectors, in input order."""

    dimension: int

    def embed_images(self, images: Sequence[PILImage.Image]) -> list[Vector]: ...


def cosine(a: Vector, b: Vector) -> float:
    """Cosine similarity. A zero vector scores 0.0 rather than producing a NaN."""
    if len(a) != len(b):
        raise ValueError(f"dimension mismatch: {len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(dot / (norm_a * norm_b))


def centroid(vectors: Sequence[Vector]) -> Vector:
    """Normalised mean of `vectors` - the dataset's identity anchor (spec §3)."""
    if not vectors:
        raise ValueError("centroid needs at least one vector")
    width = len(vectors[0])
    if any(len(vector) != width for vector in vectors):
        raise ValueError("centroid needs vectors of a single dimension")
    mean = [sum(vector[i] for vector in vectors) / len(vectors) for i in range(width)]
    norm = math.sqrt(sum(value * value for value in mean))
    if norm == 0.0:
        return tuple(mean)
    return tuple(value / norm for value in mean)


def open_face_detector(model_path: str = "") -> Any | None:
    """Build one YuNet detector, or `None` if the model/detector is unavailable.

    Never raises: a missing model must degrade curation to whole-image embeddings with a
    warning, exactly like `FaceCheck` degrades to a non-blocking skip - it must not abort
    a dataset build.
    """
    try:
        resolved = resolve_model(model_path)
    except Exception as exc:
        log.warning("curate: YuNet model unavailable, embedding whole images", error=str(exc))
        return None
    try:
        return cv2.FaceDetectorYN.create(
            str(resolved),
            "",
            _CREATE_INPUT_SIZE,
            score_threshold=_SCORE_THRESHOLD,
            nms_threshold=_NMS_THRESHOLD,
            top_k=_TOP_K,
        )
    except Exception as exc:
        log.warning("curate: YuNet detector construction failed", error=str(exc))
        return None


def face_crop(bgr: np.ndarray, detector: Any, *, margin: float = 0.35) -> np.ndarray | None:
    """Largest detected face, expanded by `margin` on each side and clamped to the frame.

    `None` means "no usable face" (no detector, nothing detected, or the detector threw) -
    the caller falls back to the whole image.
    """
    if detector is None:
        return None
    height, width = bgr.shape[:2]
    try:
        detector.setInputSize((width, height))
        _, faces = detector.detect(bgr)
    except Exception as exc:
        log.warning("curate: face detection failed, using the whole image", error=str(exc))
        return None
    if faces is None or len(faces) == 0:
        return None

    best = max(faces, key=lambda row: float(row[2]) * float(row[3]))
    x, y, box_w, box_h = (float(value) for value in best[0:4])
    pad_x, pad_y = box_w * margin, box_h * margin
    x0 = max(0, round(x - pad_x))
    y0 = max(0, round(y - pad_y))
    x1 = min(width, round(x + box_w + pad_x))
    y1 = min(height, round(y + box_h + pad_y))
    if x1 - x0 < MIN_CROP_PX or y1 - y0 < MIN_CROP_PX:
        return None
    return bgr[y0:y1, x0:x1]


def load_for_embedding(path: Path, detector: Any | None, *, margin: float = 0.35) -> PILImage.Image:
    """Decode one file and return the RGB region CLIP should see (face crop, else all)."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SkuaError(f"cannot decode image for embedding: {path}")
    region = face_crop(bgr, detector, margin=margin)
    if region is None:
        region = bgr
    return PILImage.fromarray(cv2.cvtColor(region, cv2.COLOR_BGR2RGB))


def embed_files(
    paths: Sequence[Path],
    embedder: ImageEmbedder,
    *,
    detector: Any | None = None,
    margin: float = 0.35,
    batch_size: int | None = None,
) -> list[Vector]:
    """Embed every path, in order. Batched so a 280-image pool is a handful of forwards.

    `batch_size=None` (the default) defers to the embedder's own `.batch_size` when it has
    one (`ClipEmbedder` does - the size `load_clip_embedder` was configured with), falling
    back to `DEFAULT_BATCH_SIZE` for an embedder that doesn't declare one (e.g. the stub
    used in tests). An explicit `batch_size` always wins, mainly so tests can pin a small
    chunk size independent of whatever the embedder itself carries.
    """
    effective_batch_size = (
        batch_size
        if batch_size is not None
        else getattr(embedder, "batch_size", DEFAULT_BATCH_SIZE)
    )
    vectors: list[Vector] = []
    for start in range(0, len(paths), effective_batch_size):
        chunk = paths[start : start + effective_batch_size]
        images = [load_for_embedding(path, detector, margin=margin) for path in chunk]
        try:
            vectors.extend(embedder.embed_images(images))
        finally:
            for image in images:
                image.close()
    if len(vectors) != len(paths):
        raise SkuaError(f"embedder returned {len(vectors)} vectors for {len(paths)} images")
    return vectors


class ClipEmbedder:
    """`transformers` CLIP wrapped to the `ImageEmbedder` protocol.

    transformers 5.x note: `CLIPModel.get_image_features` is decorated `@can_return_tuple`
    and returns a `BaseModelOutputWithPooling` whose `.pooler_output` holds the projected
    embedding - it is NOT the bare tensor transformers 4.x returned. The `getattr` below
    keeps this correct on both majors.
    """

    def __init__(
        self, model: Any, processor: Any, *, dimension: int, batch_size: int = DEFAULT_BATCH_SIZE
    ) -> None:
        self._model = model
        self._processor = processor
        self.dimension = dimension
        self.batch_size = batch_size

    def embed_images(self, images: Sequence[PILImage.Image]) -> list[Vector]:
        import torch

        if not images:
            return []
        inputs = self._processor(images=list(images), return_tensors="pt")
        with torch.inference_mode():
            output = self._model.get_image_features(pixel_values=inputs["pixel_values"])
        features = getattr(output, "pooler_output", output)
        normalised = features / features.norm(p=2, dim=-1, keepdim=True)
        return [tuple(float(value) for value in row) for row in normalised.cpu().tolist()]


def load_clip_embedder(model_id: str, *, batch_size: int = DEFAULT_BATCH_SIZE) -> ClipEmbedder:
    """Load CLIP on CPU. Deliberately not MPS: this is a few hundred forward passes on
    224x224 crops, the transfer overhead dominates, and keeping it off the GPU means a
    dataset build can run while a training job holds MPS memory."""
    require_train_extra("CLIP image embedding")
    from transformers import CLIPImageProcessor, CLIPModel

    model = CLIPModel.from_pretrained(model_id)
    model.eval()
    processor = CLIPImageProcessor.from_pretrained(model_id)
    projection_dim = model.config.projection_dim
    if projection_dim is None:
        raise SkuaError(f"{model_id} config has no projection_dim")
    return ClipEmbedder(model, processor, dimension=int(projection_dim), batch_size=batch_size)
