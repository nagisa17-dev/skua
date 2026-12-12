"""WD14 (SmilingWolf/wd-swinv2-tagger-v3) auto-captioning for `pipeline dataset import`.

Unlike `captions.py` (which derives an exact caption from this pipeline's own known
generation `vars`), an externally imported image has no such ground truth - a tagger is
the only way to get a caption at all. ONNX + `onnxruntime` CPU inference, gated behind
the same `[train]`-extra guard as every other ML import in this package (`embed.py`'s
`load_clip_embedder`, `trainer.py`'s subprocess launch): `onnxruntime` is added to the
`[train]` extra deliberately, and NOT relied on transitively via `[ocr]`'s own
`rapidocr-onnxruntime` - the two extras are independent, and this module must keep
working (or fail with the standard extra-missing message) whether or not `[ocr]` is
installed.

Asset resolution mirrors `qc/checks/face.py`'s YuNet idiom exactly: a pinned URL, a
pinned sha256 verified on every resolution (not just at download time), a size floor
that rejects an obviously truncated download before it's even hashed, and an atomic
temp-file-then-`os.replace` write so a killed download never leaves a corrupt file in
the cache. Two assets are needed here (`model.onnx` and `selected_tags.csv`), not one,
so the verify/download machinery is factored into `_resolve_asset` and shared - `face.py`
only ever had one asset to resolve, and duplicating its whole function twice, byte for
byte, would be the wrong kind of consistency.

Preprocessing (`_letterbox` / `_to_model_input`) follows the WD14 tagger family's own
published convention, confirmed against this exact model during development: a
`model.onnx` input of shape `[batch, 448, 448, 3]` (channels-last), pixels in **BGR**
order, **not** normalised (raw 0-255 floats), padded to a square white canvas before the
resize so a non-square source image never gets stretched. The `.onnx` graph already
ends in a sigmoid - `output` is `[batch, 10861]` scores in `[0, 1]` aligned 1:1 with
`selected_tags.csv` row order, no extra activation needed on this side.
"""

from __future__ import annotations

import csv
import hashlib
import os
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image as PILImage

from skua.errors import SkuaError
from skua.logging import get_logger
from skua.train._deps import require_train_extra

log = get_logger(__name__)

MODEL_FILENAME = "model.onnx"
TAGS_FILENAME = "selected_tags.csv"
MODEL_URL = "https://huggingface.co/SmilingWolf/wd-swinv2-tagger-v3/resolve/main/model.onnx"
TAGS_URL = "https://huggingface.co/SmilingWolf/wd-swinv2-tagger-v3/resolve/main/selected_tags.csv"

# Downloaded from the URLs above during development (2026-08-27) and hashed; verified on
# every resolution (see `_is_valid_cache`), not just at download time.
MODEL_SHA256 = "e6774bff34d43bd49f75a47db4ef217dce701c9847b546523eb85ff6dbba1db1"
MODEL_SIZE_BYTES = 467460978
# Floor used to reject an obviously-truncated download or a corrupt/poisoned cache file
# before even bothering to hash ~450MB of it.
MIN_MODEL_BYTES = 400_000_000

TAGS_SHA256 = "298633d94d0031d2081c0893f29c82eab7f0df00b08483ba8f29d1e979441217"
TAGS_SIZE_BYTES = 308468
MIN_TAGS_BYTES = 100_000

# <data_root>/.cache/models/wd-swinv2-tagger-v3/ - a sibling of face.py's own
# .cache/models/<file>.onnx, under its own subdirectory since this asset is two files,
# not one.
CACHE_DIRNAME = Path("wd-swinv2-tagger-v3")
# model.onnx is ~450MB; face.py's 30s default (sized for a 232KB asset) is nowhere near
# enough headroom for that over a slow connection.
DOWNLOAD_TIMEOUT_S = 300.0

# selected_tags.csv's `category` column (see the WD14/danbooru tagger family convention):
# 0 = general tags, 4 = character tags, 9 = rating tags (always excluded - a caption
# describing content rating is not a style-LoRA training tag).
CATEGORY_GENERAL = 0
CATEGORY_CHARACTER = 4
CATEGORY_RATING = 9

GENERAL_THRESHOLD = 0.35
CHARACTER_THRESHOLD = 0.75
TOP_K = 25
INPUT_SIZE = 448


# ------------------------------------------------------------------ asset resolution


def cache_dir(data_root: Path) -> Path:
    return Path(data_root) / ".cache" / "models" / CACHE_DIRNAME


def _build_client() -> httpx.Client:
    """Factory seam so tests can swap in an `httpx.MockTransport` - same pattern as
    `skua.qc.checks.face._build_client` / `skua.train.trainer._build_client`."""
    return httpx.Client(timeout=DOWNLOAD_TIMEOUT_S, follow_redirects=True)


def _is_valid_cache(path: Path, *, sha256: str, min_bytes: int) -> bool:
    try:
        if path.stat().st_size < min_bytes:
            return False
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return False
    return digest == sha256


def _download_asset(
    dest: Path, *, url: str, sha256: str, size_bytes: int, min_bytes: int, label: str
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with _build_client() as client:
            response = client.get(url)
            response.raise_for_status()
            content = response.content
    except httpx.HTTPError as exc:
        raise SkuaError(f"cannot download {label} from {url}: {exc}") from exc

    if len(content) < min_bytes:
        raise SkuaError(
            f"downloaded {label} is {len(content)} bytes, expected at least {min_bytes}"
        )
    if len(content) != size_bytes:
        log.warning(
            "tagger: downloaded asset size differs from the pinned reference size;"
            " relying on the sha256 check below",
            label=label,
            downloaded_bytes=len(content),
            expected_bytes=size_bytes,
        )
    digest = hashlib.sha256(content).hexdigest()
    if digest != sha256:
        raise SkuaError(
            f"{label} sha256 mismatch: got {digest}, expected {sha256}. The pinned URL"
            f" ({url}) served unexpected bytes; refusing to use it."
        )

    handle, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=".wd14_", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as fp:
            fp.write(content)
        os.replace(tmp_name, dest)
    finally:
        Path(tmp_name).unlink(missing_ok=True)


def _resolve_asset(
    data_root: Path,
    *,
    filename: str,
    url: str,
    sha256: str,
    size_bytes: int,
    min_bytes: int,
    label: str,
) -> Path:
    path = cache_dir(data_root) / filename
    if _is_valid_cache(path, sha256=sha256, min_bytes=min_bytes):
        return path
    _download_asset(
        path, url=url, sha256=sha256, size_bytes=size_bytes, min_bytes=min_bytes, label=label
    )
    if not _is_valid_cache(path, sha256=sha256, min_bytes=min_bytes):
        raise SkuaError(f"{label} failed post-download verification")
    return path


def resolve_model(data_root: Path) -> Path:
    """The verified local `model.onnx`, downloading once into the cache if needed."""
    return _resolve_asset(
        data_root,
        filename=MODEL_FILENAME,
        url=MODEL_URL,
        sha256=MODEL_SHA256,
        size_bytes=MODEL_SIZE_BYTES,
        min_bytes=MIN_MODEL_BYTES,
        label=MODEL_FILENAME,
    )


def resolve_tags(data_root: Path) -> Path:
    """The verified local `selected_tags.csv`, downloading once into the cache if needed."""
    return _resolve_asset(
        data_root,
        filename=TAGS_FILENAME,
        url=TAGS_URL,
        sha256=TAGS_SHA256,
        size_bytes=TAGS_SIZE_BYTES,
        min_bytes=MIN_TAGS_BYTES,
        label=TAGS_FILENAME,
    )


# ------------------------------------------------------------------ tags + selection


@dataclass(frozen=True)
class TagRow:
    """One `selected_tags.csv` row, in model-output order - `scores[i]` is this tag's
    score iff `tags[i]` is this `TagRow`."""

    name: str
    category: int


def load_tag_rows(path: Path) -> list[TagRow]:
    """`selected_tags.csv` -> `TagRow`s, in file order (== the model's output order)."""
    rows: list[TagRow] = []
    with Path(path).open(newline="", encoding="utf-8") as fp:
        for record in csv.DictReader(fp):
            rows.append(TagRow(name=record["name"], category=int(record["category"])))
    return rows


def select_tags(
    scores: Sequence[float],
    tags: Sequence[TagRow],
    *,
    general_threshold: float = GENERAL_THRESHOLD,
    character_threshold: float = CHARACTER_THRESHOLD,
    top_k: int = TOP_K,
) -> list[str]:
    """General tags (category 0) scoring `>= general_threshold`, plus character tags
    (category 4) scoring `>= character_threshold`; rating tags (category 9) and anything
    else are always excluded. Sorted by score descending, capped at `top_k`.
    """
    if len(scores) != len(tags):
        raise SkuaError(f"tagger returned {len(scores)} scores for {len(tags)} tags")
    thresholds = {CATEGORY_GENERAL: general_threshold, CATEGORY_CHARACTER: character_threshold}
    candidates: list[tuple[str, float]] = []
    for row, score in zip(tags, scores, strict=True):
        threshold = thresholds.get(row.category)
        score_f = float(score)
        if threshold is not None and score_f >= threshold:
            candidates.append((row.name, score_f))
    candidates.sort(key=lambda item: item[1], reverse=True)
    return [name for name, _ in candidates[:top_k]]


def build_caption(trigger: str, tags: Sequence[str]) -> str:
    """`"TRIGGER, tag1, tag2, ..."` - the trigger is always token 0, matching
    `captions.py::derive_caption`'s own contract for the synthetic-dataset path. A tag
    list with nothing in it still produces a valid caption: just the trigger, no
    trailing comma."""
    parts = [trigger, *(tag for tag in tags if tag)]
    return ", ".join(parts)


# ------------------------------------------------------------------ preprocessing


def flatten_to_rgb(image: PILImage.Image) -> PILImage.Image:
    """Alpha-composite `image` onto an opaque white background, then flatten to RGB -
    the upstream WD14 tagger family's own convention for anything with transparency.
    Plain `.convert("RGB")` on an RGBA/LA/transparent-palette source does NOT do this:
    it just discards the alpha channel and keeps whatever RGB values sat underneath it,
    which for most editors/exporters is undefined/black, not white - silently shifting
    every transparent pixel into a training-relevant color the model was never meant to
    see. A source with no transparency is returned as a plain RGB convert, unchanged.
    """
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = PILImage.new("RGBA", rgba.size, (255, 255, 255, 255))
        return PILImage.alpha_composite(background, rgba).convert("RGB")
    return image.convert("RGB")


def _letterbox(image: PILImage.Image, size: int) -> PILImage.Image:
    """`image` padded onto a white square canvas (centered) then resized to
    `size`x`size`. The pad step is what preserves aspect ratio - the resize that follows
    only ever scales a square, so it can never stretch/distort the source image."""
    rgb = flatten_to_rgb(image)
    width, height = rgb.size
    max_dim = max(width, height)
    canvas = PILImage.new("RGB", (max_dim, max_dim), (255, 255, 255))
    canvas.paste(rgb, ((max_dim - width) // 2, (max_dim - height) // 2))
    if max_dim != size:
        canvas = canvas.resize((size, size), PILImage.Resampling.BICUBIC)
    return canvas


def _to_model_input(image: PILImage.Image, size: int = INPUT_SIZE) -> np.ndarray:
    """`_letterbox` -> BGR `float32` array, values left at 0-255 (NOT normalised) -
    confirmed against the real `model.onnx` graph during development, which expects
    exactly this."""
    padded = _letterbox(image, size)
    array = np.asarray(padded, dtype=np.float32)
    return array[:, :, ::-1]  # RGB -> BGR


# ------------------------------------------------------------------ tagger


class WD14Tagger:
    """Runs the ONNX WD14 model. `session` is anything exposing onnxruntime's
    `InferenceSession.run(output_names, input_feed)` - real or a test stub - so
    inference is unit-testable without `onnxruntime` installed (see `load_tagger`,
    which is the only thing here that actually imports it)."""

    def __init__(
        self,
        session: Any,
        tags: Sequence[TagRow],
        *,
        input_name: str = "input",
        output_name: str = "output",
        input_size: int = INPUT_SIZE,
        general_threshold: float = GENERAL_THRESHOLD,
        character_threshold: float = CHARACTER_THRESHOLD,
        top_k: int = TOP_K,
    ) -> None:
        self._session = session
        self._tags = list(tags)
        self._input_name = input_name
        self._output_name = output_name
        self.input_size = input_size
        self.general_threshold = general_threshold
        self.character_threshold = character_threshold
        self.top_k = top_k

    def tag_image(self, image: PILImage.Image) -> list[str]:
        array = _to_model_input(image, self.input_size)
        batch = np.expand_dims(array, axis=0)
        (scores,) = self._session.run([self._output_name], {self._input_name: batch})
        return select_tags(
            scores[0],
            self._tags,
            general_threshold=self.general_threshold,
            character_threshold=self.character_threshold,
            top_k=self.top_k,
        )

    def tag_images(self, images: Sequence[PILImage.Image]) -> list[list[str]]:
        return [self.tag_image(image) for image in images]


def load_tagger(
    data_root: Path, *, session_factory: Callable[[str], Any] | None = None
) -> WD14Tagger:
    """Resolve both assets and build a `WD14Tagger` backed by a real onnxruntime CPU
    session. `session_factory`, when given, replaces `onnxruntime.InferenceSession`
    entirely (tests use this to avoid both the network and the [train] extra)."""
    require_train_extra("WD14 auto-captioning")

    model_path = resolve_model(data_root)
    tags_path = resolve_tags(data_root)
    tags = load_tag_rows(tags_path)

    if session_factory is not None:
        session = session_factory(str(model_path))
    else:
        import onnxruntime as ort

        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    return WD14Tagger(session, tags, input_name=input_name, output_name=output_name)
