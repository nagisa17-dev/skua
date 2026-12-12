from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image as PILImage

from skua.train import embed


class StubEmbedder:
    """Deterministic stand-in for CLIP: embeds the mean RGB of the image, normalised.

    Enough to exercise crop/fallback/batching without the [train] extra, and stable
    enough that curation tests can predict the ordering it produces.
    """

    dimension = 3

    def __init__(self) -> None:
        self.calls: list[int] = []

    def embed_images(self, images):
        self.calls.append(len(images))
        out = []
        for image in images:
            arr = np.asarray(image.convert("RGB"), dtype=np.float64)
            vec = arr.reshape(-1, 3).mean(axis=0)
            norm = float(np.linalg.norm(vec)) or 1.0
            out.append(tuple(float(v / norm) for v in vec))
        return out


def _write_png(path, colour, size=(64, 64)):
    PILImage.new("RGB", size, colour).save(path)
    return path


def test_cosine_of_identical_vectors_is_one():
    assert embed.cosine((1.0, 0.0), (1.0, 0.0)) == pytest.approx(1.0)


def test_cosine_is_scale_invariant():
    assert embed.cosine((3.0, 4.0), (6.0, 8.0)) == pytest.approx(1.0)


def test_cosine_of_orthogonal_vectors_is_zero():
    assert embed.cosine((1.0, 0.0), (0.0, 1.0)) == pytest.approx(0.0)


def test_cosine_of_a_zero_vector_is_zero_not_nan():
    value = embed.cosine((0.0, 0.0), (1.0, 0.0))
    assert value == 0.0 and not math.isnan(value)


def test_cosine_rejects_mismatched_dimensions():
    with pytest.raises(ValueError, match="dimension"):
        embed.cosine((1.0, 0.0), (1.0, 0.0, 0.0))


def test_centroid_is_the_normalised_mean():
    result = embed.centroid([(1.0, 0.0), (0.0, 1.0)])
    assert result == pytest.approx((0.7071067811865475, 0.7071067811865475))


def test_centroid_of_nothing_raises():
    with pytest.raises(ValueError, match="at least one"):
        embed.centroid([])


def test_face_crop_returns_none_without_a_detector():
    bgr = np.zeros((64, 64, 3), dtype=np.uint8)
    assert embed.face_crop(bgr, None) is None


def test_face_crop_expands_the_box_and_clamps_to_the_frame():
    class Detector:
        def setInputSize(self, size): ...  # noqa: N802 - OpenCV's own casing
        def detect(self, bgr):
            # one 40x40 face at the very top-left corner, score last
            return 1, np.array([[0.0, 0.0, 40.0, 40.0, *([0.0] * 10), 0.99]])

    bgr = np.zeros((100, 100, 3), dtype=np.uint8)
    crop = embed.face_crop(bgr, Detector(), margin=0.5)
    # 40px box + 50% margin each side = 20px pad, clamped at 0 -> rows/cols 0..60
    assert crop is not None
    assert crop.shape[:2] == (60, 60)


def test_face_crop_picks_the_largest_face():
    class Detector:
        def setInputSize(self, size): ...  # noqa: N802
        def detect(self, bgr):
            return 2, np.array(
                [
                    [0.0, 0.0, 20.0, 20.0, *([0.0] * 10), 0.99],
                    [40.0, 40.0, 50.0, 50.0, *([0.0] * 10), 0.98],
                ]
            )

    bgr = np.zeros((100, 100, 3), dtype=np.uint8)
    crop = embed.face_crop(bgr, Detector(), margin=0.0)
    assert crop is not None and crop.shape[:2] == (50, 50)


def test_face_crop_falls_back_to_the_whole_image_when_the_crop_is_too_small():
    """A detected face whose expanded crop is still under `MIN_CROP_PX` (a handful of
    pixels of face, mostly upsampling noise once CLIP resizes it to 224x224) is treated
    the same as no detection - the canonical "tiny bbox" case."""

    class Detector:
        def setInputSize(self, size): ...  # noqa: N802
        def detect(self, bgr):
            return 1, np.array([[0.0, 0.0, 10.0, 10.0, *([0.0] * 10), 0.99]])

    bgr = np.zeros((100, 100, 3), dtype=np.uint8)
    assert embed.face_crop(bgr, Detector(), margin=0.0) is None


def test_face_crop_returns_none_when_nothing_is_detected():
    class Detector:
        def setInputSize(self, size): ...  # noqa: N802
        def detect(self, bgr):
            return 0, None

    assert embed.face_crop(np.zeros((64, 64, 3), dtype=np.uint8), Detector()) is None


def test_face_crop_survives_a_detector_that_raises():
    class Detector:
        def setInputSize(self, size): ...  # noqa: N802
        def detect(self, bgr):
            raise RuntimeError("opencv exploded")

    assert embed.face_crop(np.zeros((64, 64, 3), dtype=np.uint8), Detector()) is None


def test_embed_files_batches_and_preserves_order(tmp_path):
    paths = [
        _write_png(tmp_path / "a.png", (255, 0, 0)),
        _write_png(tmp_path / "b.png", (0, 255, 0)),
        _write_png(tmp_path / "c.png", (0, 0, 255)),
    ]
    stub = StubEmbedder()
    vectors = embed.embed_files(paths, stub, batch_size=2)
    assert stub.calls == [2, 1]
    assert vectors[0] == pytest.approx((1.0, 0.0, 0.0))
    assert vectors[1] == pytest.approx((0.0, 1.0, 0.0))
    assert vectors[2] == pytest.approx((0.0, 0.0, 1.0))


def test_embed_files_defers_to_the_embedders_own_batch_size_by_default(tmp_path):
    class SizedStub(StubEmbedder):
        batch_size = 2

    paths = [
        _write_png(tmp_path / "a.png", (255, 0, 0)),
        _write_png(tmp_path / "b.png", (0, 255, 0)),
        _write_png(tmp_path / "c.png", (0, 0, 255)),
    ]
    stub = SizedStub()
    embed.embed_files(paths, stub)
    assert stub.calls == [2, 1]


def test_embed_files_explicit_batch_size_overrides_the_embedders_own(tmp_path):
    class SizedStub(StubEmbedder):
        batch_size = 2

    paths = [
        _write_png(tmp_path / "a.png", (255, 0, 0)),
        _write_png(tmp_path / "b.png", (0, 255, 0)),
        _write_png(tmp_path / "c.png", (0, 0, 255)),
    ]
    stub = SizedStub()
    embed.embed_files(paths, stub, batch_size=1)
    assert stub.calls == [1, 1, 1]


def test_embed_files_falls_back_to_the_whole_image_when_no_face_is_found(tmp_path):
    class Detector:
        def setInputSize(self, size): ...  # noqa: N802
        def detect(self, bgr):
            return 0, None

    path = _write_png(tmp_path / "a.png", (255, 0, 0))
    vectors = embed.embed_files([path], StubEmbedder(), detector=Detector())
    assert vectors[0] == pytest.approx((1.0, 0.0, 0.0))


def test_embed_files_rejects_an_unreadable_file(tmp_path):
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not a png")
    with pytest.raises(Exception):  # noqa: B017 - cv2/PIL decode failures aren't one type
        embed.embed_files([broken], StubEmbedder())


def test_load_clip_embedder_requires_the_extra(monkeypatch):
    from skua.errors import SkuaError
    from skua.train import _deps

    monkeypatch.setattr(_deps, "TRAIN_MODULES", ("definitely_not_installed_xyz",))
    with pytest.raises(SkuaError, match="uv sync --extra train"):
        embed.load_clip_embedder("openai/clip-vit-base-patch32")


_MISSING_EXTRA = bool(__import__("skua.train._deps", fromlist=["x"]).missing_train_modules())


@pytest.mark.slow
@pytest.mark.skipif(_MISSING_EXTRA, reason="the [train] extra is not installed")
def test_real_clip_scores_the_same_image_higher_than_a_different_one(tmp_path):
    """Guards the transformers-5 `.pooler_output` change: if get_image_features starts
    returning something else again, this is what catches it."""
    red = _write_png(tmp_path / "red.png", (200, 30, 30), size=(224, 224))
    red2 = _write_png(tmp_path / "red2.png", (198, 32, 28), size=(224, 224))
    blue = _write_png(tmp_path / "blue.png", (30, 30, 200), size=(224, 224))

    embedder = embed.load_clip_embedder("openai/clip-vit-base-patch32")
    assert embedder.dimension == 512
    vectors = embed.embed_files([red, red2, blue], embedder)
    assert all(len(vector) == 512 for vector in vectors)
    assert embed.cosine(vectors[0], vectors[1]) > embed.cosine(vectors[0], vectors[2])
