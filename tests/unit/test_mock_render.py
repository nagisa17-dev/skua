from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from skua.comfy.mock.render import render_png


def _array(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def _laplacian_var(data: bytes) -> float:
    gray = np.asarray(Image.open(io.BytesIO(data)).convert("L"), dtype=np.float64)
    kernel_sum = (
        -4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
    )
    return float(kernel_sum.var())


def test_same_seed_gives_identical_bytes():
    assert render_png(42, 256, 256) == render_png(42, 256, 256)


def test_different_seeds_differ():
    assert render_png(42, 256, 256) != render_png(43, 256, 256)


def test_output_is_a_png_of_the_requested_size():
    image = Image.open(io.BytesIO(render_png(1, 320, 448)))
    assert image.format == "PNG"
    assert image.size == (320, 448)


def test_sharp_render_has_high_laplacian_variance():
    assert _laplacian_var(render_png(7, 512, 512)) > 100.0


def test_blurry_render_has_low_laplacian_variance():
    assert _laplacian_var(render_png(7, 512, 512, blurry=True)) < 100.0


def test_dup_of_seed_reproduces_the_other_image():
    assert render_png(999, 256, 256, dup_of_seed=42) == render_png(42, 256, 256)


def test_no_face_changes_the_centre_region():
    with_face = _array(render_png(5, 256, 256))
    without = _array(render_png(5, 256, 256, no_face=True))
    assert not np.array_equal(with_face, without)


@pytest.mark.parametrize("size", [(64, 64), (1024, 1536)])
def test_renders_at_extreme_sizes(size):
    width, height = size
    image = Image.open(io.BytesIO(render_png(3, width, height)))
    assert image.size == (width, height)
