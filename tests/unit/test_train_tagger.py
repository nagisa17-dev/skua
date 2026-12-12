from __future__ import annotations

import hashlib
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image as PILImage

from skua.errors import SkuaError
from skua.train import tagger


def _tags() -> list[tagger.TagRow]:
    return [
        tagger.TagRow(name="1girl", category=tagger.CATEGORY_GENERAL),
        tagger.TagRow(name="blue_eyes", category=tagger.CATEGORY_GENERAL),
        tagger.TagRow(name="low_score", category=tagger.CATEGORY_GENERAL),
        tagger.TagRow(name="some_character", category=tagger.CATEGORY_CHARACTER),
        tagger.TagRow(name="weak_character", category=tagger.CATEGORY_CHARACTER),
        tagger.TagRow(name="explicit", category=tagger.CATEGORY_RATING),
    ]


# ------------------------------------------------------------------ select_tags


def test_select_tags_applies_the_general_threshold():
    scores = [0.9, 0.34, 0.0, 0.0, 0.0, 0.0]
    result = tagger.select_tags(scores, _tags())
    assert "1girl" in result
    assert "blue_eyes" not in result  # 0.34 < 0.35 general threshold


def test_select_tags_applies_the_character_threshold():
    scores = [0.0, 0.0, 0.0, 0.80, 0.74, 0.0]
    result = tagger.select_tags(scores, _tags())
    assert "some_character" in result
    assert "weak_character" not in result  # 0.74 < 0.75 character threshold


def test_select_tags_excludes_rating_tags_even_above_threshold():
    scores = [0.0, 0.0, 0.0, 0.0, 0.0, 0.99]
    result = tagger.select_tags(scores, _tags())
    assert result == []


def test_select_tags_sorts_by_score_descending():
    scores = [0.5, 0.9, 0.0, 0.0, 0.0, 0.0]
    result = tagger.select_tags(scores, _tags())
    assert result == ["blue_eyes", "1girl"]


def test_select_tags_caps_at_top_k():
    tags = [tagger.TagRow(name=f"tag{i}", category=tagger.CATEGORY_GENERAL) for i in range(40)]
    scores = [0.5 + i / 1000 for i in range(40)]
    result = tagger.select_tags(scores, tags, top_k=5)
    assert len(result) == 5
    # top_k picks the *highest*-scoring tags, not the first 5 in input order
    assert result == ["tag39", "tag38", "tag37", "tag36", "tag35"]


def test_select_tags_mismatched_lengths_raises():
    with pytest.raises(SkuaError, match="scores"):
        tagger.select_tags([0.1, 0.2], _tags())


# ------------------------------------------------------------------ build_caption


def test_build_caption_puts_the_trigger_first():
    assert tagger.build_caption("char01", ["1girl", "blue_eyes"]) == "char01, 1girl, blue_eyes"


def test_build_caption_with_no_tags_is_just_the_trigger():
    assert tagger.build_caption("char01", []) == "char01"


def test_build_caption_drops_empty_tag_strings():
    assert tagger.build_caption("char01", ["1girl", "", "blue_eyes"]) == "char01, 1girl, blue_eyes"


# ------------------------------------------------------------------ letterbox preprocessing


def test_letterbox_pads_a_wide_image_to_square_with_white():
    image = PILImage.new("RGB", (100, 40), (10, 20, 30))
    padded = tagger._letterbox(image, 100)
    assert padded.size == (100, 100)
    # the padded strip (top/bottom) must be pure white
    assert padded.getpixel((50, 5)) == (255, 255, 255)
    assert padded.getpixel((50, 95)) == (255, 255, 255)
    # the original content survives, centered
    assert padded.getpixel((50, 50)) == (10, 20, 30)


def test_letterbox_pads_a_tall_image_to_square_with_white():
    image = PILImage.new("RGB", (40, 100), (10, 20, 30))
    padded = tagger._letterbox(image, 100)
    assert padded.size == (100, 100)
    assert padded.getpixel((5, 50)) == (255, 255, 255)
    assert padded.getpixel((95, 50)) == (255, 255, 255)
    assert padded.getpixel((50, 50)) == (10, 20, 30)


def test_letterbox_preserves_aspect_ratio_of_the_content_region():
    # 200x100 source -> padded to 200x200 -> resized to 448x448: the *content* region
    # (originally the full frame) still spans the full width and is centered vertically,
    # scaled by the same factor on both axes.
    image = PILImage.new("RGB", (200, 100), (1, 2, 3))
    padded = tagger._letterbox(image, tagger.INPUT_SIZE)
    assert padded.size == (tagger.INPUT_SIZE, tagger.INPUT_SIZE)
    # content band: original 100px content out of 200px square -> half the resized frame
    top_of_content = padded.getpixel((tagger.INPUT_SIZE // 2, tagger.INPUT_SIZE // 4 + 2))
    assert top_of_content != (255, 255, 255)
    outside_content = padded.getpixel((tagger.INPUT_SIZE // 2, 2))
    assert outside_content == (255, 255, 255)


def test_letterbox_is_a_noop_resize_when_already_square_at_target_size():
    image = PILImage.new("RGB", (448, 448), (7, 8, 9))
    padded = tagger._letterbox(image, 448)
    assert padded.size == (448, 448)
    assert padded.getpixel((0, 0)) == (7, 8, 9)


def test_flatten_to_rgb_composites_transparent_regions_onto_white():
    image = PILImage.new("RGBA", (10, 10), (0, 0, 0, 0))  # fully transparent
    for x in range(5, 10):
        for y in range(10):
            image.putpixel((x, y), (10, 20, 30, 255))  # opaque half
    flattened = tagger.flatten_to_rgb(image)
    assert flattened.mode == "RGB"
    assert flattened.getpixel((0, 0)) == (255, 255, 255)  # transparent -> white
    assert flattened.getpixel((7, 0)) == (10, 20, 30)  # opaque -> unchanged


def test_flatten_to_rgb_partial_alpha_blends_toward_white():
    image = PILImage.new("RGBA", (4, 4), (0, 0, 0, 128))  # half-transparent black
    flattened = tagger.flatten_to_rgb(image)
    r, g, b = flattened.getpixel((0, 0))
    # blended halfway between black (0,0,0) and white (255,255,255)
    assert 100 < r < 160
    assert r == g == b


def test_flatten_to_rgb_is_a_plain_convert_for_opaque_sources():
    image = PILImage.new("RGB", (4, 4), (1, 2, 3))
    flattened = tagger.flatten_to_rgb(image)
    assert flattened.mode == "RGB"
    assert flattened.getpixel((0, 0)) == (1, 2, 3)


def test_letterbox_flattens_rgba_before_padding():
    image = PILImage.new("RGBA", (10, 4), (0, 0, 0, 0))
    padded = tagger._letterbox(image, 10)
    assert padded.mode == "RGB"
    assert padded.getpixel((0, 0)) == (255, 255, 255)


def test_to_model_input_is_bgr_not_normalised():
    image = PILImage.new("RGB", (8, 8), (10, 20, 30))
    array = tagger._to_model_input(image, size=8)
    assert array.shape == (8, 8, 3)
    assert array.dtype == np.float32
    # RGB (10, 20, 30) -> BGR (30, 20, 10), pixel values left at 0-255
    assert tuple(array[0, 0]) == (30.0, 20.0, 10.0)
    assert array.max() <= 255.0


# ------------------------------------------------------------------ WD14Tagger (stub session)


class _StubSession:
    """Minimal onnxruntime.InferenceSession stand-in - just enough for `tag_image`."""

    def __init__(self, scores: list[float]) -> None:
        self._scores = scores

    def run(self, output_names, input_feed):
        batch = next(iter(input_feed.values()))
        assert batch.shape == (1, tagger.INPUT_SIZE, tagger.INPUT_SIZE, 3)
        return [np.array([self._scores], dtype=np.float32)]


def test_wd14tagger_tag_image_runs_the_session_and_selects_tags():
    tags = _tags()
    scores = [0.9, 0.0, 0.0, 0.0, 0.0, 0.0]
    tg = tagger.WD14Tagger(_StubSession(scores), tags)
    image = PILImage.new("RGB", (64, 64), (1, 2, 3))
    assert tg.tag_image(image) == ["1girl"]


def test_wd14tagger_tag_images_batches_by_iterating():
    tags = _tags()
    tg = tagger.WD14Tagger(_StubSession([0.9, 0.0, 0.0, 0.0, 0.0, 0.0]), tags)
    images = [PILImage.new("RGB", (16, 16)) for _ in range(3)]
    result = tg.tag_images(images)
    assert result == [["1girl"], ["1girl"], ["1girl"]]


# ------------------------------------------------------------------ load_tag_rows


def test_load_tag_rows_parses_name_and_category(tmp_path):
    csv_path = tmp_path / "selected_tags.csv"
    csv_path.write_text(
        "tag_id,name,category,count\n1,1girl,0,100\n2,some_character,4,50\n3,explicit,9,10\n",
        encoding="utf-8",
    )
    rows = tagger.load_tag_rows(csv_path)
    assert rows == [
        tagger.TagRow(name="1girl", category=0),
        tagger.TagRow(name="some_character", category=4),
        tagger.TagRow(name="explicit", category=9),
    ]


# ------------------------------------------------------------------ asset download/cache


def test_model_and_tags_url_and_hash_are_pinned():
    assert tagger.MODEL_URL == (
        "https://huggingface.co/SmilingWolf/wd-swinv2-tagger-v3/resolve/main/model.onnx"
    )
    assert tagger.TAGS_URL == (
        "https://huggingface.co/SmilingWolf/wd-swinv2-tagger-v3/resolve/main/selected_tags.csv"
    )
    assert tagger.MODEL_SHA256 == (
        "e6774bff34d43bd49f75a47db4ef217dce701c9847b546523eb85ff6dbba1db1"
    )
    assert tagger.MODEL_SIZE_BYTES == 467460978
    assert tagger.TAGS_SHA256 == (
        "298633d94d0031d2081c0893f29c82eab7f0df00b08483ba8f29d1e979441217"
    )
    assert tagger.TAGS_SIZE_BYTES == 308468


def test_resolve_tags_downloads_verifies_and_caches(tmp_path, monkeypatch):
    payload = b"tag_id,name,category,count\n" + b"1,foo,0,1\n" * 50
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(tagger, "TAGS_SHA256", digest)
    monkeypatch.setattr(tagger, "TAGS_SIZE_BYTES", len(payload))
    monkeypatch.setattr(tagger, "MIN_TAGS_BYTES", 10)
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, content=payload)

    monkeypatch.setattr(
        tagger,
        "_build_client",
        lambda: httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True),
    )

    path = tagger.resolve_tags(tmp_path)
    assert path == tagger.cache_dir(tmp_path) / tagger.TAGS_FILENAME
    assert path.read_bytes() == payload
    assert len(calls) == 1

    tagger.resolve_tags(tmp_path)  # second call is served from cache
    assert len(calls) == 1


def test_resolve_model_rejects_wrong_content_and_leaves_no_file(tmp_path, monkeypatch):
    monkeypatch.setattr(tagger, "MIN_MODEL_BYTES", 1)
    monkeypatch.setattr(
        tagger,
        "_build_client",
        lambda: httpx.Client(
            transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"tampered")),
            follow_redirects=True,
        ),
    )
    with pytest.raises(SkuaError, match="sha256"):
        tagger.resolve_model(tmp_path)
    assert not (tagger.cache_dir(tmp_path) / tagger.MODEL_FILENAME).exists()


def test_resolve_asset_refetches_a_corrupt_cache(tmp_path, monkeypatch):
    payload = b"real payload\n" * 50
    monkeypatch.setattr(tagger, "TAGS_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(tagger, "TAGS_SIZE_BYTES", len(payload))
    monkeypatch.setattr(tagger, "MIN_TAGS_BYTES", 1)
    cache = tagger.cache_dir(tmp_path)
    cache.mkdir(parents=True)
    (cache / tagger.TAGS_FILENAME).write_bytes(b"poisoned")
    monkeypatch.setattr(
        tagger,
        "_build_client",
        lambda: httpx.Client(
            transport=httpx.MockTransport(lambda r: httpx.Response(200, content=payload)),
            follow_redirects=True,
        ),
    )
    assert tagger.resolve_tags(tmp_path).read_bytes() == payload


def test_download_below_min_bytes_raises_before_hashing(tmp_path, monkeypatch):
    monkeypatch.setattr(tagger, "MIN_TAGS_BYTES", 1_000_000)
    monkeypatch.setattr(
        tagger,
        "_build_client",
        lambda: httpx.Client(
            transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"short")),
            follow_redirects=True,
        ),
    )
    with pytest.raises(SkuaError, match="expected at least"):
        tagger.resolve_tags(tmp_path)


# ------------------------------------------------------------------ load_tagger


def test_load_tagger_requires_the_train_extra(monkeypatch):
    from skua.train import _deps

    monkeypatch.setattr(_deps, "TRAIN_MODULES", ("definitely_not_installed_xyz",))
    with pytest.raises(SkuaError, match="uv sync --extra train"):
        tagger.load_tagger(Path("/nonexistent"))


def test_load_tagger_uses_the_injected_session_factory(tmp_path, monkeypatch):
    from skua.train import _deps

    monkeypatch.setattr(_deps, "TRAIN_MODULES", ("sys",))

    tags_payload = "tag_id,name,category,count\n1,1girl,0,1\n"
    monkeypatch.setattr(tagger, "_is_valid_cache", lambda path, *, sha256, min_bytes: True)

    def fake_resolve_model(data_root):
        return tmp_path / "model.onnx"

    def fake_resolve_tags(data_root):
        path = tmp_path / "selected_tags.csv"
        path.write_text(tags_payload, encoding="utf-8")
        return path

    monkeypatch.setattr(tagger, "resolve_model", fake_resolve_model)
    monkeypatch.setattr(tagger, "resolve_tags", fake_resolve_tags)

    built_from: list[str] = []

    class _FakeSession:
        def get_inputs(self):
            class _Spec:
                name = "input"

            return [_Spec()]

        def get_outputs(self):
            class _Spec:
                name = "output"

            return [_Spec()]

    def session_factory(model_path: str):
        built_from.append(model_path)
        return _FakeSession()

    tg = tagger.load_tagger(tmp_path, session_factory=session_factory)
    assert built_from == [str(tmp_path / "model.onnx")]
    assert isinstance(tg, tagger.WD14Tagger)
    assert tg._input_name == "input"
    assert tg._output_name == "output"
