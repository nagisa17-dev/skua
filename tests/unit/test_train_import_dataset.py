from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image as PILImage

from skua.errors import SkuaError
from skua.train import import_dataset

NOW = "2026-08-27T12:00:00.000000Z"


def _noise_image(seed: int, size: tuple[int, int] = (700, 700)) -> PILImage.Image:
    rng = np.random.default_rng(seed)
    array = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    return PILImage.fromarray(array, "RGB")


class _StubTagger:
    def __init__(self, tags: list[str] | None = None) -> None:
        self.tags = tags if tags is not None else ["1girl", "blue_eyes"]
        self.calls = 0

    def tag_image(self, image: PILImage.Image) -> list[str]:
        self.calls += 1
        return list(self.tags)


# ------------------------------------------------------------------ scan_source_images


def test_scan_is_non_recursive_and_only_supported_suffixes(tmp_path):
    _noise_image(1).save(tmp_path / "a.png")
    _noise_image(2).save(tmp_path / "b.jpg")
    (tmp_path / "notes.txt").write_text("not an image", encoding="utf-8")
    (tmp_path / "ignored.bmp").write_bytes(b"not scanned")
    nested = tmp_path / "nested"
    nested.mkdir()
    _noise_image(3).save(nested / "c.png")

    found = import_dataset.scan_source_images(tmp_path)
    assert [p.name for p in found] == ["a.png", "b.jpg"]


def test_scan_raises_on_a_missing_directory(tmp_path):
    with pytest.raises(SkuaError, match="does not exist"):
        import_dataset.scan_source_images(tmp_path / "nope")


# ------------------------------------------------------------------ plan_import: validation


def test_plan_import_rejects_an_undecodable_file(tmp_path):
    (tmp_path / "broken.png").write_bytes(b"not a real png")
    plan = import_dataset.plan_import(tmp_path, min_edge=8)
    assert plan.accepted == ()
    assert len(plan.rejected) == 1
    assert plan.rejected[0].source_path.name == "broken.png"
    assert "cannot decode" in plan.rejected[0].reason


def test_plan_import_rejects_images_below_min_edge(tmp_path):
    _noise_image(1, size=(100, 800)).save(tmp_path / "small.png")
    plan = import_dataset.plan_import(tmp_path, min_edge=640)
    assert plan.accepted == ()
    assert len(plan.rejected) == 1
    assert "below --min-edge 640" in plan.rejected[0].reason
    assert "100x800" in plan.rejected[0].reason


def test_plan_import_accepts_an_image_exactly_at_min_edge(tmp_path):
    _noise_image(1, size=(640, 900)).save(tmp_path / "ok.png")
    plan = import_dataset.plan_import(tmp_path, min_edge=640)
    assert len(plan.accepted) == 1
    plan.accepted[0].image.close()


def test_plan_import_converts_accepted_images_to_rgb(tmp_path):
    # a palette-mode PNG - must come out convert()ed to "RGB"
    PILImage.new("P", (700, 700)).save(tmp_path / "palette.png")
    plan = import_dataset.plan_import(tmp_path, min_edge=8)
    assert len(plan.accepted) == 1
    assert plan.accepted[0].image.mode == "RGB"
    plan.accepted[0].image.close()


def test_plan_import_alpha_composites_a_transparent_png_onto_white(tmp_path):
    """A transparent source must not decode to garbage/black RGB - it composites onto
    white, matching the WD14 tagger's own expected input (spec: flatten_to_rgb)."""
    rgba = PILImage.new("RGBA", (700, 700), (0, 0, 0, 0))
    for x in range(350, 700):
        for y in range(700):
            rgba.putpixel((x, y), (10, 20, 30, 255))
    rgba.save(tmp_path / "transparent.png")

    plan = import_dataset.plan_import(tmp_path, min_edge=8)
    assert len(plan.accepted) == 1
    image = plan.accepted[0].image
    assert image.mode == "RGB"
    assert image.getpixel((0, 0)) == (255, 255, 255)  # transparent half -> white
    assert image.getpixel((699, 0)) == (10, 20, 30)  # opaque half -> unchanged
    image.close()


# ------------------------------------------------------------------ plan_import: dedupe


def test_plan_import_dedupes_an_exact_duplicate_and_the_earlier_file_wins(tmp_path):
    image = _noise_image(1)
    image.save(tmp_path / "a.png")
    image.save(tmp_path / "b.png")  # byte-identical content, later name

    plan = import_dataset.plan_import(tmp_path, min_edge=8)
    assert [item.source_path.name for item in plan.accepted] == ["a.png"]
    assert len(plan.rejected) == 1
    assert plan.rejected[0].source_path.name == "b.png"
    assert "near-duplicate of a.png" in plan.rejected[0].reason
    for item in plan.accepted:
        item.image.close()


def test_plan_import_keeps_two_genuinely_different_images(tmp_path):
    _noise_image(1).save(tmp_path / "a.png")
    _noise_image(2).save(tmp_path / "b.png")

    plan = import_dataset.plan_import(tmp_path, min_edge=8)
    assert {item.source_path.name for item in plan.accepted} == {"a.png", "b.png"}
    assert plan.rejected == ()
    for item in plan.accepted:
        item.image.close()


def test_plan_import_dedupes_a_near_duplicate_resave_not_just_byte_identical(tmp_path):
    """A downscale-then-upscale round trip is not byte-identical to the source but is
    still >= 0.95 pHash-similar - the dedupe threshold, not `==`, is what must catch it."""
    original = _noise_image(1)
    original.save(tmp_path / "a.png")
    original.resize((350, 350)).resize((700, 700)).save(tmp_path / "b_resave.png")

    plan = import_dataset.plan_import(tmp_path, min_edge=8)
    assert [item.source_path.name for item in plan.accepted] == ["a.png"]
    assert len(plan.rejected) == 1
    assert plan.rejected[0].source_path.name == "b_resave.png"
    for item in plan.accepted:
        item.image.close()


def test_plan_import_is_side_effect_free(tmp_path):
    _noise_image(1).save(tmp_path / "a.png")
    data_root = tmp_path / "data"
    plan = import_dataset.plan_import(tmp_path, min_edge=8)
    assert not data_root.exists()
    for item in plan.accepted:
        item.image.close()


# ------------------------------------------------------------------ write_import: layout + captions


def test_write_import_writes_png_images_and_trigger_first_captions(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    _noise_image(1).save(src / "photo1.jpg")
    _noise_image(2).save(src / "photo2.jpg")
    data_root = tmp_path / "data"

    plan = import_dataset.plan_import(src, min_edge=8)
    tagger = _StubTagger(["1girl", "blue_eyes"])
    result = import_dataset.write_import(
        plan, name="mystyle", trigger="mytrigger", data_root=data_root, tagger=tagger, now=NOW
    )

    assert result.image_dir == data_root / "train" / "mystyle" / "current" / "img"
    assert {p.name for p in result.image_dir.iterdir()} == {
        "mystyle_0001.png",
        "mystyle_0002.png",
    }
    assert {p.suffix for p in result.image_dir.iterdir()} == {".png"}
    assert {p.suffix for p in result.caption_dir.iterdir()} == {".txt"}

    caption = (result.caption_dir / "mystyle_0001.txt").read_text(encoding="utf-8")
    assert caption == "mytrigger, 1girl, blue_eyes"
    assert caption.startswith("mytrigger, ")
    assert tagger.calls == 2


def test_write_import_manifest_schema(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    _noise_image(1).save(src / "photo1.jpg")
    data_root = tmp_path / "data"

    plan = import_dataset.plan_import(src, min_edge=8)
    result = import_dataset.write_import(
        plan,
        name="mystyle",
        trigger="mytrigger",
        data_root=data_root,
        tagger=_StubTagger(["tagA"]),
        now=NOW,
    )

    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["name"] == "mystyle"
    assert manifest["trigger"] == "mytrigger"
    assert manifest["source_dir"] == str(src)
    assert manifest["created_at"] == NOW
    assert manifest["count"] == 1

    row = manifest["images"][0]
    assert row["file"] == "mystyle_0001.png"
    assert row["source_filename"] == "photo1.jpg"
    assert isinstance(row["phash"], str) and len(row["phash"]) == 16
    assert row["tags"] == ["tagA"]
    assert row["tag_count"] == 1
    assert row["imported_at"] == NOW


def test_write_import_raises_when_nothing_was_accepted(tmp_path):
    plan = import_dataset.ImportPlan(accepted=(), rejected=())
    with pytest.raises(SkuaError, match="nothing to write"):
        import_dataset.write_import(
            plan,
            name="mystyle",
            trigger="t",
            data_root=tmp_path,
            tagger=_StubTagger(),
            now=NOW,
        )


def test_write_import_closes_every_accepted_image(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    _noise_image(1).save(src / "photo1.jpg")
    plan = import_dataset.plan_import(src, min_edge=8)
    import_dataset.write_import(
        plan,
        name="mystyle",
        trigger="t",
        data_root=tmp_path / "data",
        tagger=_StubTagger(),
        now=NOW,
    )
    # PIL raises ValueError on any operation against a closed image.
    with pytest.raises(ValueError, match="closed"):
        plan.accepted[0].image.load()


def test_write_import_leaves_no_tmp_or_bak_directory_on_success(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    _noise_image(1).save(src / "photo1.jpg")
    plan = import_dataset.plan_import(src, min_edge=8)
    result = import_dataset.write_import(
        plan,
        name="mystyle",
        trigger="t",
        data_root=tmp_path / "data",
        tagger=_StubTagger(),
        now=NOW,
    )
    assert sorted(p.name for p in result.root.iterdir()) == ["current"]


def test_write_import_a_second_run_replaces_the_first_atomically(tmp_path):
    """The `current/` swap is a replace, not a merge - re-importing must not accumulate
    files from the previous run, matching `export_dataset`'s own contract."""
    src = tmp_path / "src"
    src.mkdir()
    _noise_image(1).save(src / "photo1.jpg")
    data_root = tmp_path / "data"

    plan1 = import_dataset.plan_import(src, min_edge=8)
    import_dataset.write_import(
        plan1, name="mystyle", trigger="t", data_root=data_root, tagger=_StubTagger(), now=NOW
    )

    src2 = tmp_path / "src2"
    src2.mkdir()
    _noise_image(2).save(src2 / "only.jpg")
    plan2 = import_dataset.plan_import(src2, min_edge=8)
    result2 = import_dataset.write_import(
        plan2, name="mystyle", trigger="t", data_root=data_root, tagger=_StubTagger(), now=NOW
    )

    assert {p.name for p in result2.image_dir.iterdir()} == {"mystyle_0001.png"}
    manifest = json.loads(result2.manifest_path.read_text(encoding="utf-8"))
    assert manifest["images"][0]["source_filename"] == "only.jpg"


# ------------------------------------------------------------------ import_dataset (plan + write)


def test_import_dataset_end_to_end(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    _noise_image(1).save(src / "photo1.jpg")
    data_root = tmp_path / "data"

    result = import_dataset.import_dataset(
        src,
        name="mystyle",
        trigger="mytrigger",
        data_root=data_root,
        tagger=_StubTagger(["tagA"]),
        min_edge=8,
        now=NOW,
    )
    assert result.image_dir.is_dir()
    assert len(list(result.image_dir.iterdir())) == 1


def test_import_dataset_raises_when_everything_was_rejected(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    _noise_image(1, size=(10, 10)).save(src / "tiny.png")
    with pytest.raises(SkuaError, match="nothing to import"):
        import_dataset.import_dataset(
            src,
            name="mystyle",
            trigger="t",
            data_root=tmp_path / "data",
            tagger=_StubTagger(),
            min_edge=640,
            now=NOW,
        )


# ------------------------------------------------------------------ dataset_root reuse


def test_dataset_root_is_data_root_train_name(tmp_path):
    assert import_dataset.dataset_root(tmp_path, "mystyle") == tmp_path / "train" / "mystyle"


def test_dataset_root_default_name_matches_export_dataset_default(tmp_path):
    from skua.train.export_dataset import DATASET_DIRNAME

    assert import_dataset.dataset_root(tmp_path) == tmp_path / "train" / DATASET_DIRNAME
