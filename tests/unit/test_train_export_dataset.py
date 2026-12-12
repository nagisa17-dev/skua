from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image as PILImage

from skua.errors import SkuaError
from skua.storage.local import LocalStorage
from skua.train.captions import INSTANCE_PROMPT
from skua.train.curate import Candidate, CurationReport, Selection
from skua.train.export_dataset import dataset_root, export_dataset

NOW = "2026-08-25T12:00:00.000000Z"


@pytest.fixture
def storage(tmp_path) -> LocalStorage:
    root = tmp_path / "data"
    for index in range(3):
        key_dir = root / "generated" / "2026" / "08" / "B"
        key_dir.mkdir(parents=True, exist_ok=True)
        PILImage.new("RGB", (32, 32), (index * 40, 10, 10)).save(
            key_dir / f"char01-blue-eyes_20260825_bbbbbb_000{index + 1}_500000{index}.png"
        )
    return LocalStorage(root)


def _selection(index: int, similarity: float) -> Selection:
    name = f"char01-blue-eyes_20260825_bbbbbb_000{index + 1}_500000{index}.png"
    return Selection(
        candidate=Candidate(
            image_id=f"IMAGE{index}",
            file_key=f"generated/2026/08/B/{name}",
            seed=5000000 + index,
            prompt="char01, blue eyes, 1girl, solo, long black hair, white blouse",
            variables={
                "character": "char01, blue eyes",
                "hair": "long black hair",
                "outfit": "white blouse and navy pleated skirt",
                "setting": "plain seamless studio backdrop",
                "pose": "standing, hands at sides, looking at camera",
                "lighting": "soft key light with gentle fill",
                "angle": "waist-up framing, eye level",
            },
            phash=f"{index:016x}",
            embedding=(1.0, 0.0),
        ),
        similarity=similarity,
    )


def _report(count: int = 3) -> CurationReport:
    return CurationReport(
        selected=tuple(_selection(i, 0.9 - i / 100) for i in range(count)),
        rejected=(),
        target_count=count,
        identity_min=0.60,
        near_dup_max=0.92,
    )


def test_layout_images_only_in_img_captions_in_a_sibling_dir(tmp_path, storage):
    root = dataset_root(Path(storage.root))
    result = export_dataset(
        _report(), storage=storage, root=root, instance_prompt=INSTANCE_PROMPT, now=NOW
    )

    assert result.image_dir == root / "current" / "img"
    assert result.caption_dir == root / "current" / "captions"
    assert result.count == 3
    # THE load-bearing assertion: diffusers 0.40.0's --instance_data_dir branch does
    # `Image.open(path) for path in Path(dir).iterdir()`, so a single .txt in img/
    # crashes training with UnidentifiedImageError.
    assert {p.suffix for p in result.image_dir.iterdir()} == {".png"}
    assert {p.suffix for p in result.caption_dir.iterdir()} == {".txt"}


def test_captions_share_the_image_stem(tmp_path, storage):
    root = dataset_root(Path(storage.root))
    result = export_dataset(
        _report(), storage=storage, root=root, instance_prompt=INSTANCE_PROMPT, now=NOW
    )
    stems = {p.stem for p in result.image_dir.iterdir()}
    assert {p.stem for p in result.caption_dir.iterdir()} == stems


def test_caption_content_is_the_derived_caption(tmp_path, storage):
    root = dataset_root(Path(storage.root))
    result = export_dataset(
        _report(1), storage=storage, root=root, instance_prompt=INSTANCE_PROMPT, now=NOW
    )
    text = next(result.caption_dir.iterdir()).read_text(encoding="utf-8")
    assert text == (
        "char01, 1girl, long black hair, blue eyes, "
        "white blouse and navy pleated skirt, plain seamless studio backdrop, "
        "standing, hands at sides, looking at camera, soft key light with gentle fill, "
        "photorealistic"
    )


def test_images_are_copied_byte_for_byte(tmp_path, storage):
    root = dataset_root(Path(storage.root))
    result = export_dataset(
        _report(1), storage=storage, root=root, instance_prompt=INSTANCE_PROMPT, now=NOW
    )
    copied = next(result.image_dir.iterdir())
    original = storage.local_path("generated/2026/08/B/" + copied.name)
    assert copied.read_bytes() == original.read_bytes()


def test_manifest_schema(tmp_path, storage):
    root = dataset_root(Path(storage.root))
    result = export_dataset(
        _report(), storage=storage, root=root, instance_prompt=INSTANCE_PROMPT, now=NOW
    )
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["version"] == 1
    assert manifest["character"] == "char01, blue eyes"
    assert manifest["trigger"] == "char01"
    assert manifest["instance_prompt"] == INSTANCE_PROMPT
    assert manifest["caption_mode"] == "instance_prompt"
    assert manifest["created_at"] == NOW
    assert manifest["count"] == 3
    assert manifest["identity_min"] == 0.60
    assert manifest["near_dup_max"] == 0.92
    first = manifest["images"][0]
    assert set(first) == {
        "image_id",
        "file_name",
        "file_key",
        "seed",
        "prompt",
        "caption",
        "similarity",
        "selected_at",
    }
    assert first["selected_at"] == NOW
    assert first["image_id"] == "IMAGE0"
    assert first["seed"] == 5000000
    assert first["similarity"] == 0.9
    assert manifest["reference_unreviewed"] is False  # default


def test_manifest_stamps_reference_unreviewed_when_asked(tmp_path, storage):
    """I4: a dataset curated against an unreviewed (qc_pass/qc_auto_pass) reference
    image must be identifiable from the manifest alone."""
    root = dataset_root(Path(storage.root))
    result = export_dataset(
        _report(1),
        storage=storage,
        root=root,
        instance_prompt=INSTANCE_PROMPT,
        now=NOW,
        reference_unreviewed=True,
    )
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["reference_unreviewed"] is True


def test_manifest_order_matches_selection_order(tmp_path, storage):
    root = dataset_root(Path(storage.root))
    result = export_dataset(
        _report(), storage=storage, root=root, instance_prompt=INSTANCE_PROMPT, now=NOW
    )
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert [row["image_id"] for row in manifest["images"]] == ["IMAGE0", "IMAGE1", "IMAGE2"]


def test_re_export_replaces_stale_files(tmp_path, storage):
    root = dataset_root(Path(storage.root))
    export_dataset(_report(3), storage=storage, root=root, instance_prompt=INSTANCE_PROMPT, now=NOW)
    stale = root / "current" / "img" / "stale.png"
    assert stale.exists() is False
    PILImage.new("RGB", (8, 8)).save(stale)
    result = export_dataset(
        _report(2), storage=storage, root=root, instance_prompt=INSTANCE_PROMPT, now=NOW
    )
    assert result.count == 2
    assert len(list(result.image_dir.iterdir())) == 2
    assert not stale.exists()


def test_export_of_an_empty_selection_is_refused(tmp_path, storage):
    root = dataset_root(Path(storage.root))
    empty = CurationReport(
        selected=(), rejected=(), target_count=110, identity_min=0.6, near_dup_max=0.92
    )
    with pytest.raises(SkuaError, match="no images"):
        export_dataset(empty, storage=storage, root=root, instance_prompt=INSTANCE_PROMPT, now=NOW)


def test_missing_source_file_is_a_clear_error(tmp_path, storage):
    root = dataset_root(Path(storage.root))
    broken = _report(1)
    gone = Selection(
        candidate=Candidate(
            image_id="X",
            file_key="generated/2026/08/B/nope.png",
            seed=1,
            prompt="p",
            variables={},
            phash=None,
            embedding=(1.0, 0.0),
        ),
        similarity=0.9,
    )
    report = CurationReport(
        selected=(*broken.selected, gone),
        rejected=(),
        target_count=2,
        identity_min=0.6,
        near_dup_max=0.92,
    )
    with pytest.raises(SkuaError, match=r"nope\.png"):
        export_dataset(report, storage=storage, root=root, instance_prompt=INSTANCE_PROMPT, now=NOW)


def test_dataset_root_shape():
    assert dataset_root(Path("/tmp/data")) == Path("/tmp/data/train/char01_lora")


# ---------------------------------------------------------------- M2: non-destructive-atomic


def test_export_leaves_no_tmp_or_bak_directories_behind(tmp_path, storage):
    root = dataset_root(Path(storage.root))
    export_dataset(_report(3), storage=storage, root=root, instance_prompt=INSTANCE_PROMPT, now=NOW)
    export_dataset(_report(2), storage=storage, root=root, instance_prompt=INSTANCE_PROMPT, now=NOW)
    assert {p.name for p in root.iterdir()} == {"current"}
    assert {p.name for p in (root / "current").iterdir()} == {"img", "captions", "manifest.json"}


def test_a_crash_mid_copy_leaves_the_previous_export_fully_intact(tmp_path, storage, monkeypatch):
    """M2: export builds the entire new current/ tree under current.tmp/ before
    touching the live current/ at all - a failure partway through the copy loop must
    never leave current/ missing or half-written."""
    root = dataset_root(Path(storage.root))
    first = export_dataset(
        _report(3), storage=storage, root=root, instance_prompt=INSTANCE_PROMPT, now=NOW
    )
    original_names = {p.name for p in first.image_dir.iterdir()}
    original_manifest = first.manifest_path.read_text(encoding="utf-8")

    import shutil as shutil_module

    real_copy2 = shutil_module.copy2
    calls = {"n": 0}

    def flaky_copy2(src: object, dst: object, *a: object, **kw: object) -> object:
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("simulated crash mid-copy")
        return real_copy2(src, dst, *a, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(shutil_module, "copy2", flaky_copy2)

    with pytest.raises(OSError, match="simulated crash mid-copy"):
        export_dataset(
            _report(3), storage=storage, root=root, instance_prompt=INSTANCE_PROMPT, now="LATER"
        )

    # The live set is byte-for-byte the previous, complete export - not a mix, not gone.
    # The crash happened before the swap (still inside the current.tmp/ build loop), so
    # current/ was never touched: no .bak was ever created either.
    assert {p.name for p in first.image_dir.iterdir()} == original_names
    assert first.manifest_path.read_text(encoding="utf-8") == original_manifest
    assert not (root / "current.bak").exists()

    # The half-built current.tmp/ from the failed attempt is harmless debris - the next
    # export's _fresh_dir() wipes it before rebuilding.
    retry = export_dataset(
        _report(2), storage=storage, root=root, instance_prompt=INSTANCE_PROMPT, now="RETRY"
    )
    assert retry.count == 2
    assert not (root / "current.tmp").exists()


def test_a_stale_tmp_leftover_from_an_earlier_crash_does_not_corrupt_the_next_export(
    tmp_path, storage
):
    root = dataset_root(Path(storage.root))
    export_dataset(_report(3), storage=storage, root=root, instance_prompt=INSTANCE_PROMPT, now=NOW)
    stale_tmp = root / "current.tmp"
    stale_tmp.mkdir()
    (stale_tmp / "leftover.png").write_bytes(b"stale")

    result = export_dataset(
        _report(2), storage=storage, root=root, instance_prompt=INSTANCE_PROMPT, now=NOW
    )
    assert result.count == 2
    names = {p.name for p in result.image_dir.iterdir()}
    assert "leftover.png" not in names
    assert len(names) == 2


def test_export_never_touches_sibling_output_dir(tmp_path, storage):
    """output/ (written by `pipeline lora train`, not export) sits next to current/
    under dataset_root - the single-directory swap must never rename, move or delete
    it, even across a re-export."""
    root = dataset_root(Path(storage.root))
    export_dataset(_report(3), storage=storage, root=root, instance_prompt=INSTANCE_PROMPT, now=NOW)
    output_dir = root / "output"
    output_dir.mkdir()
    (output_dir / "checkpoint-300").mkdir()
    (output_dir / "checkpoint-300" / "sentinel.bin").write_bytes(b"real training state")

    export_dataset(_report(2), storage=storage, root=root, instance_prompt=INSTANCE_PROMPT, now=NOW)

    assert (output_dir / "checkpoint-300" / "sentinel.bin").read_bytes() == b"real training state"


def test_swap_in_replaces_the_live_tree_in_a_single_call(tmp_path):
    from skua.train.export_dataset import _swap_in

    live = tmp_path / "current"
    live.mkdir()
    (live / "old.txt").write_text("old")
    tmp = tmp_path / "current.tmp"
    tmp.mkdir()
    (tmp / "new.txt").write_text("new")
    bak = tmp_path / "current.bak"

    _swap_in(tmp, live, bak)

    assert (live / "new.txt").read_text() == "new"
    assert not (live / "old.txt").exists()
    assert not tmp.exists()
    # The old tree is preserved at .bak until the caller deletes it - export_dataset
    # itself does this immediately after _swap_in returns.
    assert (bak / "old.txt").read_text() == "old"


def test_swap_in_manual_step_by_step_never_produces_a_mixed_tree(tmp_path):
    """Kill-window simulation (M2 residual): replicate _swap_in's two renames by hand
    and assert the tree is always fully-old or fully-new at every observable point -
    never a mix of old and new files, even at the single instant between the renames
    when nothing is live at all."""
    live = tmp_path / "current"
    live.mkdir()
    (live / "old.txt").write_text("old")
    (live / "old2.txt").write_text("old2")
    tmp = tmp_path / "current.tmp"
    tmp.mkdir()
    (tmp / "new.txt").write_text("new")
    bak = tmp_path / "current.bak"

    # Step 1 of _swap_in: old -> .bak. Simulates a kill landing right after this line
    # but before the next rename.
    live.rename(bak)
    assert not live.exists()  # nothing live - not a mix of old and new, just absent
    assert {p.name for p in bak.iterdir()} == {"old.txt", "old2.txt"}  # old tree intact
    assert {p.name for p in tmp.iterdir()} == {"new.txt"}  # new tree untouched at .tmp

    # A human/script recovering from that exact kill has two options, both of which
    # land on a *complete* tree, never a mix:
    #   (a) restore the old tree:      bak.rename(live)
    #   (b) finish the interrupted swap (what a retried export_dataset call does):
    tmp.rename(live)
    assert {p.name for p in live.iterdir()} == {"new.txt"}  # fully-new, not a mix
    assert not tmp.exists()
