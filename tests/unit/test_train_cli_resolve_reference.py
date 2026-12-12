from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image as PILImage

from skua import config as config_mod
from skua.config import load_config
from skua.db.engine import connect
from skua.db.repo import Repo
from skua.errors import SkuaError
from skua.runtime import Runtime
from skua.storage.local import LocalStorage
from skua.train.captions import CHARACTER
from skua.train.cli import _resolve_reference

_IMAGE_DEFAULTS = {
    "model": "sd_xl_base_1.0.safetensors",
    "prompt": "char01, 1girl",
    "vars_json": "{}",
    "seed": 1,
    "cfg": 6.0,
    "steps": 4,
    "sampler": "dpmpp_2m",
    "width": 1024,
    "height": 1024,
}


def _build_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, reference_image: str = ""
) -> Runtime:
    """A real (SQLite + LocalStorage) Runtime, isolated from any real config on disk -
    `_resolve_reference` is exercised directly, not through the CLI, so this builds just
    enough of `open_runtime`'s wiring for it to have something to query."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config_mod, "USER_CONFIG_PATH", tmp_path / "user" / "config.toml")
    data_root = tmp_path / "data"
    data_root.mkdir(parents=True, exist_ok=True)
    db_path = data_root / "skua.db"
    config = load_config(
        overrides={
            "paths": {"data_root": str(data_root), "db_path": str(db_path)},
            "train": {"reference_image": reference_image},
        }
    )
    conn = connect(config.paths.db_path)
    return Runtime(
        config=config, conn=conn, repo=Repo(conn), storage=LocalStorage(config.paths.data_root)
    )


def _make_image(
    rt: Runtime, *, status: str, created_at: str, file_key: str, write_file: bool = True
) -> str:
    """Insert one image row at `status`/`created_at`, bypassing the transition state
    machine (irrelevant to what `_resolve_reference` queries) so the fixture can place a
    row directly at e.g. 'exported' without walking every legal intermediate state."""
    batch = rt.repo.create_batch(
        f"batch-{created_at}", None, "{}", f"hash-{file_key}", "sdxl_txt2img", 1
    )
    rt.repo.insert_planned_images(
        [
            {
                **_IMAGE_DEFAULTS,
                "batch_id": batch.id,
                "seq": 1,
                "character": CHARACTER,
                "file_key": file_key,
                "created_at": created_at,
            }
        ]
    )
    row = rt.repo.images(batch_id=batch.id)[0]
    rt.conn.execute("UPDATE images SET status = ? WHERE id = ?", (status, row.id))
    rt.conn.commit()
    if write_file:
        path = rt.storage.local_path(file_key)
        path.parent.mkdir(parents=True, exist_ok=True)
        PILImage.new("RGB", (8, 8)).save(path)
    return row.id


def test_configured_path_hit(tmp_path, monkeypatch):
    ref = tmp_path / "ref.png"
    PILImage.new("RGB", (8, 8)).save(ref)
    rt = _build_runtime(tmp_path, monkeypatch, reference_image=str(ref))
    try:
        result = _resolve_reference(rt)
        assert result.path == ref
        assert result.image_id is None  # not resolved through a DB row
        assert result.unreviewed is False
    finally:
        rt.conn.close()


def test_configured_path_missing_raises(tmp_path, monkeypatch):
    rt = _build_runtime(tmp_path, monkeypatch, reference_image=str(tmp_path / "nope.png"))
    try:
        with pytest.raises(SkuaError, match="does not exist"):
            _resolve_reference(rt)
    finally:
        rt.conn.close()


def test_tiered_fallback_picks_exported_over_a_newer_unreviewed_candidate(tmp_path, monkeypatch):
    """The blocking fix: an exported/published image always wins over qc_pass/
    qc_auto_pass, even when the unreviewed candidate is newer - otherwise the in-flight
    candidate pool this run is about to curate could become its own identity anchor."""
    rt = _build_runtime(tmp_path, monkeypatch)
    try:
        old_id = _make_image(
            rt,
            status="exported",
            created_at="2026-01-01T00:00:00.000000Z",
            file_key="generated/old.png",
        )
        _make_image(
            rt,
            status="qc_auto_pass",
            created_at="2026-06-01T00:00:00.000000Z",
            file_key="generated/new.png",
        )
        result = _resolve_reference(rt)
        assert result.path == rt.storage.local_path("generated/old.png")
        assert result.image_id == old_id
        assert result.unreviewed is False
    finally:
        rt.conn.close()


def test_falls_back_to_an_unreviewed_candidate_when_nothing_is_exported(tmp_path, monkeypatch):
    """Second tier still works on its own - just as a last resort, once no
    exported/published image exists at all. I4: the result is flagged `unreviewed` so
    the caller can exclude it from its own candidate pool and stamp the manifest."""
    rt = _build_runtime(tmp_path, monkeypatch)
    try:
        only_id = _make_image(
            rt,
            status="qc_auto_pass",
            created_at="2026-06-01T00:00:00.000000Z",
            file_key="generated/only.png",
        )
        result = _resolve_reference(rt)
        assert result.path == rt.storage.local_path("generated/only.png")
        assert result.image_id == only_id
        assert result.unreviewed is True
    finally:
        rt.conn.close()


def test_nothing_anywhere_raises(tmp_path, monkeypatch):
    rt = _build_runtime(tmp_path, monkeypatch)
    try:
        with pytest.raises(SkuaError, match="no reference image"):
            _resolve_reference(rt)
    finally:
        rt.conn.close()
