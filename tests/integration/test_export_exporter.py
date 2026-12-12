from __future__ import annotations

import io
import json
from datetime import UTC, datetime
from pathlib import Path

import piexif
from PIL import Image as PILImage
from ulid import ULID

from skua.config import load_config
from skua.db.engine import connect
from skua.db.repo import Repo
from skua.export.exporter import export_batch
from skua.storage.local import LocalStorage


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _make_batch_with_images(tmp_path: Path, content_grade: str = "general", mode: str = "RGB"):
    db_path = tmp_path / "skua.db"
    data_root = tmp_path / "data"
    conn = connect(db_path)
    repo = Repo(conn)
    batch = repo.create_batch(
        name="demo-batch",
        spec_path=None,
        spec_json="{}",
        spec_hash=str(ULID()),
        workflow_template="sdxl_txt2img",
        planned_count=3,
    )
    storage = LocalStorage(root=data_root)
    now = _now()
    image_ids = {}
    specs = [
        (1, "qc_pass", (1024, 1536)),
        (2, "qc_fix", (1024, 1024)),
        (3, "qc_reject", (1024, 1024)),
    ]
    for seq, status, size in specs:
        image_id = str(ULID())
        repo.insert_planned_images(
            [
                {
                    "id": image_id,
                    "batch_id": batch.id,
                    "seq": seq,
                    "status": "planned",
                    "character": "char01",
                    "style": "photorealistic",
                    "content_grade": content_grade,
                    "model": "juggernautXL_v9.safetensors",
                    "lora_json": "[]",
                    "prompt": "a photo",
                    "negative_prompt": "blurry",
                    "vars_json": "{}",
                    "seed": 1000 + seq,
                    "cfg": 6.0,
                    "steps": 28,
                    "sampler": "dpmpp_2m",
                    "scheduler": "karras",
                    "width": size[0],
                    "height": size[1],
                    "created_at": now,
                    "updated_at": now,
                }
            ]
        )
        key = f"generated/2026/08/{batch.id}/img_{seq}.png"
        buf = io.BytesIO()
        color = (10 * seq, 20, 30, 128) if mode == "RGBA" else (10 * seq, 20, 30)
        PILImage.new(mode, size, color=color).save(buf, format="PNG")
        storage.write(key, buf.getvalue(), content_type="image/png")
        conn.execute(
            "UPDATE images SET file_key=?, sha256=? WHERE id=?", (key, f"sha{seq}", image_id)
        )
        conn.commit()
        repo.transition(image_id, allowed_from={"planned"}, to="generating", actor="generate")
        repo.transition(image_id, allowed_from={"generating"}, to="generated", actor="generate")
        repo.transition(image_id, allowed_from={"generated"}, to="qc_auto_pass", actor="qc.engine")
        repo.transition(
            image_id,
            allowed_from={"qc_auto_pass"},
            to=status,
            actor="qc.review",
            qc_score=4,
            reviewed_at=now,
        )
        image_ids[seq] = image_id
    conn.close()
    return db_path, data_root, batch.id, image_ids


def test_export_batch_writes_files_metadata_and_sidecar(tmp_path: Path):
    db_path, data_root, batch_id, image_ids = _make_batch_with_images(tmp_path)
    conn = connect(db_path)
    repo = Repo(conn)
    storage = LocalStorage(root=data_root)
    config = load_config(
        overrides={
            "paths": {"data_root": str(data_root), "db_path": str(db_path)},
            "export": {"format": "webp", "quality": 90, "max_edge": 0},
        }
    )

    report = export_batch(repo, storage, batch_id, config)
    assert report.exported == 1
    assert report.skipped == 0

    pass_image = repo.get_image(image_ids[1])
    assert pass_image.status == "exported"
    assert pass_image.export_key is not None
    assert storage.exists(pass_image.export_key)
    assert storage.exists(f"{pass_image.export_key}.json")

    sidecar = json.loads(storage.read(f"{pass_image.export_key}.json"))
    assert sidecar["id"] == pass_image.id
    assert sidecar["character"] == "char01"

    exported_bytes = storage.read(pass_image.export_key)
    PILImage.open(io.BytesIO(exported_bytes))  # decodes without error

    exif_dict = piexif.load(exported_bytes)
    raw = exif_dict["Exif"][piexif.ExifIFD.UserComment]
    embedded = json.loads(piexif.helper.UserComment.load(raw))
    assert embedded == sidecar

    fix_image = repo.get_image(image_ids[2])
    reject_image = repo.get_image(image_ids[3])
    assert fix_image.export_key is None
    assert fix_image.status == "qc_fix"
    assert reject_image.export_key is None
    assert reject_image.status == "qc_reject"

    conn.close()


def test_export_batch_is_idempotent_on_rerun(tmp_path: Path):
    db_path, data_root, batch_id, _ids = _make_batch_with_images(tmp_path)
    conn = connect(db_path)
    repo = Repo(conn)
    storage = LocalStorage(root=data_root)
    config = load_config(
        overrides={"paths": {"data_root": str(data_root), "db_path": str(db_path)}}
    )
    first = export_batch(repo, storage, batch_id, config)
    second = export_batch(repo, storage, batch_id, config)
    assert first.exported == 1
    assert second.exported == 0
    assert second.skipped == 0
    conn.close()


def test_export_batch_resizes_to_max_edge_exactly(tmp_path: Path):
    db_path, data_root, batch_id, image_ids = _make_batch_with_images(tmp_path)
    conn = connect(db_path)
    repo = Repo(conn)
    storage = LocalStorage(root=data_root)
    config = load_config(
        overrides={"paths": {"data_root": str(data_root), "db_path": str(db_path)}}
    )
    export_batch(repo, storage, batch_id, config, fmt="png", max_edge=512)
    pass_image = repo.get_image(image_ids[1])
    data = storage.read(pass_image.export_key)
    reopened = PILImage.open(io.BytesIO(data))
    assert max(reopened.size) == 512
    conn.close()


def test_export_batch_png_keeps_alpha_jpeg_converts_cleanly(tmp_path: Path):
    png_dir = tmp_path / "png"
    db_path, data_root, batch_id, image_ids = _make_batch_with_images(png_dir, mode="RGBA")
    conn = connect(db_path)
    repo = Repo(conn)
    storage = LocalStorage(root=data_root)
    config = load_config(
        overrides={"paths": {"data_root": str(data_root), "db_path": str(db_path)}}
    )
    export_batch(repo, storage, batch_id, config, fmt="png")
    pass_image = repo.get_image(image_ids[1])
    png_data = storage.read(pass_image.export_key)
    png_reopened = PILImage.open(io.BytesIO(png_data))
    assert png_reopened.mode == "RGBA"
    conn.close()

    jpeg_dir = tmp_path / "jpeg"
    db_path2, data_root2, batch_id2, image_ids2 = _make_batch_with_images(jpeg_dir, mode="RGBA")
    conn2 = connect(db_path2)
    repo2 = Repo(conn2)
    storage2 = LocalStorage(root=data_root2)
    config2 = load_config(
        overrides={"paths": {"data_root": str(data_root2), "db_path": str(db_path2)}}
    )
    export_batch(repo2, storage2, batch_id2, config2, fmt="jpeg")
    pass_image2 = repo2.get_image(image_ids2[1])
    jpeg_data = storage2.read(pass_image2.export_key)
    jpeg_reopened = PILImage.open(io.BytesIO(jpeg_data))
    assert jpeg_reopened.mode == "RGB"
    conn2.close()


def test_export_batch_isolates_a_corrupt_source_image(tmp_path: Path):
    """One qc_pass image whose stored bytes are not a decodable image must not sink
    the batch: it is counted in `failed`, left at `qc_pass` for a retry, and every
    other qc_pass image in the batch still exports normally."""
    db_path = tmp_path / "skua.db"
    data_root = tmp_path / "data"
    conn = connect(db_path)
    repo = Repo(conn)
    batch = repo.create_batch(
        name="demo-batch",
        spec_path=None,
        spec_json="{}",
        spec_hash=str(ULID()),
        workflow_template="sdxl_txt2img",
        planned_count=2,
    )
    storage = LocalStorage(root=data_root)
    now = _now()
    image_ids = {}
    for seq in (1, 2):
        image_id = str(ULID())
        repo.insert_planned_images(
            [
                {
                    "id": image_id,
                    "batch_id": batch.id,
                    "seq": seq,
                    "status": "planned",
                    "character": "char01",
                    "style": "photorealistic",
                    "content_grade": "general",
                    "model": "juggernautXL_v9.safetensors",
                    "lora_json": "[]",
                    "prompt": "a photo",
                    "negative_prompt": "blurry",
                    "vars_json": "{}",
                    "seed": 1000 + seq,
                    "cfg": 6.0,
                    "steps": 28,
                    "sampler": "dpmpp_2m",
                    "scheduler": "karras",
                    "width": 1024,
                    "height": 1024,
                    "created_at": now,
                    "updated_at": now,
                }
            ]
        )
        key = f"generated/2026/08/{batch.id}/img_{seq}.png"
        if seq == 1:
            payload = b"this is not a valid png"
        else:
            buf = io.BytesIO()
            PILImage.new("RGB", (1024, 1024), color=(10 * seq, 20, 30)).save(buf, format="PNG")
            payload = buf.getvalue()
        storage.write(key, payload, content_type="image/png")
        conn.execute(
            "UPDATE images SET file_key=?, sha256=? WHERE id=?", (key, f"sha{seq}", image_id)
        )
        conn.commit()
        repo.transition(image_id, allowed_from={"planned"}, to="generating", actor="generate")
        repo.transition(image_id, allowed_from={"generating"}, to="generated", actor="generate")
        repo.transition(image_id, allowed_from={"generated"}, to="qc_auto_pass", actor="qc.engine")
        repo.transition(
            image_id,
            allowed_from={"qc_auto_pass"},
            to="qc_pass",
            actor="qc.review",
            qc_score=4,
            reviewed_at=now,
        )
        image_ids[seq] = image_id
    conn.close()

    conn = connect(db_path)
    repo = Repo(conn)
    storage = LocalStorage(root=data_root)
    config = load_config(
        overrides={"paths": {"data_root": str(data_root), "db_path": str(db_path)}}
    )

    report = export_batch(repo, storage, batch.id, config)
    assert report.exported == 1
    assert report.failed == 1
    assert report.skipped == 0

    corrupt_image = repo.get_image(image_ids[1])
    good_image = repo.get_image(image_ids[2])
    assert corrupt_image.status == "qc_pass"
    assert corrupt_image.export_key is None
    assert good_image.status == "exported"
    assert good_image.export_key is not None
    conn.close()


def test_export_batch_strips_prompt_from_embedded_metadata_for_premium_grade(tmp_path: Path):
    db_path, data_root, batch_id, image_ids = _make_batch_with_images(
        tmp_path, content_grade="premium"
    )
    conn = connect(db_path)
    repo = Repo(conn)
    storage = LocalStorage(root=data_root)
    config = load_config(
        overrides={"paths": {"data_root": str(data_root), "db_path": str(db_path)}}
    )

    export_batch(repo, storage, batch_id, config)
    pass_image = repo.get_image(image_ids[1])

    sidecar = json.loads(storage.read(f"{pass_image.export_key}.json"))
    assert "prompt" not in sidecar
    assert "negative_prompt" not in sidecar

    exported_bytes = storage.read(pass_image.export_key)
    exif_dict = piexif.load(exported_bytes)
    raw = exif_dict["Exif"][piexif.ExifIFD.UserComment]
    embedded = json.loads(piexif.helper.UserComment.load(raw))
    assert "prompt" not in embedded
    assert "negative_prompt" not in embedded
    assert embedded == sidecar

    conn.close()
