from __future__ import annotations

import hashlib
import io
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image as PILImage
from ulid import ULID

from skua.db.engine import connect
from skua.db.repo import Repo
from skua.storage.local import LocalStorage
from skua.storage.paths import qc_pass_key, rejected_key
from skua.storage.sync import sync_storage


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _setup(tmp_path: Path):
    db_path = tmp_path / "skua.db"
    data_root = tmp_path / "data"
    conn = connect(db_path)
    repo = Repo(conn)
    storage = LocalStorage(root=data_root)
    batch = repo.create_batch(
        name="demo-batch",
        spec_path=None,
        spec_json="{}",
        spec_hash=str(ULID()),
        workflow_template="sdxl_txt2img",
        planned_count=2,
    )
    now = _now()
    image_ids = {}
    for seq, status in [(1, "qc_pass"), (2, "qc_reject")]:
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
        data = io.BytesIO()
        PILImage.new("RGB", (1024, 1024), color=(seq * 10, 1, 1)).save(data, format="PNG")
        payload = data.getvalue()
        digest = hashlib.sha256(payload).hexdigest()
        key = f"generated/2026/08/{batch.id}/img_{seq}.png"
        storage.write(key, payload, content_type="image/png")
        conn.execute("UPDATE images SET file_key=?, sha256=? WHERE id=?", (key, digest, image_id))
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
    return db_path, data_root, batch, image_ids


def test_sync_twice_is_idempotent(tmp_path: Path):
    db_path, data_root, batch, image_ids = _setup(tmp_path)
    conn = connect(db_path)
    repo = Repo(conn)
    storage = LocalStorage(root=data_root)

    first = sync_storage(repo, storage)
    assert first.copied == 2
    assert first.skipped == 0

    pass_image = repo.get_image(image_ids[1])
    reject_image = repo.get_image(image_ids[2])
    pass_dest = qc_pass_key(batch.created_at, pass_image.character, Path(pass_image.file_key).name)
    reject_dest = rejected_key(batch.created_at, batch.id, Path(reject_image.file_key).name)
    assert storage.exists(pass_dest)
    assert storage.exists(reject_dest)

    second = sync_storage(repo, storage)
    assert second.copied == 0
    assert second.skipped == 2
    conn.close()


def test_verdict_change_then_sync_moves_file_and_prune_removes_stale(tmp_path: Path):
    db_path, data_root, batch, image_ids = _setup(tmp_path)
    conn = connect(db_path)
    repo = Repo(conn)
    storage = LocalStorage(root=data_root)

    sync_storage(repo, storage)
    reject_image = repo.get_image(image_ids[2])
    stale_dest = rejected_key(batch.created_at, batch.id, Path(reject_image.file_key).name)
    assert storage.exists(stale_dest)

    now = _now()
    repo.transition(
        image_ids[2],
        allowed_from={"qc_reject"},
        to="qc_auto_pass",
        actor="qc.review",
        reason="undo",
    )
    repo.transition(
        image_ids[2],
        allowed_from={"qc_auto_pass"},
        to="qc_pass",
        actor="qc.review",
        qc_score=4,
        reviewed_at=now,
    )

    report = sync_storage(repo, storage, prune=True)
    assert report.copied == 1

    reject_image = repo.get_image(image_ids[2])
    new_dest = qc_pass_key(
        batch.created_at, reject_image.character, Path(reject_image.file_key).name
    )
    assert storage.exists(new_dest)
    assert not storage.exists(stale_dest)
    assert report.pruned >= 1
    conn.close()


def test_dry_run_reports_actions_without_writing(tmp_path: Path):
    db_path, data_root, batch, image_ids = _setup(tmp_path)
    conn = connect(db_path)
    repo = Repo(conn)
    storage = LocalStorage(root=data_root)

    report = sync_storage(repo, storage, dry_run=True)
    assert report.copied == 2
    assert len(report.actions) == 2

    pass_image = repo.get_image(image_ids[1])
    pass_dest = qc_pass_key(batch.created_at, pass_image.character, Path(pass_image.file_key).name)
    assert not storage.exists(pass_dest)
    conn.close()


def test_missing_source_counts_failed_but_prune_still_runs(tmp_path: Path):
    db_path, data_root, batch, image_ids = _setup(tmp_path)
    conn = connect(db_path)
    repo = Repo(conn)
    storage = LocalStorage(root=data_root)

    pass_image = repo.get_image(image_ids[1])
    storage.local_path(pass_image.file_key).unlink()

    stray_key = "qc_pass/2000/01/orphan/stray.png"
    storage.write(stray_key, b"stray", content_type="image/png")

    report = sync_storage(repo, storage, prune=True)

    assert report.failed == 1
    assert report.copied == 1

    reject_image = repo.get_image(image_ids[2])
    reject_dest = rejected_key(batch.created_at, batch.id, Path(reject_image.file_key).name)
    assert storage.exists(reject_dest)
    assert not storage.exists(stray_key)
    conn.close()
