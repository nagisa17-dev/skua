from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from ulid import ULID

from skua.config import load_config
from skua.db.engine import connect
from skua.db.repo import Repo
from skua.review import app as review_app_module
from skua.review.app import create_app
from skua.storage.local import LocalStorage


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _seed_batch(repo: Repo) -> str:
    batch = repo.create_batch(
        name="demo-batch",
        spec_path=None,
        spec_json="{}",
        spec_hash=str(ULID()),
        workflow_template="sdxl_txt2img",
        planned_count=2,
    )
    return batch.id


def _seed_image(repo: Repo, batch_id: str, seq: int, status: str, character: str = "char01") -> str:
    image_id = str(ULID())
    now = _now()
    repo.insert_planned_images(
        [
            {
                "id": image_id,
                "batch_id": batch_id,
                "seq": seq,
                "status": "planned",
                "character": character,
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
                "height": 1536,
                "created_at": now,
                "updated_at": now,
            }
        ]
    )
    chain = ["generating", "generated"]
    for to in chain:
        repo.transition(
            image_id, allowed_from={repo.get_image(image_id).status}, to=to, actor="generate"
        )
    if status in ("qc_auto_pass", "qc_auto_fail", "qc_pass", "qc_fix", "qc_reject", "exported"):
        repo.transition(
            image_id,
            allowed_from={"generated"},
            to="qc_auto_pass" if status != "qc_auto_fail" else "qc_auto_fail",
            actor="qc.engine",
            qc_auto_json=json.dumps({"run_id": "r1", "passed": True, "failed": [], "scores": {}}),
            qc_auto_at=now,
        )
    if status in ("qc_pass", "qc_fix", "qc_reject", "exported"):
        repo.transition(
            image_id,
            allowed_from={"qc_auto_pass", "qc_auto_fail"},
            to=status if status != "exported" else "qc_pass",
            actor="qc.review",
            qc_score=4,
            reviewed_at=now,
        )
    if status == "exported":
        repo.transition(
            image_id,
            allowed_from={"qc_pass"},
            to="exported",
            actor="export",
            export_key="exported/x.webp",
            exported_at=now,
        )
    return image_id


@pytest.fixture
def app_client(tmp_path: Path):
    db_path = tmp_path / "skua.db"
    data_root = tmp_path / "data"
    conn = connect(db_path)
    repo = Repo(conn)
    batch_id = _seed_batch(repo)
    pass_id = _seed_image(repo, batch_id, 1, "qc_auto_pass")
    fail_id = _seed_image(repo, batch_id, 2, "qc_auto_fail")
    exported_id = _seed_image(repo, batch_id, 3, "exported")
    storage = LocalStorage(root=data_root)
    import io

    from PIL import Image as PILImage

    for img_id in (pass_id, fail_id, exported_id):
        buf = io.BytesIO()
        PILImage.new("RGB", (1024, 1536), color=(120, 60, 200)).save(buf, format="PNG")
        key = f"generated/2026/08/{batch_id}/{img_id}.png"
        storage.write(key, buf.getvalue(), content_type="image/png")
        repo.get_image(img_id)  # sanity
        # NOTE: images.sha256 has a UNIQUE partial index (uq_images_sha256); the brief's
        # literal test used the same "deadbeef" hash for all three seeded images, which
        # violates that constraint (added by an earlier task the brief predates). Using a
        # per-image hash here is the minimal deviation needed to make the brief's own
        # expected "13 passed" outcome reachable.
        conn.execute(
            "UPDATE images SET file_key=?, sha256=? WHERE id=?", (key, f"deadbeef{img_id}", img_id)
        )
    conn.commit()
    config = load_config(
        overrides={
            "paths": {"data_root": str(data_root), "db_path": str(db_path)},
            "review": {"thumb_size": 256, "default_score": 4},
        }
    )
    conn.close()
    app = create_app(db_path, storage, config)
    client = TestClient(app)
    yield client, db_path, batch_id, pass_id, fail_id, exported_id
    client.close()


def test_healthz(app_client):
    client, *_ = app_client
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_get_repo_opens_its_connection_tolerant_of_a_cross_thread_close(app_client, monkeypatch):
    """Outage 2026-08-28: `tests/unit/test_playground.py`'s
    `test_get_repo_opens_its_connection_tolerant_of_a_cross_thread_close` pins the
    identical fix (`check_same_thread=False`) for the playground app's `get_repo`,
    since Starlette's `contextmanager_in_threadpool` can run a sync-generator
    `Depends`'s pre-`yield` `connect()` and post-`yield` `finally: conn.close()` on
    different OS threads (see `tests/unit/test_engine.py` for the true repro against
    `connect()` directly). The review app's `get_repo` (src/skua/review/app.py) has
    the exact same construction pattern and comment, but no equivalent test -- this
    pins it down the same way, against a real request instead of the anyio-scheduled
    (non-deterministic) crash itself."""
    client, _db, batch_id, *_ = app_client
    calls: list[dict[str, object]] = []
    real_connect = review_app_module.connect

    def _spy_connect(db_path: Path, **kwargs: object) -> object:
        calls.append(kwargs)
        return real_connect(db_path, **kwargs)

    monkeypatch.setattr(review_app_module, "connect", _spy_connect)
    r = client.get(f"/api/images?batch={batch_id}")
    assert r.status_code == 200
    assert calls and all(c == {"check_same_thread": False} for c in calls)


def test_review_shell_renders_batch_id(app_client):
    client, _db, batch_id, *_ = app_client
    r = client.get(f"/review?batch={batch_id}")
    assert r.status_code == 200
    assert batch_id in r.text


def test_list_images_filters_by_status(app_client):
    client, _db, batch_id, pass_id, fail_id, _exported_id = app_client
    r = client.get(f"/api/images?batch={batch_id}&status=qc_auto_pass")
    assert r.status_code == 200
    body = r.json()
    ids = [row["id"] for row in body]
    assert pass_id in ids
    assert fail_id not in ids


def test_image_detail_includes_qc_results(app_client):
    client, _db, _batch_id, pass_id, *_ = app_client
    r = client.get(f"/api/images/{pass_id}")
    assert r.status_code == 200
    body = r.json()
    assert body["id"] == pass_id
    assert "qc_results" in body
    assert isinstance(body["qc_results"], list)


def test_media_thumb_generates_webp(app_client):
    client, *_rest, pass_id, _fail_id, _exported_id = app_client[0], None, None, None, None, None
    client = app_client[0]
    pass_id = app_client[3]
    r = client.get(f"/media/{pass_id}?size=thumb")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/webp"


def test_media_full_returns_png(app_client):
    client, _db, _batch, pass_id, *_ = app_client
    r = client.get(f"/media/{pass_id}?size=full")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"


def test_media_unknown_id_is_404_not_traversal(app_client):
    client, *_ = app_client
    r = client.get("/media/does-not-exist?size=full")
    assert r.status_code == 404


def test_verdict_happy_path_updates_row_and_event(app_client):
    client, db_path, _batch, pass_id, *_ = app_client
    r = client.post(
        f"/api/images/{pass_id}/verdict", json={"verdict": "pass", "score": 5, "note": "great"}
    )
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    conn = connect(db_path)
    repo = Repo(conn)
    image = repo.get_image(pass_id)
    assert image.status == "qc_pass"
    assert image.qc_score == 5
    event = repo.last_human_event(pass_id)
    assert event is not None
    assert event.to_status == "qc_pass"
    conn.close()


def test_verdict_on_already_reviewed_image_is_409(app_client):
    client, _db, _batch, pass_id, *_ = app_client
    r1 = client.post(
        f"/api/images/{pass_id}/verdict", json={"verdict": "pass", "score": 4, "note": None}
    )
    assert r1.status_code == 200
    r2 = client.post(
        f"/api/images/{pass_id}/verdict", json={"verdict": "reject", "score": None, "note": None}
    )
    assert r2.status_code == 409


def test_verdict_score_out_of_range_is_422(app_client):
    client, _db, _batch, pass_id, *_ = app_client
    r = client.post(
        f"/api/images/{pass_id}/verdict", json={"verdict": "pass", "score": 999, "note": None}
    )
    assert r.status_code == 422


def test_bulk_verdict_score_out_of_range_is_422(app_client):
    client, _db, _batch, pass_id, fail_id, _exported_id = app_client
    r = client.post(
        "/api/verdicts/bulk",
        json={"ids": [pass_id, fail_id], "verdict": "pass", "score": 999, "note": None},
    )
    assert r.status_code == 422


def test_bulk_verdicts_reports_per_id_results(app_client):
    client, _db, _batch, pass_id, fail_id, exported_id = app_client
    r = client.post(
        "/api/verdicts/bulk",
        json={"ids": [pass_id, fail_id, exported_id], "verdict": "pass", "score": 4, "note": None},
    )
    assert r.status_code == 200
    results = {row["id"]: row for row in r.json()["results"]}
    assert results[pass_id]["ok"] is True
    assert results[fail_id]["ok"] is True
    assert results[exported_id]["ok"] is False


def test_undo_restores_prior_status(app_client):
    client, _db, _batch, pass_id, *_ = app_client
    client.post(
        f"/api/images/{pass_id}/verdict", json={"verdict": "reject", "score": None, "note": None}
    )
    r = client.post(f"/api/images/{pass_id}/undo")
    assert r.status_code == 200
    assert r.json()["status"] == "qc_auto_pass"


def test_undo_clears_human_fields(app_client):
    client, _db, _batch, pass_id, *_ = app_client
    client.post(
        f"/api/images/{pass_id}/verdict", json={"verdict": "reject", "score": 3, "note": "meh"}
    )
    r = client.post(f"/api/images/{pass_id}/undo")
    assert r.status_code == 200
    detail = client.get(f"/api/images/{pass_id}").json()
    assert detail["qc_score"] is None
    assert detail["qc_note"] is None
    assert detail["reviewed_at"] is None


def test_double_undo_returns_409_second_time(app_client):
    client, _db, _batch, pass_id, *_ = app_client
    client.post(
        f"/api/images/{pass_id}/verdict", json={"verdict": "reject", "score": None, "note": None}
    )
    r1 = client.post(f"/api/images/{pass_id}/undo")
    assert r1.status_code == 200
    r2 = client.post(f"/api/images/{pass_id}/undo")
    assert r2.status_code == 409


def test_undo_on_exported_image_is_409(app_client):
    client, _db, _batch, _pass_id, _fail_id, exported_id = app_client
    r = client.post(f"/api/images/{exported_id}/undo")
    assert r.status_code == 409


def test_stats_endpoint(app_client):
    client, _db, batch_id, *_ = app_client
    r = client.get(f"/api/stats?batch={batch_id}")
    assert r.status_code == 200
    body = r.json()
    assert body["qc_auto_pass"] == 1
    assert body["qc_auto_fail"] == 1
    assert body["exported"] == 1
