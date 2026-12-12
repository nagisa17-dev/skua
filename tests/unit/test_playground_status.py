"""`GET /api/status` and the structured 409 detail — Task 1 of
docs/superpowers/plans/2026-08-28-status-cancel.md.

Follows test_playground.py's fixture idioms (`app_client`, `_fake_run_batch_immediate`,
blocking-`run_batch` monkeypatches) but keeps its own copies rather than importing them,
matching how test_playground_excluded.py / test_playground_studio.py each define their own
minimal fixture rather than sharing one across files.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from skua.config import PlaygroundConfig, load_config
from skua.db.engine import connect
from skua.db.repo import Repo
from skua.generate.runner import RunReport, plan_batch
from skua.playground import app as playground_app_module
from skua.playground.app import create_app
from skua.playground.spec_builder import build_batch_spec
from skua.storage.local import LocalStorage

_SD_MODEL = "sd_xl_base_1.0.safetensors"
_ANIMAGINE_MODEL = "animagine-xl-4.0.safetensors"


def _pg_config(**over: Any) -> PlaygroundConfig:
    return PlaygroundConfig(
        models=[_SD_MODEL, _ANIMAGINE_MODEL], lora_name="char01_lora.safetensors", **over
    )


@pytest.fixture
def app_client(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "skua.db"
    data_root = tmp_path / "data"
    conn = connect(db_path)  # create tables up front
    conn.close()
    storage = LocalStorage(root=data_root)
    config = load_config(
        overrides={
            "paths": {"data_root": str(data_root), "db_path": str(db_path)},
            "playground": {
                "models": [_SD_MODEL, _ANIMAGINE_MODEL],
                "lora_name": "char01_lora.safetensors",
                "presets": [],
            },
        }
    )
    app = create_app(db_path, storage, config)
    client = TestClient(app)
    # `_last_model` is process-global (see app.py) -- reset it so no earlier test's
    # generation leaks into this one's model-switch-guard behaviour.
    monkeypatch.setattr(playground_app_module, "_last_model", None)
    yield client, db_path, config
    client.close()


def _fake_run_batch_immediate(
    repo, storage, client, batch_id, config, on_progress=None, cancel_event=None
):
    images = repo.images(batch_id=batch_id)
    for image in images:
        repo.transition(image.id, allowed_from={"planned"}, to="generating", actor="test")
        repo.transition(image.id, allowed_from={"generating"}, to="generated", actor="test")
    return RunReport(generated=len(images), failed=0, skipped=0)


# --------------------------------------------------------------------------- status: idle


def test_status_idle_shape(app_client):
    client, _db_path, _config = app_client
    r = client.get("/api/status")
    assert r.status_code == 200
    assert r.json() == {
        "running": False,
        "cancel_requested": False,
        "started_at": None,
        "current_leg_index": None,
        "leg_count": 0,
        "batches": [],
        "queue": [],
        "queued_count": 0,
        "max_queue_depth": 10,
        "recoverable": [],
    }


# ------------------------------------------------------------- status: single batch running


def test_status_single_batch_running_reports_thread_and_db_state(app_client, monkeypatch):
    client, _db_path, _config = app_client
    entered = threading.Event()
    release = threading.Event()

    def blocking_run_batch(
        repo, storage, client_, batch_id, config, on_progress=None, cancel_event=None
    ):
        entered.set()
        release.wait(timeout=5)
        return _fake_run_batch_immediate(repo, storage, client_, batch_id, config)

    monkeypatch.setattr(playground_app_module, "run_batch", blocking_run_batch)

    r = client.post("/api/generate", json={"prompt": "a girl in a park", "count": 2})
    assert r.status_code == 200
    batch_id = r.json()["batch_id"]
    image_ids = set(r.json()["image_ids"])
    assert entered.wait(timeout=5)

    status = client.get("/api/status").json()
    assert status["running"] is True
    assert status["cancel_requested"] is False
    assert status["started_at"] is not None
    assert status["current_leg_index"] == 1
    assert status["leg_count"] == 1
    assert len(status["batches"]) == 1
    batch = status["batches"][0]
    assert batch["id"] == batch_id
    assert batch["name"]
    assert {img["id"] for img in batch["images"]} == image_ids
    assert all("seed" in img and "seq" in img and "status" in img for img in batch["images"])

    release.set()
    thread: threading.Thread = client.app.state.last_thread
    thread.join(timeout=5)
    assert not thread.is_alive()

    # After the thread finishes, the process-local record is stale (dead) -- `running`
    # must flip back to false even though nothing new has started.
    idle_status = client.get("/api/status").json()
    assert idle_status["running"] is False


# -------------------------------------------------------- status: A/B leg ordering + index


def test_status_ab_batches_order_and_leg_index_advances_between_legs(app_client, monkeypatch):
    client, _db_path, _config = app_client
    entered_a = threading.Event()
    release_a = threading.Event()
    entered_b = threading.Event()
    release_b = threading.Event()
    seen_batch_ids: list[str] = []

    def blocking_run_batch(
        repo, storage, client_, batch_id, config, on_progress=None, cancel_event=None
    ):
        seen_batch_ids.append(batch_id)
        if len(seen_batch_ids) == 1:
            entered_a.set()
            release_a.wait(timeout=5)
        else:
            entered_b.set()
            release_b.wait(timeout=5)
        return _fake_run_batch_immediate(repo, storage, client_, batch_id, config)

    monkeypatch.setattr(playground_app_module, "run_batch", blocking_run_batch)

    body = {
        "a": {"prompt": "a girl", "model": _SD_MODEL},
        "b": {"prompt": "a boy", "model": _SD_MODEL},
    }
    r = client.post("/api/ab", json=body)
    assert r.status_code == 200
    payload = r.json()
    batch_a_id = payload["a"]["batch_id"]
    batch_b_id = payload["b"]["batch_id"]

    assert entered_a.wait(timeout=5)
    status_leg1 = client.get("/api/status").json()
    assert status_leg1["running"] is True
    assert status_leg1["leg_count"] == 2
    assert status_leg1["current_leg_index"] == 1
    assert [b["id"] for b in status_leg1["batches"]] == [batch_a_id, batch_b_id]
    # The not-yet-started leg is still reported, with its (empty-of-progress) image list.
    b_entry = next(b for b in status_leg1["batches"] if b["id"] == batch_b_id)
    assert len(b_entry["images"]) == 1

    release_a.set()
    assert entered_b.wait(timeout=5)
    status_leg2 = client.get("/api/status").json()
    assert status_leg2["running"] is True
    assert status_leg2["leg_count"] == 2
    assert status_leg2["current_leg_index"] == 2
    assert [b["id"] for b in status_leg2["batches"]] == [batch_a_id, batch_b_id]

    release_b.set()
    thread: threading.Thread = client.app.state.last_thread
    thread.join(timeout=5)
    assert not thread.is_alive()


# ------------------------------------------------------------ status: dead-thread reconcile


def test_status_dead_thread_reports_idle_and_does_not_mutate_db(app_client):
    client, db_path, config = app_client
    conn = connect(db_path)
    repo = Repo(conn)

    # Simulate a process that was hard-killed mid-generation: DB rows say running/
    # generating, but this process's active-run registry never started a thread for it
    # (no /api/generate call went through this client at all).
    spec = build_batch_spec(
        prompt="a girl",
        negative=None,
        style="none",
        model=_SD_MODEL,
        lora_strength=0.0,
        seed=1,
        count=1,
        size="1024x1024",
        config=config.playground,
    )
    batch = plan_batch(repo, spec, config)
    repo.set_batch_status(batch.id, "running")
    image = repo.images(batch_id=batch.id)[0]
    repo.transition(image.id, allowed_from={"planned"}, to="generating", actor="test")

    status = client.get("/api/status").json()
    assert status == {
        "running": False,
        "cancel_requested": False,
        "started_at": None,
        "current_leg_index": None,
        "leg_count": 0,
        "batches": [],
        "queue": [],
        "queued_count": 0,
        "max_queue_depth": 10,
        "recoverable": [],
    }

    # The GET must not have touched the DB rows it just reconciled away.
    batch_after = repo.get_batch(batch.id)
    assert batch_after is not None
    assert batch_after.status == "running"
    image_after = repo.images(batch_id=batch.id)[0]
    assert image_after.status == "generating"
    conn.close()


# -------------------------------------------------------- busy: enqueues, not 409
#
# docs/superpowers/plans/2026-09-04-generation-queue.md, Task 1, decision 5: the old
# structured `generation_running` 409 becomes obsolete for `/api/generate` and
# `/api/ab` -- a request while busy is now admitted to the queue and reports
# `queued`/`position` instead. See test_playground_queue.py for the full admission/
# ordering/dedup/limit contract; these two keep proving the specific busy-not-409
# behaviour these tests originally covered, now against the queue outcome.


def test_generate_while_running_reports_queued_metadata_not_409(app_client, monkeypatch):
    client, _db_path, _config = app_client
    release = threading.Event()

    def blocking_run_batch(
        repo, storage, client_, batch_id, config, on_progress=None, cancel_event=None
    ):
        release.wait(timeout=5)
        return _fake_run_batch_immediate(repo, storage, client_, batch_id, config)

    monkeypatch.setattr(playground_app_module, "run_batch", blocking_run_batch)

    r1 = client.post("/api/generate", json={"prompt": "first prompt"})
    assert r1.status_code == 200
    first_thread: threading.Thread = client.app.state.last_thread

    r2 = client.post("/api/generate", json={"prompt": "second prompt"})
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["queued"] is True
    assert body2["position"] == 1
    assert body2["entry_id"] is not None
    assert body2["reused"] is False
    assert body2["deduplicated"] is False

    release.set()
    first_thread.join(timeout=5)
    assert not first_thread.is_alive()


def test_ab_while_running_reports_queued_metadata_not_409(app_client, monkeypatch):
    client, _db_path, _config = app_client
    release = threading.Event()

    def blocking_run_batch(
        repo, storage, client_, batch_id, config, on_progress=None, cancel_event=None
    ):
        release.wait(timeout=5)
        return _fake_run_batch_immediate(repo, storage, client_, batch_id, config)

    monkeypatch.setattr(playground_app_module, "run_batch", blocking_run_batch)

    r1 = client.post("/api/generate", json={"prompt": "first prompt"})
    assert r1.status_code == 200
    first_thread: threading.Thread = client.app.state.last_thread

    body = {
        "a": {"prompt": "a girl", "model": _SD_MODEL},
        "b": {"prompt": "a boy", "model": _SD_MODEL},
    }
    r2 = client.post("/api/ab", json=body)
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["queued"] is True
    assert body2["position"] == 1
    assert body2["entry_id"] is not None

    release.set()
    first_thread.join(timeout=5)
    assert not first_thread.is_alive()
