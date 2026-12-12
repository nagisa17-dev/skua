"""제외(✕) — the opposite of ★. Mirrors test_playground.py's favourite coverage plus the
mutual-exclusion invariant (D10) and the Codex-mandated legacy-data + loader-audit checks."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from skua.config import load_config
from skua.db.engine import connect
from skua.errors import SkuaError
from skua.generate.runner import RunReport
from skua.playground import app as playground_app_module
from skua.playground.app import create_app
from skua.storage.local import LocalStorage

# --------------------------------------------------------------------------- Repo-level


def test_a_new_image_is_neither_favourite_nor_excluded(repo, make_image):
    image_id = make_image()
    image = repo.get_image(image_id)
    assert image.favorite == 0
    assert image.excluded == 0


def test_set_excluded_flips_the_column(repo, make_image):
    image_id = make_image()
    repo.set_excluded(image_id, True)
    assert repo.get_image(image_id).excluded == 1
    repo.set_excluded(image_id, False)
    assert repo.get_image(image_id).excluded == 0


def test_excluding_clears_the_favourite_mark(repo, make_image):
    """★ and ✕ are opposite judgments about the same image; letting both be set would put
    the retraining pool in a state where two filters disagree about one row."""
    image_id = make_image()
    repo.set_favorite(image_id, True)
    repo.set_excluded(image_id, True)
    image = repo.get_image(image_id)
    assert image.excluded == 1 and image.favorite == 0


def test_favouriting_clears_the_excluded_mark(repo, make_image):
    image_id = make_image()
    repo.set_excluded(image_id, True)
    repo.set_favorite(image_id, True)
    image = repo.get_image(image_id)
    assert image.favorite == 1 and image.excluded == 0


def test_clearing_one_mark_does_not_set_the_other(repo, make_image):
    image_id = make_image()
    repo.set_excluded(image_id, True)
    repo.set_excluded(image_id, False)
    image = repo.get_image(image_id)
    assert image.excluded == 0 and image.favorite == 0


def test_unfavouriting_does_not_set_excluded(repo, make_image):
    """The False-direction mirror of the test above, from the ★ side: un-starring an
    image must never leave it looking ✕'d."""
    image_id = make_image()
    repo.set_favorite(image_id, True)
    repo.set_favorite(image_id, False)
    image = repo.get_image(image_id)
    assert image.favorite == 0 and image.excluded == 0


def test_set_excluded_on_an_unknown_id_raises(repo):
    with pytest.raises(SkuaError):
        repo.set_excluded("nope", True)


def test_images_can_be_filtered_by_excluded(repo, make_image):
    kept = make_image()
    dropped = make_image()
    repo.set_excluded(dropped, True)
    assert [i.id for i in repo.images(excluded=False)] == [kept]
    assert [i.id for i in repo.images(excluded=True)] == [dropped]


def test_setting_excluded_writes_no_image_event(repo, conn, make_image):
    """Same contract as favorite: a human's judgment call, not a pipeline state."""
    image_id = make_image()
    before = conn.execute("SELECT COUNT(*) FROM image_events").fetchone()[0]
    repo.set_excluded(image_id, True)
    assert conn.execute("SELECT COUNT(*) FROM image_events").fetchone()[0] == before


def test_legacy_row_with_both_flags_set_reads_back_as_both_set(repo, conn, make_image):
    """Codex directive (a): a row written directly to the database (bypassing Repo, as a
    pre-0004/pre-invariant row realistically could have been) with favorite=1 AND
    excluded=1 simultaneously is data Repo itself never produces, so `get_image` does not
    silently repair it -- it reads back exactly what is in the row. The resolution this
    codebase actually commits to is applied downstream, at the candidate-sourcing loaders
    (see tests/integration/test_dataset_build.py): ✕ wins, because `excluded=False` is
    part of every candidate query. `Repo.set_favorite`/`set_excluded` themselves remain
    the only *write* paths that can't produce this state going forward."""
    image_id = make_image()
    conn.execute("UPDATE images SET favorite = 1, excluded = 1 WHERE id = ?", (image_id,))
    conn.commit()
    image = repo.get_image(image_id)
    assert image.favorite == 1
    assert image.excluded == 1
    # `images(favorite=True)` still surfaces it (favorite=1 matches) ...
    assert image_id in [i.id for i in repo.images(favorite=True)]
    # ... but `images(excluded=False)` -- what every candidate loader actually filters on
    # -- correctly drops it, which is the ✕-wins resolution in effect.
    assert image_id not in [i.id for i in repo.images(excluded=False)]


# --------------------------------------------------------------------------- API-level

_SD = "sd_xl_base_1.0.safetensors"


def _fake_run(repo, storage, client, batch_id, config, on_progress=None, cancel_event=None):
    images = repo.images(batch_id=batch_id)
    for image in images:
        repo.transition(image.id, allowed_from={"planned"}, to="generating", actor="test")
        repo.transition(image.id, allowed_from={"generating"}, to="generated", actor="test")
    return RunReport(generated=len(images), failed=0, skipped=0)


@pytest.fixture
def cfg(tmp_path):
    return load_config(
        overrides={
            "paths": {"data_root": str(tmp_path / "data"), "db_path": str(tmp_path / "skua.db")},
            "playground": {
                "models": [_SD],
                "lora_name": "char01_lora.safetensors",
                "presets": [],
            },
        }
    )


@pytest.fixture
def playground_client(cfg, monkeypatch):
    db_path = Path(cfg.paths.db_path)
    connect(db_path).close()
    monkeypatch.setattr(playground_app_module, "run_batch", _fake_run)
    test_client = TestClient(create_app(db_path, LocalStorage(root=Path(cfg.paths.data_root)), cfg))
    yield test_client
    test_client.close()


def _wait(client):
    thread: threading.Thread = client.app.state.last_thread
    thread.join(timeout=5)
    assert not thread.is_alive()


@pytest.fixture
def generated_image_id(playground_client):
    r = playground_client.post("/api/generate", json={"prompt": "a girl"})
    assert r.status_code == 200
    _wait(playground_client)
    return r.json()["image_ids"][0], r.json()["batch_id"]


def test_excluded_endpoint_round_trips(playground_client, generated_image_id):
    image_id, _batch_id = generated_image_id
    response = playground_client.post(f"/api/images/{image_id}/excluded", json={"value": True})
    assert response.status_code == 200
    assert response.json() == {
        "ok": True,
        "id": image_id,
        "excluded": True,
        "favorite": False,
    }


def test_excluded_endpoint_404s_for_an_unknown_image(playground_client):
    response = playground_client.post("/api/images/nope/excluded", json={"value": True})
    assert response.status_code == 404


def test_excluding_through_the_api_clears_favourite_and_says_so(
    playground_client, generated_image_id
):
    image_id, _batch_id = generated_image_id
    playground_client.post(f"/api/images/{image_id}/favorite", json={"value": True})
    payload = playground_client.post(
        f"/api/images/{image_id}/excluded", json={"value": True}
    ).json()
    assert payload["favorite"] is False


def test_favouriting_through_the_api_clears_excluded_and_says_so(
    playground_client, generated_image_id
):
    image_id, _batch_id = generated_image_id
    playground_client.post(f"/api/images/{image_id}/excluded", json={"value": True})
    payload = playground_client.post(
        f"/api/images/{image_id}/favorite", json={"value": True}
    ).json()
    assert payload == {"ok": True, "id": image_id, "favorite": True, "excluded": False}


def test_batch_status_and_history_report_excluded(playground_client, generated_image_id):
    image_id, batch_id = generated_image_id
    playground_client.post(f"/api/images/{image_id}/excluded", json={"value": True})

    statuses = playground_client.get(f"/api/batch/{batch_id}").json()
    assert all("excluded" in row for row in statuses)
    assert next(row for row in statuses if row["id"] == image_id)["excluded"] is True

    entries = playground_client.get("/api/history").json()["entries"]
    assert entries
    assert all("excluded" in img for entry in entries for img in entry["images"])
