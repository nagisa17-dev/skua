from __future__ import annotations

import hashlib
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from skua.config import load_config
from skua.db.engine import connect
from skua.db.repo import Repo
from skua.generate.runner import RunReport
from skua.playground import app as playground_app_module
from skua.playground.app import create_app
from skua.playground.history import load_request, record_request
from skua.playground.saved import delete_saved, load_saved, save_saved
from skua.storage.local import LocalStorage
from skua.util import new_id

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
                # Isolate from this repo's real skua.toml [[playground.presets]] tables,
                # which pin presets to models (e.g. animagine-xl-4) not in `models` above --
                # see the identical isolation in tests/unit/test_playground.py's app_client
                # fixture.
                "presets": [],
            },
        }
    )


@pytest.fixture
def client(cfg, monkeypatch):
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


# ------------------------------------------------------------------ saved combos


def test_saved_combos_round_trip_with_name_and_memo(cfg):
    assert load_saved(cfg) == []
    save_saved(cfg, "밤거리", "네온 느낌 잘 나옴", {"prompt": "a girl", "seed": 7})
    combos = load_saved(cfg)
    assert combos[0].name == "밤거리"
    assert combos[0].memo == "네온 느낌 잘 나옴"
    assert combos[0].body == {"prompt": "a girl", "seed": 7}
    assert combos[0].saved_at.endswith("Z")


def test_saving_the_same_name_twice_upserts_in_place(cfg):
    save_saved(cfg, "x", "first", {"prompt": "a"})
    save_saved(cfg, "y", "", {"prompt": "b"})
    combos = save_saved(cfg, "x", "second", {"prompt": "c"})
    assert [c.name for c in combos] == ["x", "y"]
    assert combos[0].memo == "second"


def test_delete_saved_removes_only_that_combo(cfg):
    save_saved(cfg, "x", "", {"prompt": "a"})
    save_saved(cfg, "y", "", {"prompt": "b"})
    assert [c.name for c in delete_saved(cfg, "x")] == ["y"]


def test_saved_api_round_trip(client):
    assert client.get("/api/saved").json() == {"combos": []}
    posted = client.post(
        "/api/saved", json={"name": "밤거리", "memo": "메모", "body": {"prompt": "a girl"}}
    )
    assert posted.status_code == 200
    assert posted.json()["combos"][0]["memo"] == "메모"
    assert client.delete("/api/saved/밤거리").json() == {"combos": []}


@pytest.mark.parametrize(
    "payload",
    [{"name": "", "memo": "", "body": {}}, {"memo": "", "body": {}}, {"name": "x", "memo": ""}],
)
def test_saved_api_rejects_bad_payloads_with_422(client, payload):
    assert client.post("/api/saved", json=payload).status_code == 422


# ------------------------------------------------------------------ history


def test_generate_records_the_request_body_as_a_sidecar(client, cfg):
    r = client.post("/api/generate", json={"prompt": "a girl", "seed": 7, "count": 2})
    assert r.status_code == 200
    _wait(client)
    recorded = load_request(cfg, r.json()["batch_id"])
    assert recorded["prompt"] == "a girl"
    assert recorded["seed"] == 7
    assert recorded["count"] == 2


def test_history_lists_playground_batches_newest_first_with_images(client):
    client.post("/api/generate", json={"prompt": "first", "seed": 1})
    _wait(client)
    client.post("/api/generate", json={"prompt": "second", "seed": 2})
    _wait(client)

    entries = client.get("/api/history?limit=10").json()["entries"]
    assert [e["request"]["prompt"] for e in entries] == ["second", "first"]
    for entry in entries:
        assert entry["images"]
        assert set(entry["images"][0]) == {"id", "seq", "seed", "status", "favorite", "excluded"}
        assert entry["workflow"] == "sdxl_txt2img"


def test_history_honours_limit(client):
    for i in range(3):
        client.post("/api/generate", json={"prompt": f"p{i}", "seed": i})
        _wait(client)
    assert len(client.get("/api/history?limit=2").json()["entries"]) == 2


def test_history_ignores_non_playground_batches(client, cfg):
    from skua.db.repo import Repo

    conn = connect(Path(cfg.paths.db_path))
    Repo(conn).create_batch("cli-batch", None, "{}", "h", "sdxl_txt2img", 1)
    conn.close()
    client.post("/api/generate", json={"prompt": "mine", "seed": 1})
    _wait(client)
    entries = client.get("/api/history").json()["entries"]
    assert [e["name"].startswith("playground-") for e in entries] == [True]


def _insert_playground_batch(cfg, name, created_at):
    """Create a playground- batch outside the HTTP API, then force its `created_at`
    for deterministic ordering/tie-break tests -- mirrors the direct-Repo pattern
    `test_history_ignores_non_playground_batches` already uses above."""
    from skua.db.repo import Repo

    conn = connect(Path(cfg.paths.db_path))
    try:
        batch = Repo(conn).create_batch(name, None, "{}", f"hash-{name}", "sdxl_txt2img", 0)
        conn.execute("UPDATE batches SET created_at = ? WHERE id = ?", (created_at, batch.id))
        conn.commit()
        return batch.id
    finally:
        conn.close()


def test_history_cursor_returns_each_batch_once_in_newest_first_order(client, cfg):
    # b1/b2 tie on created_at, exercising the `id` tiebreak within a page boundary.
    ids = [
        _insert_playground_batch(cfg, "playground-a", "2026-01-01T00:00:01.000000Z"),
        _insert_playground_batch(cfg, "playground-b", "2026-01-01T00:00:02.000000Z"),
        _insert_playground_batch(cfg, "playground-c", "2026-01-01T00:00:02.000000Z"),
        _insert_playground_batch(cfg, "playground-d", "2026-01-01T00:00:03.000000Z"),
        _insert_playground_batch(cfg, "playground-e", "2026-01-01T00:00:04.000000Z"),
    ]
    expected_newest_first = [ids[4], ids[3], *sorted(ids[1:3], reverse=True), ids[0]]

    seen: list[str] = []
    cursor = None
    for _ in range(10):  # generous bound so a bug can't spin the test forever
        params = {"limit": 2}
        if cursor is not None:
            params["cursor"] = cursor
        page = client.get("/api/history", params=params).json()
        seen.extend(e["batch_id"] for e in page["entries"])
        if not page["has_more"]:
            assert page["next_cursor"] is None
            break
        cursor = page["next_cursor"]
    else:  # pragma: no cover - defensive
        pytest.fail("pagination never terminated")

    assert seen == expected_newest_first


def test_history_cursor_is_stable_when_a_new_batch_is_inserted_between_pages(client, cfg):
    ids = [
        _insert_playground_batch(cfg, f"playground-{i}", f"2026-01-01T00:00:0{i}.000000Z")
        for i in range(1, 5)
    ]
    page1 = client.get("/api/history?limit=2").json()
    assert [e["batch_id"] for e in page1["entries"]] == [ids[3], ids[2]]
    assert page1["has_more"] is True

    # A brand-new, newer batch lands between page 1 and page 2 being fetched.
    new_id = _insert_playground_batch(cfg, "playground-new", "2026-01-01T00:00:09.000000Z")

    page2 = client.get(f"/api/history?limit=2&cursor={page1['next_cursor']}").json()
    assert [e["batch_id"] for e in page2["entries"]] == [ids[1], ids[0]]
    assert new_id not in [e["batch_id"] for e in page2["entries"]]
    assert page2["has_more"] is False
    assert page2["next_cursor"] is None


def test_history_response_reports_next_cursor_and_has_more(client, cfg):
    for i in range(3):
        _insert_playground_batch(cfg, f"playground-{i}", f"2026-01-01T00:00:0{i}.000000Z")

    page1 = client.get("/api/history?limit=2").json()
    assert page1["has_more"] is True
    assert isinstance(page1["next_cursor"], str) and page1["next_cursor"]

    page2 = client.get(f"/api/history?limit=2&cursor={page1['next_cursor']}").json()
    assert len(page2["entries"]) == 1
    assert page2["has_more"] is False
    assert page2["next_cursor"] is None


def test_history_limit_defaults_to_20_and_is_capped_at_100(client, cfg):
    for i in range(101):
        _insert_playground_batch(
            cfg, f"playground-{i:03d}", f"2026-01-01T00:{i // 60:02d}:{i % 60:02d}.000000Z"
        )

    default_page = client.get("/api/history").json()
    assert len(default_page["entries"]) == 20

    capped_page = client.get("/api/history?limit=1000").json()
    assert len(capped_page["entries"]) == 100


def test_history_rejects_malformed_cursor_with_422(client):
    assert client.get("/api/history?cursor=not-valid-base64!!!").status_code == 422
    assert client.get("/api/history?cursor=").status_code == 422


def test_history_page_keeps_all_images_of_each_batch_in_seq_order(client):
    client.post("/api/generate", json={"prompt": "multi", "seed": 1, "count": 4})
    _wait(client)
    entries = client.get("/api/history?limit=1").json()["entries"]
    assert len(entries) == 1
    assert [image["seq"] for image in entries[0]["images"]] == [1, 2, 3, 4]


def test_a_batch_with_no_sidecar_still_lists_with_a_null_request(client, cfg):
    from skua.db.repo import Repo

    conn = connect(Path(cfg.paths.db_path))
    Repo(conn).create_batch("playground-legacy", None, "{}", "h", "sdxl_txt2img", 0)
    conn.close()
    entries = client.get("/api/history").json()["entries"]
    assert entries[0]["request"] is None


def test_reposting_a_recorded_body_verbatim_reuses_the_batch(client, cfg):
    """Documents the idempotency that makes the `rerun` flag necessary."""
    first = client.post("/api/generate", json={"prompt": "same", "seed": 42}).json()
    _wait(client)
    body = load_request(cfg, first["batch_id"])
    again = client.post("/api/generate", json=body).json()
    _wait(client)
    assert again["batch_id"] == first["batch_id"]


def test_rerun_true_forks_a_fresh_batch_from_the_same_body(client, cfg):
    first = client.post("/api/generate", json={"prompt": "same", "seed": 42}).json()
    _wait(client)
    body = load_request(cfg, first["batch_id"]) | {"rerun": True}
    again = client.post("/api/generate", json=body).json()
    _wait(client)
    assert again["batch_id"] != first["batch_id"]


def test_excluded_image_does_not_disable_or_remove_history_rerun_request(client, cfg):
    """Pins design §6's CHANGE-1: marking every image in a batch excluded must not
    disable/remove its `entry.request` -- 다시 생성 rerun-gating on excluded images is
    JS-side UI state (untestable here per this repo's no-JS-harness convention), but
    the server-side contract it depends on -- the recorded request sidecar staying
    present and unchanged regardless of marks -- is server state and belongs pinned
    here."""
    r = client.post("/api/generate", json={"prompt": "same", "seed": 42}).json()
    _wait(client)
    for image_id in r["image_ids"]:
        client.post(f"/api/images/{image_id}/excluded", json={"value": True})

    entries = client.get("/api/history").json()["entries"]
    entry = next(e for e in entries if e["batch_id"] == r["batch_id"])
    assert entry["request"] is not None
    assert entry["request"]["prompt"] == "same"
    assert all(image["excluded"] for image in entry["images"])


# ------------------------------------------------------------------ gallery


def _insert_cli_batch(cfg, name="cli-batch"):
    """A non-`playground-` batch -- the gallery must never surface its images."""
    conn = connect(Path(cfg.paths.db_path))
    try:
        batch = Repo(conn).create_batch(name, None, "{}", f"hash-{name}", "sdxl_txt2img", 0)
        return batch.id
    finally:
        conn.close()


_UNSET = object()


def _insert_gallery_image(
    cfg,
    batch_id,
    *,
    file_key="img.png",
    sha256=_UNSET,
    created_at=None,
    model=_SD,
    prompt="a girl",
    seed=1,
    favorite=False,
    excluded=False,
    status="generated",
):
    """Insert one image row directly (bypassing the real ComfyUI run) with full
    control over the columns the gallery contracts care about -- mirrors
    `_insert_playground_batch`'s direct-Repo pattern above.

    `sha256` defaults to a deterministic value whenever `file_key` is set (mirroring
    the real invariant: a settled write sets both together) and to `None` whenever
    `file_key` is `None` -- pass `sha256=` explicitly to break that pairing, e.g. to
    simulate a `file_key` that doctor.py deliberately kept after the file vanished.
    """
    conn = connect(Path(cfg.paths.db_path))
    try:
        repo = Repo(conn)
        seq = len(repo.images(batch_id=batch_id)) + 1
        image_id = new_id()
        if sha256 is _UNSET:
            # Unique per row (images.sha256 has a UNIQUE-where-not-null index) and
            # deterministic from image_id so repeated test runs stay stable.
            sha256 = hashlib.sha256(image_id.encode()).hexdigest() if file_key is not None else None
        repo.insert_planned_images(
            [
                {
                    "id": image_id,
                    "batch_id": batch_id,
                    "seq": seq,
                    "character": "char01",
                    "style": "photorealistic",
                    "content_grade": "general",
                    "model": model,
                    "lora_json": "[]",
                    "prompt": prompt,
                    "negative_prompt": "",
                    "vars_json": "{}",
                    "seed": seed,
                    "cfg": 6.0,
                    "steps": 28,
                    "sampler": "dpmpp_2m",
                    "scheduler": "karras",
                    "width": 1024,
                    "height": 1536,
                    "file_key": file_key,
                    "sha256": sha256,
                }
            ]
        )
        conn.execute("UPDATE images SET status = ? WHERE id = ?", (status, image_id))
        if created_at is not None:
            conn.execute("UPDATE images SET created_at = ? WHERE id = ?", (created_at, image_id))
        conn.commit()
        if favorite:
            repo.set_favorite(image_id, True)
        if excluded:
            repo.set_excluded(image_id, True)
        return image_id
    finally:
        conn.close()


def test_gallery_lists_file_backed_playground_images_newest_first(client, cfg):
    playground = _insert_playground_batch(cfg, "playground-a", "2026-01-01T00:00:00.000000Z")
    cli = _insert_cli_batch(cfg)
    older = _insert_gallery_image(cfg, playground, created_at="2026-01-01T00:00:01.000000Z")
    newer = _insert_gallery_image(cfg, playground, created_at="2026-01-01T00:00:02.000000Z")
    _insert_gallery_image(
        cfg, playground, file_key=None, created_at="2026-01-01T00:00:03.000000Z"
    )  # no file -> excluded
    _insert_gallery_image(
        cfg, cli, created_at="2026-01-01T00:00:04.000000Z"
    )  # cli batch -> excluded

    images = client.get("/api/gallery").json()["images"]
    assert [img["id"] for img in images] == [newer, older]


def test_gallery_excludes_file_key_without_sha256(client, cfg):
    """`file_key` is a plan-time value doctor.py deliberately never clears, so a
    planned/generating/gen_failed/cancelled row that carries one but was never
    actually settled to a real file (no `sha256`) must not be listed -- listing it
    is exactly the /media 500-per-tile bug this test pins."""
    playground = _insert_playground_batch(cfg, "playground-a", "2026-01-01T00:00:00.000000Z")
    _insert_gallery_image(
        cfg,
        playground,
        status="gen_failed",
        file_key="a.png",
        sha256=None,
        created_at="2026-01-01T00:00:01.000000Z",
    )
    _insert_gallery_image(
        cfg,
        playground,
        status="cancelled",
        file_key="b.png",
        sha256=None,
        created_at="2026-01-01T00:00:02.000000Z",
    )

    assert client.get("/api/gallery").json()["images"] == []


def test_gallery_includes_qc_transitioned_file_backed_rows(client, cfg):
    playground = _insert_playground_batch(cfg, "playground-a", "2026-01-01T00:00:00.000000Z")
    qc_passed = _insert_gallery_image(
        cfg,
        playground,
        status="qc_auto_pass",
        created_at="2026-01-01T00:00:01.000000Z",
    )

    images = client.get("/api/gallery").json()["images"]
    assert [img["id"] for img in images] == [qc_passed]


def test_gallery_cursor_returns_each_image_once_with_created_at_id_tiebreak(client, cfg):
    playground = _insert_playground_batch(cfg, "playground-a", "2026-01-01T00:00:00.000000Z")
    # i1/i2 tie on created_at, exercising the `id` tiebreak within a page boundary.
    ids = [
        _insert_gallery_image(cfg, playground, created_at="2026-01-01T00:00:01.000000Z"),
        _insert_gallery_image(cfg, playground, created_at="2026-01-01T00:00:02.000000Z"),
        _insert_gallery_image(cfg, playground, created_at="2026-01-01T00:00:02.000000Z"),
        _insert_gallery_image(cfg, playground, created_at="2026-01-01T00:00:03.000000Z"),
        _insert_gallery_image(cfg, playground, created_at="2026-01-01T00:00:04.000000Z"),
    ]
    expected_newest_first = [ids[4], ids[3], *sorted(ids[1:3], reverse=True), ids[0]]

    seen: list[str] = []
    cursor = None
    for _ in range(10):  # generous bound so a bug can't spin the test forever
        params = {"limit": 2}
        if cursor is not None:
            params["cursor"] = cursor
        page = client.get("/api/gallery", params=params).json()
        seen.extend(img["id"] for img in page["images"])
        if not page["has_more"]:
            assert page["next_cursor"] is None
            break
        cursor = page["next_cursor"]
    else:  # pragma: no cover - defensive
        pytest.fail("pagination never terminated")

    assert seen == expected_newest_first


def test_gallery_favorite_filter_uses_database_mark(client, cfg):
    playground = _insert_playground_batch(cfg, "playground-a", "2026-01-01T00:00:00.000000Z")
    fav = _insert_gallery_image(
        cfg, playground, favorite=True, created_at="2026-01-01T00:00:01.000000Z"
    )
    _insert_gallery_image(cfg, playground, created_at="2026-01-01T00:00:02.000000Z")

    favorites_only = client.get("/api/gallery?favorite=true").json()["images"]
    assert [img["id"] for img in favorites_only] == [fav]

    unfiltered = client.get("/api/gallery").json()["images"]
    assert len(unfiltered) == 2


def test_gallery_hides_excluded_by_default_and_can_include_them(client, cfg):
    playground = _insert_playground_batch(cfg, "playground-a", "2026-01-01T00:00:00.000000Z")
    visible = _insert_gallery_image(cfg, playground, created_at="2026-01-01T00:00:01.000000Z")
    excluded_image = _insert_gallery_image(
        cfg, playground, excluded=True, created_at="2026-01-01T00:00:02.000000Z"
    )

    default_page = client.get("/api/gallery").json()["images"]
    assert [img["id"] for img in default_page] == [visible]

    shown = client.get("/api/gallery?excluded=true").json()["images"]
    assert {img["id"] for img in shown} == {visible, excluded_image}


def test_gallery_model_filter_is_exact_and_scoped_to_playground_batches(client, cfg):
    playground = _insert_playground_batch(cfg, "playground-a", "2026-01-01T00:00:00.000000Z")
    cli = _insert_cli_batch(cfg)
    a = _insert_gallery_image(
        cfg, playground, model="modelA.safetensors", created_at="2026-01-01T00:00:01.000000Z"
    )
    _insert_gallery_image(
        cfg, playground, model="modelB.safetensors", created_at="2026-01-01T00:00:02.000000Z"
    )
    _insert_gallery_image(
        cfg, cli, model="modelA.safetensors", created_at="2026-01-01T00:00:03.000000Z"
    )

    images = client.get("/api/gallery?model=modelA.safetensors").json()["images"]
    assert [img["id"] for img in images] == [a]

    available = client.get("/api/gallery").json()["available_models"]
    assert available == ["modelA.safetensors", "modelB.safetensors"]


def test_gallery_returns_seed_prompt_model_preset_and_per_image_marks(client, cfg):
    playground = _insert_playground_batch(cfg, "playground-a", "2026-01-01T00:00:00.000000Z")
    image_id = _insert_gallery_image(
        cfg,
        playground,
        model="modelA.safetensors",
        prompt="a girl",
        seed=42,
        created_at="2026-01-01T00:00:01.000000Z",
    )
    record_request(cfg, playground, {"prompt": "a girl", "seed": 42, "preset": "night-scene"})

    images = client.get("/api/gallery").json()["images"]
    assert len(images) == 1
    image = images[0]
    assert set(image) == {
        "id",
        "batch_id",
        "seq",
        "seed",
        "created_at",
        "status",
        "favorite",
        "excluded",
        "model",
        "prompt",
        "preset",
    }
    assert image["id"] == image_id
    assert image["batch_id"] == playground
    assert image["seed"] == 42
    assert image["model"] == "modelA.safetensors"
    assert image["prompt"] == "a girl"
    assert image["preset"] == "night-scene"
    assert image["favorite"] is False
    assert image["excluded"] is False


def test_gallery_legacy_batch_without_request_returns_null_preset(client, cfg):
    playground = _insert_playground_batch(cfg, "playground-legacy", "2026-01-01T00:00:00.000000Z")
    _insert_gallery_image(cfg, playground, created_at="2026-01-01T00:00:01.000000Z")

    images = client.get("/api/gallery").json()["images"]
    assert images[0]["preset"] is None


def test_gallery_mark_endpoints_remain_mutually_exclusive(client, cfg):
    playground = _insert_playground_batch(cfg, "playground-a", "2026-01-01T00:00:00.000000Z")
    image_id = _insert_gallery_image(cfg, playground, created_at="2026-01-01T00:00:01.000000Z")

    client.post(f"/api/images/{image_id}/favorite", json={"value": True})
    images = client.get("/api/gallery").json()["images"]
    assert images[0]["favorite"] is True
    assert images[0]["excluded"] is False

    client.post(f"/api/images/{image_id}/excluded", json={"value": True})
    images = client.get("/api/gallery?excluded=true").json()["images"]
    assert images[0]["favorite"] is False
    assert images[0]["excluded"] is True


def test_gallery_rejects_malformed_cursor_with_422(client):
    assert client.get("/api/gallery?cursor=not-valid-base64!!!").status_code == 422
    assert client.get("/api/gallery?cursor=").status_code == 422


def test_history_and_gallery_cursors_are_not_cross_feedable(client, cfg):
    """`/api/history` and `/api/gallery` each use `encode_cursor`/`decode_cursor` over
    a different id space (batch vs. image) and a different keyset query -- feeding one
    endpoint's cursor to the other must 422, not silently paginate wrong-page-200."""
    b1 = _insert_playground_batch(cfg, "playground-a", "2026-01-01T00:00:00.000000Z")
    b2 = _insert_playground_batch(cfg, "playground-b", "2026-01-01T00:00:01.000000Z")
    _insert_gallery_image(cfg, b1, created_at="2026-01-01T00:00:01.000000Z")
    _insert_gallery_image(cfg, b2, created_at="2026-01-01T00:00:02.000000Z")

    history_cursor = client.get("/api/history?limit=1").json()["next_cursor"]
    gallery_cursor = client.get("/api/gallery?limit=1").json()["next_cursor"]
    assert history_cursor and gallery_cursor

    assert client.get(f"/api/gallery?cursor={history_cursor}").status_code == 422
    assert client.get(f"/api/history?cursor={gallery_cursor}").status_code == 422


def test_gallery_limit_defaults_to_20_and_is_capped_at_100(client, cfg):
    playground = _insert_playground_batch(cfg, "playground-a", "2026-01-01T00:00:00.000000Z")
    for i in range(101):
        _insert_gallery_image(
            cfg, playground, created_at=f"2026-01-01T00:{i // 60:02d}:{i % 60:02d}.000000Z"
        )

    default_page = client.get("/api/gallery").json()
    assert len(default_page["images"]) == 20

    capped_page = client.get("/api/gallery?limit=1000").json()
    assert len(capped_page["images"]) == 100


# ------------------------------------------------------------------ A/B


def test_ab_runs_two_batches_on_the_same_seed(client):
    r = client.post(
        "/api/ab",
        json={
            "seed": 123,
            "a": {"prompt": "a girl, version A"},
            "b": {"prompt": "a girl, version B"},
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["seed"] == 123
    assert body["a"]["batch_id"] != body["b"]["batch_id"]
    _wait(client)

    for side in ("a", "b"):
        statuses = [
            row["status"] for row in client.get(f"/api/batch/{body[side]['batch_id']}").json()
        ]
        assert statuses == ["generated"]
    seeds_a = [row["seed"] for row in client.get(f"/api/batch/{body['a']['batch_id']}").json()]
    seeds_b = [row["seed"] for row in client.get(f"/api/batch/{body['b']['batch_id']}").json()]
    assert seeds_a == seeds_b == [123]


def test_ab_with_no_seed_still_uses_one_shared_random_seed(client):
    body = client.post(
        "/api/ab", json={"seed": None, "a": {"prompt": "A"}, "b": {"prompt": "B"}}
    ).json()
    _wait(client)
    assert isinstance(body["seed"], int)
    seeds_a = [row["seed"] for row in client.get(f"/api/batch/{body['a']['batch_id']}").json()]
    seeds_b = [row["seed"] for row in client.get(f"/api/batch/{body['b']['batch_id']}").json()]
    assert seeds_a == seeds_b == [body["seed"]]


def test_ab_with_two_identical_sides_still_produces_two_batches(client):
    body = client.post(
        "/api/ab", json={"seed": 5, "a": {"prompt": "same"}, "b": {"prompt": "same"}}
    ).json()
    _wait(client)
    assert body["a"]["batch_id"] != body["b"]["batch_id"]


def test_ab_while_a_generation_is_running_enqueues_instead_of_409(client, monkeypatch):
    """docs/superpowers/plans/2026-09-04-generation-queue.md, Task 1: superseded the old
    busy-409 -- see test_playground_queue.py for the full contract."""
    release = threading.Event()

    def blocking(repo, storage, c, batch_id, config, on_progress=None, cancel_event=None):
        release.wait(timeout=5)
        return _fake_run(repo, storage, c, batch_id, config)

    monkeypatch.setattr(playground_app_module, "run_batch", blocking)
    assert client.post("/api/generate", json={"prompt": "first"}).status_code == 200
    first = client.app.state.last_thread
    ab_response = client.post(
        "/api/ab", json={"seed": 1, "a": {"prompt": "A"}, "b": {"prompt": "B"}}
    )
    assert ab_response.status_code == 200
    assert ab_response.json()["queued"] is True
    assert ab_response.json()["position"] == 1
    release.set()
    first.join(timeout=5)


def test_ab_records_a_history_sidecar_for_both_sides(client, cfg):
    body = client.post(
        "/api/ab", json={"seed": 9, "a": {"prompt": "A"}, "b": {"prompt": "B"}}
    ).json()
    _wait(client)
    assert load_request(cfg, body["a"]["batch_id"])["prompt"] == "A"
    assert load_request(cfg, body["b"]["batch_id"])["prompt"] == "B"


# ------------------------------------------------------------------ seed / count (verification)


def test_a_fixed_seed_produces_deterministic_incrementing_seeds(client):
    r = client.post("/api/generate", json={"prompt": "a girl", "seed": 500, "count": 3})
    _wait(client)
    seeds = [row["seed"] for row in client.get(f"/api/batch/{r.json()['batch_id']}").json()]
    assert seeds == [500, 501, 502]


def test_an_omitted_seed_is_random_and_two_runs_differ(client):
    first = client.post("/api/generate", json={"prompt": "a girl", "count": 1}).json()
    _wait(client)
    second = client.post("/api/generate", json={"prompt": "a girl", "count": 1}).json()
    _wait(client)
    seed_one = client.get(f"/api/batch/{first['batch_id']}").json()[0]["seed"]
    seed_two = client.get(f"/api/batch/{second['batch_id']}").json()[0]["seed"]
    assert seed_one != seed_two


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_batch_count_one_through_four_is_accepted(client, count):
    r = client.post("/api/generate", json={"prompt": "a girl", "count": count})
    assert r.status_code == 200
    assert len(r.json()["image_ids"]) == count
    _wait(client)


# ------------------------------------------------------------------ reused (idempotent repost)


def test_generate_marks_reused_when_repost_matches_a_completed_batch(client):
    first = client.post("/api/generate", json={"prompt": "same", "seed": 42}).json()
    assert first["reused"] is False
    _wait(client)

    again = client.post("/api/generate", json={"prompt": "same", "seed": 42}).json()
    assert again["reused"] is True
    assert again["batch_id"] == first["batch_id"]
    assert again["image_ids"] == first["image_ids"]


def test_reused_is_false_when_the_batch_has_not_finished_generating(client, monkeypatch):
    """A byte-identical repost of a batch that hasn't finished (still `planned`) is not
    `reused` -- the point of `reused` is "you got old finished images back", not merely
    "this hash already exists". Since the generation-queue design (docs/superpowers/
    plans/2026-09-04-generation-queue.md), a repost while the first run is still in
    flight is deduplicated to the same *current* queue entry instead of 409ing --
    `reused` is still False (nothing has finished yet), but `deduplicated` is True and
    no second entry/execution is created."""
    release = threading.Event()

    def blocking(repo, storage, c, batch_id, config, on_progress=None, cancel_event=None):
        release.wait(timeout=5)
        return _fake_run(repo, storage, c, batch_id, config)

    monkeypatch.setattr(playground_app_module, "run_batch", blocking)
    first = client.post("/api/generate", json={"prompt": "same", "seed": 3}).json()
    assert first["reused"] is False

    repost = client.post("/api/generate", json={"prompt": "same", "seed": 3})
    assert repost.status_code == 200
    repost_body = repost.json()
    assert repost_body["reused"] is False
    assert repost_body["deduplicated"] is True
    assert repost_body["batch_id"] == first["batch_id"]
    assert repost_body["entry_id"] == first["entry_id"]
    assert repost_body["queued"] is False
    assert repost_body["position"] == 0

    release.set()
    client.app.state.last_thread.join(timeout=5)


def test_rerun_true_is_never_reused_even_when_content_is_identical(client, cfg):
    first = client.post("/api/generate", json={"prompt": "same", "seed": 8}).json()
    _wait(client)
    body = load_request(cfg, first["batch_id"]) | {"rerun": True}
    again = client.post("/api/generate", json=body).json()
    assert again["reused"] is False
    assert again["batch_id"] != first["batch_id"]


# ------------------------------------------------------------------ background-thread failure


def test_run_thread_exception_marks_still_planned_images_gen_failed(client, monkeypatch):
    """An exception outside run_batch's own per-row handling (e.g. ComfyUI unreachable at
    connect time) must not leave images stuck `planned` forever -- the poller would spin on
    them indefinitely with no way to notice anything went wrong."""

    def boom(repo, storage, c, batch_id, config, on_progress=None, cancel_event=None):
        raise RuntimeError("comfyui unreachable")

    monkeypatch.setattr(playground_app_module, "run_batch", boom)
    r = client.post("/api/generate", json={"prompt": "will fail", "count": 2})
    assert r.status_code == 200
    _wait(client)

    rows = client.get(f"/api/batch/{r.json()['batch_id']}").json()
    assert [row["status"] for row in rows] == ["gen_failed", "gen_failed"]
