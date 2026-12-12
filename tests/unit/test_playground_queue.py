"""Server queue coordinator + API contracts -- Task 1 of docs/superpowers/plans/
2026-09-04-generation-queue.md.

Covers the design's Task-1 pytest contract list: admission (queue instead of 409),
FIFO ordering (including A/B legs), single-run-batch-in-flight, the enqueue-vs-
worker-exit strand race, response-shape/queue-metadata, `GET /api/status`'s new
`queue`/`queued_count`/`max_queue_depth` fields and its `running` contract, the
ten-entry admission limit, and deduplication (reused / current / waiting / rerun).

Cancellation and restart-recovery contracts are Task 2's (docs/superpowers/plans/
2026-09-04-generation-queue.md, task breakdown #2) and are deliberately not covered
here -- `POST /api/cancel`'s existing current-entry behaviour is exercised by
test_playground_cancel.py, unchanged by this file.

Follows test_playground_status.py's fixture idioms (`app_client`,
`_fake_run_batch_immediate`, blocking-`run_batch` monkeypatches with
`threading.Event` gates) rather than importing them, matching how every
`test_playground_*.py` file keeps its own copy.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from skua.config import PlaygroundConfig, load_config
from skua.db.engine import connect
from skua.db.repo import Repo
from skua.generate.runner import RunReport
from skua.playground import app as playground_app_module
from skua.playground.app import QueueEntry, create_app
from skua.playground.store import playground_dir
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
    monkeypatch.setattr(playground_app_module, "_last_model", None)
    yield client, db_path, config
    client.close()


def _history_files(config) -> list[Path]:
    history_dir = playground_dir(config) / "history"
    return sorted(history_dir.glob("*.json")) if history_dir.exists() else []


def _drain(client, timeout: float = 5) -> None:
    """Wait until the queue is fully idle (`running is False` and `queued_count == 0`).

    A naive `client.app.state.last_thread.join(...)` is not safe here: the drain
    worker can legitimately exit and be replaced by a *new* thread object between two
    entries (design §2, "one drain worker per non-empty queue epoch" -- exercised
    directly by `test_worker_exit_racing_with_enqueue_does_not_strand_entry`). A test
    that joins whichever thread `last_thread` happened to reference at one point in
    time can return while a later worker thread is still alive and running in the
    background. Because `run_batch` is monkeypatched at module scope
    (`playground_app_module.run_batch`), a daemon thread that outlives its own test
    function can then call the *next* test's fake once that test installs its own
    monkeypatch -- observed as this file's `test_only_one_run_batch_call_is_in_flight_
    at_any_time` flaking under full-suite load (two `active` increments from two
    different tests' worker threads, not a real app.py concurrency bug). Polling the
    HTTP-visible queue state instead is robust to which physical thread is doing the
    draining.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = client.get("/api/status").json()
        if not status["running"] and status["queued_count"] == 0:
            return
        time.sleep(0.005)
    raise AssertionError("queue did not drain to idle within timeout")


def _fake_run_batch_immediate(
    repo, storage, client, batch_id, config, on_progress=None, cancel_event=None
):
    images = repo.images(batch_id=batch_id)
    for image in images:
        repo.transition(image.id, allowed_from={"planned"}, to="generating", actor="test")
        repo.transition(image.id, allowed_from={"generating"}, to="generated", actor="test")
    return RunReport(generated=len(images), failed=0, skipped=0)


# Every `_Gate` ever constructed by this test module, so the autouse teardown below
# can unblock any of them regardless of which test function created it -- see that
# fixture's docstring for why this matters (leaked drain workers, tests/conftest.py's
# `_no_leaked_playground_queue_workers`).
_ALL_GATES: list[_Gate] = []


class _Gate:
    """One `threading.Event` per batch id, auto-created on first touch from either
    side -- lets a test submit a request (learning its batch id from the HTTP
    response) and only *afterwards* decide when that batch's fake `run_batch` may
    proceed, without a race between "submit" and "arm the gate"."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._gates: dict[str, threading.Event] = {}
        self._entered: dict[str, threading.Event] = {}
        _ALL_GATES.append(self)

    def _get(self, store: dict[str, threading.Event], batch_id: str) -> threading.Event:
        with self._lock:
            return store.setdefault(batch_id, threading.Event())

    def release(self, batch_id: str) -> None:
        self._get(self._gates, batch_id).set()

    def release_all(self) -> None:
        """Set every gate/entered event this instance has ever created (not just
        ones a passing test happened to `release()` itself), so a drain worker still
        parked inside `fake_run_batch`'s `.wait()` -- e.g. because the test failed an
        assertion before it got around to releasing every batch -- wakes up
        immediately instead of a few seconds later, mid the *next* test. Called from
        this module's autouse teardown fixture, never by test bodies directly."""
        with self._lock:
            events = [*self._gates.values(), *self._entered.values()]
        for event in events:
            event.set()

    def wait_entered(self, batch_id: str, timeout: float = 5) -> bool:
        return self._get(self._entered, batch_id).wait(timeout=timeout)

    def fake_run_batch(self, order: list[str] | None = None):
        def fake(repo, storage, client_, batch_id, config, on_progress=None, cancel_event=None):
            if order is not None:
                order.append(batch_id)
            self._get(self._entered, batch_id).set()
            self._get(self._gates, batch_id).wait(timeout=5)
            return _fake_run_batch_immediate(repo, storage, client_, batch_id, config)

        return fake


@pytest.fixture(autouse=True)
def _release_leaked_gates_after_test():
    """Unblocks every `_Gate` created during this test as soon as the test function
    returns, whether it passed, failed, or errored.

    Mechanism this closes off (reviewer-verified, see tests/conftest.py's
    `_no_leaked_playground_queue_workers` for the full cross-test corruption story):
    `run_batch` is monkeypatched at MODULE scope, and the drain worker is a bare
    daemon thread with nothing joining it. If a test ends while its worker is still
    blocked inside `_Gate.fake_run_batch`'s `wait(timeout=5)` -- e.g. an assertion
    failed before the test called `gate.release()` for every batch it submitted --
    that thread outlives the test function and only wakes up on its own five seconds
    later, by which point a *different* test's monkeypatch may already be installed.
    Setting every event this module's gates have ever created, right after each test
    body finishes, means no worker is ever left waiting past its own test.
    """
    yield
    for gate in _ALL_GATES:
        gate.release_all()
    _ALL_GATES.clear()


# --------------------------------------------------------------- admission: no more 409


def test_generate_while_running_enqueues_instead_of_returning_409(app_client, monkeypatch):
    client, _db_path, _config = app_client
    gate = _Gate()
    monkeypatch.setattr(playground_app_module, "run_batch", gate.fake_run_batch())

    r1 = client.post("/api/generate", json={"prompt": "first"})
    assert r1.status_code == 200
    batch_a = r1.json()["batch_id"]
    assert gate.wait_entered(batch_a)

    r2 = client.post("/api/generate", json={"prompt": "second"})
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["queued"] is True
    assert body2["position"] == 1
    assert body2["entry_id"] is not None

    gate.release(batch_a)
    gate.release(body2["batch_id"])
    _drain(client, timeout=5)


def test_ab_while_running_is_one_atomic_queue_entry_with_two_ordered_batches(
    app_client, monkeypatch
):
    client, _db_path, _config = app_client
    gate = _Gate()
    monkeypatch.setattr(playground_app_module, "run_batch", gate.fake_run_batch())

    r1 = client.post("/api/generate", json={"prompt": "first"})
    assert r1.status_code == 200
    batch_a = r1.json()["batch_id"]
    assert gate.wait_entered(batch_a)

    r2 = client.post(
        "/api/ab", json={"seed": 1, "a": {"prompt": "A side"}, "b": {"prompt": "B side"}}
    )
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["queued"] is True
    assert body2["position"] == 1
    entry_id = body2["entry_id"]
    assert entry_id is not None
    a_batch = body2["a"]["batch_id"]
    b_batch = body2["b"]["batch_id"]
    assert a_batch != b_batch

    status = client.get("/api/status").json()
    assert status["queued_count"] == 1
    assert len(status["queue"]) == 1
    queued_entry = status["queue"][0]
    assert queued_entry["entry_id"] == entry_id
    assert queued_entry["position"] == 1
    assert queued_entry["kind"] == "ab"
    assert queued_entry["batch_ids"] == [a_batch, b_batch]

    gate.release(batch_a)
    gate.release(a_batch)
    gate.release(b_batch)
    _drain(client, timeout=5)


# ------------------------------------------------------------------------- ordering


def test_fifo_worker_runs_entries_and_ab_legs_in_exact_submission_order(app_client, monkeypatch):
    client, _db_path, _config = app_client
    order: list[str] = []
    gate = _Gate()
    monkeypatch.setattr(playground_app_module, "run_batch", gate.fake_run_batch(order))

    r_a = client.post("/api/generate", json={"prompt": "A"})
    assert r_a.status_code == 200
    batch_a = r_a.json()["batch_id"]
    assert gate.wait_entered(batch_a)

    r_b = client.post("/api/generate", json={"prompt": "B"})
    assert r_b.status_code == 200
    batch_b = r_b.json()["batch_id"]
    assert r_b.json()["position"] == 1

    r_ab = client.post(
        "/api/ab", json={"seed": 7, "a": {"prompt": "X side"}, "b": {"prompt": "Y side"}}
    )
    assert r_ab.status_code == 200
    assert r_ab.json()["position"] == 2
    batch_x = r_ab.json()["a"]["batch_id"]
    batch_y = r_ab.json()["b"]["batch_id"]

    # A is running; nothing else has started yet.
    assert order == [batch_a]

    gate.release(batch_a)
    assert gate.wait_entered(batch_b)
    assert order == [batch_a, batch_b]  # B promoted next, strictly after A

    gate.release(batch_b)
    assert gate.wait_entered(batch_x)
    assert order == [batch_a, batch_b, batch_x]  # A/B's first leg, not skipped ahead of

    gate.release(batch_x)
    assert gate.wait_entered(batch_y)
    assert order == [batch_a, batch_b, batch_x, batch_y]  # second leg strictly after first

    gate.release(batch_y)
    _drain(client, timeout=5)
    assert order == [batch_a, batch_b, batch_x, batch_y]


def test_only_one_run_batch_call_is_in_flight_at_any_time(app_client, monkeypatch):
    client, _db_path, _config = app_client
    active = 0
    max_active = 0
    counter_lock = threading.Lock()
    order: list[str] = []
    gate = _Gate()

    def fake(repo, storage, client_, batch_id, config, on_progress=None, cancel_event=None):
        nonlocal active, max_active
        order.append(batch_id)
        with counter_lock:
            active += 1
            max_active = max(max_active, active)
        gate.release(batch_id)  # arm immediately -- proves sequencing, not gating, protects us
        gate.wait_entered(batch_id, timeout=0.01)  # no-op; keeps `_Gate` API symmetric
        time.sleep(0.02)
        with counter_lock:
            active -= 1
        return _fake_run_batch_immediate(repo, storage, client_, batch_id, config)

    monkeypatch.setattr(playground_app_module, "run_batch", fake)

    batch_ids = []
    for prompt in ("one", "two", "three"):
        r = client.post("/api/generate", json={"prompt": prompt})
        assert r.status_code == 200
        batch_ids.append(r.json()["batch_id"])

    _drain(client, timeout=5)
    assert max_active == 1
    assert order == batch_ids


def test_worker_exit_racing_with_enqueue_does_not_strand_entry(app_client, monkeypatch):
    """Stress the "check empty / exit / enqueue / start replacement" race (design §2):
    fire several rapid, unblocked, concurrent submissions per round so the drain
    worker frequently finishes its queue right as another thread is enqueueing -- if
    that race ever stranded an entry (added to `waiting` while no worker was left to
    drain it, or dropped because a fresh worker start lost to a promote), some batch
    would sit forever unfinished. Several rounds increase how often the race window
    is actually hit; each round stays comfortably under `MAX_QUEUE_DEPTH` so a
    genuine capacity 429 (a different, already-covered contract) never masks this
    one.
    """
    client, db_path, _config = app_client
    monkeypatch.setattr(playground_app_module, "run_batch", _fake_run_batch_immediate)

    def submit(client, round_index: int, i: int, batch_ids: list[str], ids_lock: threading.Lock):
        r = client.post("/api/generate", json={"prompt": f"race {round_index}-{i}", "count": 1})
        assert r.status_code == 200
        with ids_lock:
            batch_ids.append(r.json()["batch_id"])

    conn = connect(db_path)
    repo = Repo(conn)

    for round_index in range(6):
        batch_ids: list[str] = []
        ids_lock = threading.Lock()
        threads = [
            threading.Thread(target=submit, args=(client, round_index, i, batch_ids, ids_lock))
            for i in range(8)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert len(batch_ids) == 8

        deadline = time.monotonic() + 10
        statuses: dict[str, set[str]] = {}
        while time.monotonic() < deadline:
            statuses = {bid: {img.status for img in repo.images(batch_id=bid)} for bid in batch_ids}
            if all(s == {"generated"} for s in statuses.values()):
                break
            time.sleep(0.01)

        stuck = {bid: s for bid, s in statuses.items() if s != {"generated"}}
        assert not stuck, f"round {round_index}: stranded/unsettled batches: {stuck}"

    conn.close()


# ----------------------------------------------------------------- response shape


def test_generate_response_preserves_existing_fields_and_adds_queue_metadata(
    app_client, monkeypatch
):
    client, _db_path, _config = app_client
    monkeypatch.setattr(playground_app_module, "run_batch", _fake_run_batch_immediate)

    r = client.post("/api/generate", json={"prompt": "a girl", "count": 2})
    assert r.status_code == 200
    body = r.json()
    # existing fields, unchanged shape
    assert isinstance(body["batch_id"], str) and body["batch_id"]
    assert isinstance(body["image_ids"], list) and len(body["image_ids"]) == 2
    assert body["prompt"] == "a girl"
    assert body["reused"] is False
    # added queue metadata
    assert body["entry_id"] is not None
    assert body["queued"] is False
    assert body["position"] == 0
    assert body["deduplicated"] is False

    _drain(client, timeout=5)


def test_ab_response_preserves_existing_shape_and_adds_queue_metadata(app_client, monkeypatch):
    client, _db_path, _config = app_client
    monkeypatch.setattr(playground_app_module, "run_batch", _fake_run_batch_immediate)

    r = client.post("/api/ab", json={"seed": 42, "a": {"prompt": "A"}, "b": {"prompt": "B"}})
    assert r.status_code == 200
    body = r.json()
    # existing fields, unchanged shape
    assert body["seed"] == 42
    assert isinstance(body["a"]["batch_id"], str) and body["a"]["batch_id"]
    assert isinstance(body["a"]["image_ids"], list)
    assert isinstance(body["b"]["batch_id"], str) and body["b"]["batch_id"]
    assert isinstance(body["b"]["image_ids"], list)
    # added queue metadata
    assert body["entry_id"] is not None
    assert body["queued"] is False
    assert body["position"] == 0
    assert body["deduplicated"] is False

    _drain(client, timeout=5)


def test_immediately_promoted_entry_reports_queued_false_position_zero(app_client, monkeypatch):
    client, _db_path, _config = app_client
    monkeypatch.setattr(playground_app_module, "run_batch", _fake_run_batch_immediate)

    r = client.post("/api/generate", json={"prompt": "idle promotion"})
    assert r.status_code == 200
    body = r.json()
    assert body["queued"] is False
    assert body["position"] == 0

    _drain(client, timeout=5)


def test_waiting_positions_are_one_based_and_recompute_after_completion(app_client, monkeypatch):
    client, _db_path, _config = app_client
    gate = _Gate()
    monkeypatch.setattr(playground_app_module, "run_batch", gate.fake_run_batch())

    r_a = client.post("/api/generate", json={"prompt": "A"})
    batch_a = r_a.json()["batch_id"]
    assert gate.wait_entered(batch_a)

    r_b = client.post("/api/generate", json={"prompt": "B"})
    r_c = client.post("/api/generate", json={"prompt": "C"})
    r_d = client.post("/api/generate", json={"prompt": "D"})
    assert r_b.json()["position"] == 1
    assert r_c.json()["position"] == 2
    assert r_d.json()["position"] == 3
    batch_b = r_b.json()["batch_id"]
    batch_c = r_c.json()["batch_id"]
    batch_d = r_d.json()["batch_id"]

    gate.release(batch_a)
    assert gate.wait_entered(batch_b)  # B promoted to current

    status = client.get("/api/status").json()
    by_batch = {e["batch_ids"][0]: e["position"] for e in status["queue"]}
    assert by_batch == {batch_c: 1, batch_d: 2}

    gate.release(batch_b)
    gate.release(batch_c)
    gate.release(batch_d)
    _drain(client, timeout=5)


# ------------------------------------------------------------------------- status


def test_status_keeps_current_batches_and_lists_waiting_queue_entries(app_client, monkeypatch):
    client, _db_path, _config = app_client
    gate = _Gate()
    monkeypatch.setattr(playground_app_module, "run_batch", gate.fake_run_batch())

    r_a = client.post("/api/generate", json={"prompt": "A", "count": 2})
    batch_a = r_a.json()["batch_id"]
    assert gate.wait_entered(batch_a)

    r_b = client.post("/api/generate", json={"prompt": "B"})
    batch_b = r_b.json()["batch_id"]
    r_c = client.post("/api/generate", json={"prompt": "C"})
    batch_c = r_c.json()["batch_id"]

    status = client.get("/api/status").json()
    assert status["running"] is True
    assert len(status["batches"]) == 1
    assert status["batches"][0]["id"] == batch_a
    assert len(status["batches"][0]["images"]) == 2

    assert status["queued_count"] == 2
    assert status["max_queue_depth"] == 10
    assert [e["batch_ids"][0] for e in status["queue"]] == [batch_b, batch_c]
    assert [e["position"] for e in status["queue"]] == [1, 2]
    for entry in status["queue"]:
        assert entry["kind"] == "generate"
        assert entry["entry_id"]
        assert entry["enqueued_at"]
        assert len(entry["batches"]) == 1
        assert entry["batches"][0]["status"] == "pending"

    gate.release(batch_a)
    gate.release(batch_b)
    gate.release(batch_c)
    _drain(client, timeout=5)


def test_status_get_does_not_mutate_batch_or_image_state(app_client, monkeypatch):
    client, db_path, _config = app_client
    gate = _Gate()
    monkeypatch.setattr(playground_app_module, "run_batch", gate.fake_run_batch())

    r_a = client.post("/api/generate", json={"prompt": "A"})
    batch_a = r_a.json()["batch_id"]
    assert gate.wait_entered(batch_a)
    r_b = client.post("/api/generate", json={"prompt": "B"})
    batch_b = r_b.json()["batch_id"]

    conn = connect(db_path)
    repo = Repo(conn)

    def snapshot():
        return {
            bid: (
                repo.get_batch(bid).status,  # type: ignore[union-attr]
                [(i.id, i.status) for i in repo.images(batch_id=bid)],
            )
            for bid in (batch_a, batch_b)
        }

    before = snapshot()
    for _ in range(3):
        r = client.get("/api/status")
        assert r.status_code == 200
    after = snapshot()
    assert before == after
    conn.close()

    gate.release(batch_a)
    gate.release(batch_b)
    _drain(client, timeout=5)


def test_status_running_depends_on_current_entry_not_idle_worker_liveness(app_client):
    """design decision "status_running_depends_on_current_entry_not_idle_worker_
    liveness": `running` must be derived purely from `queue_state.current`, never
    from whether a drain worker thread happens to be alive. Constructs a `current`
    entry directly against the queue-state introspection hook without ever starting
    a worker, and confirms `/api/status` still reports `running: True`."""
    client, db_path, config = app_client
    from skua.db.repo import Repo
    from skua.generate.runner import plan_batch
    from skua.playground.spec_builder import build_batch_spec
    from skua.util import utc_now_iso

    conn = connect(db_path)
    repo = Repo(conn)
    spec = build_batch_spec(
        prompt="no worker behind this",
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
    conn.close()

    queue_state = client.app.state.queue_state
    assert queue_state.worker is None  # nothing has ever run through this app instance

    queue_state.current = QueueEntry(
        id=batch.id,
        batch_ids=[batch.id],
        enqueued_at=utc_now_iso(),
        cancel_event=threading.Event(),
        kind="generate",
    )
    queue_state.started_at = utc_now_iso()
    queue_state.current_leg_index = 1

    assert queue_state.worker is None  # still no worker thread anywhere

    status = client.get("/api/status").json()
    assert status["running"] is True
    assert status["batches"][0]["id"] == batch.id


# -------------------------------------------------------------------------- limit


def test_queue_limit_counts_entries_not_batches_and_excludes_current(app_client, monkeypatch):
    client, _db_path, _config = app_client
    gate = _Gate()
    monkeypatch.setattr(playground_app_module, "run_batch", gate.fake_run_batch())

    r_a = client.post("/api/generate", json={"prompt": "current"})
    batch_a = r_a.json()["batch_id"]
    assert gate.wait_entered(batch_a)

    # One A/B entry (2 batches) plus 9 plain generates = 10 waiting entries, all
    # admitted -- entries are counted, not batches, and `current` (A) doesn't count.
    ab = client.post("/api/ab", json={"seed": 1, "a": {"prompt": "X"}, "b": {"prompt": "Y"}})
    assert ab.status_code == 200
    assert ab.json()["position"] == 1

    for i in range(9):
        r = client.post("/api/generate", json={"prompt": f"waiting {i}"})
        assert r.status_code == 200
        assert r.json()["position"] == i + 2

    status = client.get("/api/status").json()
    assert status["queued_count"] == 10

    # The 11th distinct waiting entry is rejected.
    over = client.post("/api/generate", json={"prompt": "one too many"})
    assert over.status_code == 429

    gate.release(batch_a)
    for entry in status["queue"]:
        for bid in entry["batch_ids"]:
            gate.release(bid)
    _drain(client, timeout=10)


def test_queue_full_returns_structured_korean_429_without_planning_or_sidecar_write(
    app_client, monkeypatch
):
    client, db_path, config = app_client
    gate = _Gate()
    monkeypatch.setattr(playground_app_module, "run_batch", gate.fake_run_batch())

    r_a = client.post("/api/generate", json={"prompt": "current"})
    batch_a = r_a.json()["batch_id"]
    assert gate.wait_entered(batch_a)

    queued_batches = []
    for i in range(10):
        r = client.post("/api/generate", json={"prompt": f"waiting {i}"})
        assert r.status_code == 200
        queued_batches.append(r.json()["batch_id"])

    conn = connect(db_path)
    repo = Repo(conn)
    batches_before = len(repo.batches())
    history_before = len(_history_files(config))
    conn.close()

    over = client.post("/api/generate", json={"prompt": "brand new, never seen before"})
    assert over.status_code == 429
    detail = over.json()["detail"]
    assert detail["code"] == "generation_queue_full"
    assert detail["message"] == "생성 대기열이 가득 찼습니다. 잠시 후 다시 시도해 주세요."
    assert detail["max_depth"] == 10
    assert detail["queued_count"] == 10

    conn = connect(db_path)
    repo = Repo(conn)
    assert len(repo.batches()) == batches_before
    conn.close()
    assert len(_history_files(config)) == history_before

    gate.release(batch_a)
    for bid in queued_batches:
        gate.release(bid)
    _drain(client, timeout=10)


# ---------------------------------------------------------------- deduplication


def test_completed_identical_request_is_reused_even_when_queue_is_full(app_client, monkeypatch):
    client, db_path, _config = app_client
    monkeypatch.setattr(playground_app_module, "run_batch", _fake_run_batch_immediate)

    first = client.post("/api/generate", json={"prompt": "same content", "seed": 99})
    assert first.status_code == 200
    original_batch_id = first.json()["batch_id"]
    _drain(client, timeout=5)

    conn = connect(db_path)
    repo = Repo(conn)
    assert all(img.status == "generated" for img in repo.images(batch_id=original_batch_id))
    conn.close()

    # Fill the queue completely with unrelated blocking work.
    gate = _Gate()
    monkeypatch.setattr(playground_app_module, "run_batch", gate.fake_run_batch())
    r_a = client.post("/api/generate", json={"prompt": "current filler"})
    batch_a = r_a.json()["batch_id"]
    assert gate.wait_entered(batch_a)
    queued_batches = []
    for i in range(10):
        r = client.post("/api/generate", json={"prompt": f"filler {i}"})
        assert r.status_code == 200
        queued_batches.append(r.json()["batch_id"])

    repost = client.post("/api/generate", json={"prompt": "same content", "seed": 99})
    assert repost.status_code == 200
    repost_body = repost.json()
    assert repost_body["reused"] is True
    assert repost_body["batch_id"] == original_batch_id
    assert repost_body["entry_id"] is None
    assert repost_body["queued"] is False
    assert repost_body["position"] is None
    assert repost_body["deduplicated"] is False

    gate.release(batch_a)
    for bid in queued_batches:
        gate.release(bid)
    _drain(client, timeout=10)


def test_identical_active_request_is_deduplicated_without_second_execution(app_client, monkeypatch):
    client, _db_path, _config = app_client
    calls: list[str] = []
    gate = _Gate()
    inner_fake = gate.fake_run_batch()

    def counting_fake(*args: Any, **kwargs: Any):
        calls.append(args[3])  # batch_id positional arg
        return inner_fake(*args, **kwargs)

    monkeypatch.setattr(playground_app_module, "run_batch", counting_fake)

    r1 = client.post("/api/generate", json={"prompt": "dup content", "seed": 7})
    assert r1.status_code == 200
    body1 = r1.json()
    assert gate.wait_entered(body1["batch_id"])

    r2 = client.post("/api/generate", json={"prompt": "dup content", "seed": 7})
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["reused"] is False
    assert body2["deduplicated"] is True
    assert body2["batch_id"] == body1["batch_id"]
    assert body2["entry_id"] == body1["entry_id"]
    assert body2["queued"] is False
    assert body2["position"] == 0

    status = client.get("/api/status").json()
    assert status["queued_count"] == 0  # no second entry was ever admitted

    gate.release(body1["batch_id"])
    _drain(client, timeout=5)
    assert calls == [body1["batch_id"]]  # run_batch was only ever called once


def test_identical_waiting_request_returns_same_entry_and_current_position(app_client, monkeypatch):
    client, _db_path, _config = app_client
    gate = _Gate()
    monkeypatch.setattr(playground_app_module, "run_batch", gate.fake_run_batch())

    r_a = client.post("/api/generate", json={"prompt": "current"})
    batch_a = r_a.json()["batch_id"]
    assert gate.wait_entered(batch_a)

    r_b = client.post("/api/generate", json={"prompt": "dup waiting", "seed": 3})
    assert r_b.status_code == 200
    body_b = r_b.json()
    assert body_b["queued"] is True
    assert body_b["position"] == 1

    r_b2 = client.post("/api/generate", json={"prompt": "dup waiting", "seed": 3})
    assert r_b2.status_code == 200
    body_b2 = r_b2.json()
    assert body_b2["deduplicated"] is True
    assert body_b2["reused"] is False
    assert body_b2["entry_id"] == body_b["entry_id"]
    assert body_b2["batch_id"] == body_b["batch_id"]
    assert body_b2["queued"] is True
    assert body_b2["position"] == 1

    status = client.get("/api/status").json()
    assert status["queued_count"] == 1  # duplicate never grew the waiting queue

    gate.release(batch_a)
    gate.release(body_b["batch_id"])
    _drain(client, timeout=5)


def test_rerun_true_always_forks_and_enqueues_a_distinct_entry(app_client, monkeypatch):
    client, _db_path, _config = app_client
    monkeypatch.setattr(playground_app_module, "run_batch", _fake_run_batch_immediate)

    first = client.post("/api/generate", json={"prompt": "rerun me", "seed": 11})
    assert first.status_code == 200
    first_body = first.json()
    _drain(client, timeout=5)

    rerun = client.post("/api/generate", json={"prompt": "rerun me", "seed": 11, "rerun": True})
    assert rerun.status_code == 200
    rerun_body = rerun.json()
    assert rerun_body["batch_id"] != first_body["batch_id"]
    assert rerun_body["entry_id"] != first_body["entry_id"]
    assert rerun_body["reused"] is False
    assert rerun_body["deduplicated"] is False

    _drain(client, timeout=5)


def test_tracked_entry_dedup_succeeds_even_when_queue_is_full(app_client, monkeypatch):
    """Reviewer Minor: `_classify`'s `tracked_entry` branch in `generate()` returns
    (dedup) before `_check_capacity()` ever runs -- a duplicate of an already-waiting
    entry must succeed even when the ten-entry waiting queue is completely full,
    unlike a genuinely new request, which 429s in that state."""
    client, _db_path, _config = app_client
    gate = _Gate()
    monkeypatch.setattr(playground_app_module, "run_batch", gate.fake_run_batch())

    r_a = client.post("/api/generate", json={"prompt": "current"})
    batch_a = r_a.json()["batch_id"]
    assert gate.wait_entered(batch_a)

    queued_batches = []
    queued_bodies = []
    queued_positions = []
    for i in range(10):
        body = {"prompt": f"waiting {i}", "seed": i}
        r = client.post("/api/generate", json=body)
        assert r.status_code == 200
        queued_batches.append(r.json()["batch_id"])
        queued_bodies.append(body)
        queued_positions.append(r.json()["position"])

    status = client.get("/api/status").json()
    assert status["queued_count"] == 10

    # A genuinely new request 429s -- the queue really is full.
    over = client.post("/api/generate", json={"prompt": "brand new, never queued"})
    assert over.status_code == 429

    # A duplicate of an entry that is already waiting must still dedup-succeed.
    dup = client.post("/api/generate", json=queued_bodies[3])
    assert dup.status_code == 200
    dup_body = dup.json()
    assert dup_body["reused"] is False
    assert dup_body["deduplicated"] is True
    assert dup_body["batch_id"] == queued_batches[3]
    assert dup_body["entry_id"] is not None
    assert dup_body["queued"] is True
    assert dup_body["position"] == queued_positions[3]

    status_after = client.get("/api/status").json()
    assert status_after["queued_count"] == 10  # dedup never grew the waiting queue

    gate.release(batch_a)
    for bid in queued_batches:
        gate.release(bid)
    _drain(client, timeout=10)


# ------------------------------------------------------- worker exception safety


def test_worker_exception_from_run_entry_legs_does_not_strand_the_queue(app_client, monkeypatch):
    """If `_run_entry_legs` raises for any reason not already caught internally (e.g. a
    DB error inside `_cancel_unstarted_leg`, simulated here by making `_run_generation`
    itself blow up), the worker must still reach its `current`/`worker` cleanup: the
    failed entry's rows must settle visibly (`gen_failed`, matching `_run_generation`'s
    own outer-exception convention) instead of spinning in `planned`/`generating`
    forever, `running` must go back to `False`, and a subsequently enqueued entry must
    actually run rather than have the stale poisoned entry re-executed ahead of it by a
    freshly spawned worker."""
    client, db_path, _config = app_client

    def always_raise(db_path_, storage, config, batch_id, cancel_event=None):
        raise RuntimeError("simulated DB lock / IO failure")

    orig_run_generation = playground_app_module._run_generation
    monkeypatch.setattr(playground_app_module, "_run_generation", always_raise)

    r1 = client.post("/api/generate", json={"prompt": "poison"})
    assert r1.status_code == 200
    batch_poison = r1.json()["batch_id"]

    # Before the fix, `current` never clears on this path and this hangs/times out.
    _drain(client, timeout=5)

    status = client.get("/api/status").json()
    assert status["running"] is False
    assert status["queued_count"] == 0

    queue_state = client.app.state.queue_state
    assert queue_state.current is None
    assert queue_state.worker is None

    conn = connect(db_path)
    repo = Repo(conn)
    poison_statuses = {img.status for img in repo.images(batch_id=batch_poison)}
    conn.close()
    assert poison_statuses == {"gen_failed"}  # settled visibly, never left stuck

    # A subsequent entry must actually run, not have the stale poisoned entry
    # re-executed ahead of it.
    monkeypatch.setattr(playground_app_module, "_run_generation", orig_run_generation)
    monkeypatch.setattr(playground_app_module, "run_batch", _fake_run_batch_immediate)

    r2 = client.post("/api/generate", json={"prompt": "after poison"})
    assert r2.status_code == 200
    batch2 = r2.json()["batch_id"]
    _drain(client, timeout=5)

    conn = connect(db_path)
    repo = Repo(conn)
    assert all(img.status == "generated" for img in repo.images(batch_id=batch2))
    conn.close()


def test_fail_entry_connect_failure_still_cleans_up_worker_and_runs_next_entry(
    app_client, monkeypatch
):
    """M-1 regression: `_fail_entry`'s own `connect()` call must live inside its own
    `try` (app.py's `_fail_entry`), not before it. If `connect()` itself raises --
    e.g. the DB file briefly unavailable -- that must still be swallowed by
    `_fail_entry`'s broad `except Exception`, same as every other failure inside it,
    so `_worker_body`'s `current`/`worker` cleanup still runs. Before the fix, a
    `connect()` raising here propagated straight out of `_fail_entry` and back into
    `_worker_body`, skipping cleanup and permanently wedging the queue in "생성 중"
    -- the exact class of stuck-queue bug dcfe6ec fixed, reintroduced on this one
    backstop path.

    Composed the same way as `test_worker_exception_from_run_entry_legs_does_not_
    strand_the_queue` above (which drives `_fail_entry` via a poisoned
    `_run_generation`), plus a `connect` that only misbehaves on the drain-worker
    thread (`playground-queue-worker`) so ordinary request-thread DB access -- the
    `/api/status` polling this test's own `_drain()` does -- is unaffected.
    """
    client, db_path, _config = app_client

    def always_raise(db_path_, storage, config, batch_id, cancel_event=None):
        raise RuntimeError("simulated failure that routes into _fail_entry")

    orig_run_generation = playground_app_module._run_generation
    orig_connect = playground_app_module.connect
    monkeypatch.setattr(playground_app_module, "_run_generation", always_raise)

    def flaky_connect(*args: Any, **kwargs: Any):
        if threading.current_thread().name == "playground-queue-worker":
            raise RuntimeError("simulated: DB briefly unavailable inside _fail_entry")
        return orig_connect(*args, **kwargs)

    monkeypatch.setattr(playground_app_module, "connect", flaky_connect)

    r1 = client.post("/api/generate", json={"prompt": "poison, connect fails in _fail_entry"})
    assert r1.status_code == 200
    batch_poison = r1.json()["batch_id"]

    # Before the fix, `_fail_entry`'s `connect()` raising here escapes past its own
    # broad except and strands `current`/`worker`, so this hangs/times out.
    _drain(client, timeout=5)

    status = client.get("/api/status").json()
    assert status["running"] is False
    assert status["queued_count"] == 0

    queue_state = client.app.state.queue_state
    assert queue_state.current is None
    assert queue_state.worker is None

    # `_fail_entry` itself never got a connection, so it couldn't settle the poisoned
    # entry's rows -- they're left `planned`, not `gen_failed` here. That's expected
    # and fine: this test is about the worker/queue surviving, not about this one
    # doubly-unlucky entry's rows getting settled too.
    conn = connect(db_path)
    repo = Repo(conn)
    poison_statuses = {img.status for img in repo.images(batch_id=batch_poison)}
    conn.close()
    assert poison_statuses == {"planned"}

    # A subsequent entry must still actually run once `connect` is healthy again.
    monkeypatch.setattr(playground_app_module, "connect", orig_connect)
    monkeypatch.setattr(playground_app_module, "_run_generation", orig_run_generation)
    monkeypatch.setattr(playground_app_module, "run_batch", _fake_run_batch_immediate)

    r2 = client.post("/api/generate", json={"prompt": "after connect failure"})
    assert r2.status_code == 200
    batch2 = r2.json()["batch_id"]
    _drain(client, timeout=5)

    conn = connect(db_path)
    repo = Repo(conn)
    assert all(img.status == "generated" for img in repo.images(batch_id=batch2))
    conn.close()


def test_cancel_unstarted_leg_exception_does_not_crash_worker_or_strand_queue(
    app_client, monkeypatch
):
    """`_cancel_unstarted_leg` gets the same broad-catch discipline as `_run_generation`
    (matching pattern requested in review): a DB error while settling a not-yet-started
    A/B leg (here, `Repo.set_batch_status` raising for that leg's batch) must not crash
    the drain worker or strand the queue, and a subsequent entry must still run."""
    client, db_path, _config = app_client
    gate = _Gate()
    monkeypatch.setattr(playground_app_module, "run_batch", gate.fake_run_batch())

    r = client.post("/api/ab", json={"seed": 5, "a": {"prompt": "X leg"}, "b": {"prompt": "Y leg"}})
    assert r.status_code == 200
    body = r.json()
    batch_x = body["a"]["batch_id"]
    batch_y = body["b"]["batch_id"]
    assert gate.wait_entered(batch_x)

    cancel = client.post("/api/cancel")
    assert cancel.status_code == 200
    assert cancel.json()["cancel_requested"] is True

    original_set_batch_status = Repo.set_batch_status

    def flaky_set_batch_status(self, batch_id, status):
        if batch_id == batch_y and status == "cancelled":
            raise RuntimeError("simulated database is locked")
        return original_set_batch_status(self, batch_id, status)

    monkeypatch.setattr(Repo, "set_batch_status", flaky_set_batch_status)

    # Leg 1 finishes; leg 2 (batch_y) sees the cancel and hits the flaky cancel path.
    gate.release(batch_x)
    _drain(client, timeout=5)

    status = client.get("/api/status").json()
    assert status["running"] is False
    queue_state = client.app.state.queue_state
    assert queue_state.current is None
    assert queue_state.worker is None

    monkeypatch.setattr(Repo, "set_batch_status", original_set_batch_status)
    monkeypatch.setattr(playground_app_module, "run_batch", _fake_run_batch_immediate)

    r2 = client.post("/api/generate", json={"prompt": "after cancel-leg exception"})
    assert r2.status_code == 200
    batch2 = r2.json()["batch_id"]
    _drain(client, timeout=5)

    conn = connect(db_path)
    repo = Repo(conn)
    assert all(img.status == "generated" for img in repo.images(batch_id=batch2))
    conn.close()


# ------------------------------------------------------------------- AB side A dedup


def test_ab_side_a_already_tracked_is_rejected_then_succeeds_after_x_completes(
    app_client, monkeypatch
):
    """design's one-entry-per-batch invariant: an AB submission whose A side resolves
    to a batch already `current` or `waiting` in this process's queue must not be
    admitted as a second entry embedding the same batch id -- it is rejected with a
    structured Korean 422 instead. Once the tracked entry drains, the identical AB
    request succeeds normally (A reused via `plan_batch`'s idempotency, B forks)."""
    client, _db_path, _config = app_client
    gate = _Gate()
    monkeypatch.setattr(playground_app_module, "run_batch", gate.fake_run_batch())

    r_x = client.post("/api/generate", json={"prompt": "shared content", "seed": 3})
    assert r_x.status_code == 200
    batch_x = r_x.json()["batch_id"]
    assert gate.wait_entered(batch_x)

    ab = client.post(
        "/api/ab", json={"seed": 3, "a": {"prompt": "shared content"}, "b": {"prompt": "B side"}}
    )
    assert ab.status_code == 422
    detail = ab.json()["detail"]
    assert detail["code"] == "ab_side_a_already_tracked"
    assert isinstance(detail["message"], str) and detail["message"]
    assert detail["entry_id"] is not None

    gate.release(batch_x)
    _drain(client, timeout=5)

    monkeypatch.setattr(playground_app_module, "run_batch", _fake_run_batch_immediate)
    ab2 = client.post(
        "/api/ab", json={"seed": 3, "a": {"prompt": "shared content"}, "b": {"prompt": "B side"}}
    )
    assert ab2.status_code == 200
    body2 = ab2.json()
    assert body2["a"]["batch_id"] == batch_x  # A reused the now-completed batch
    assert body2["b"]["batch_id"] != batch_x

    _drain(client, timeout=5)


def test_ab_side_a_tracked_in_waiting_queue_is_also_rejected(app_client, monkeypatch):
    """Same invariant, exercised against the `waiting` branch of `_find_entry_for_batch`
    rather than `current` -- A matching a not-yet-started waiting entry must also be
    rejected, not just one matching the currently running entry."""
    client, _db_path, _config = app_client
    gate = _Gate()
    monkeypatch.setattr(playground_app_module, "run_batch", gate.fake_run_batch())

    r_filler = client.post("/api/generate", json={"prompt": "filler current"})
    batch_filler = r_filler.json()["batch_id"]
    assert gate.wait_entered(batch_filler)

    r_waiting = client.post("/api/generate", json={"prompt": "waiting content", "seed": 9})
    assert r_waiting.status_code == 200
    batch_waiting = r_waiting.json()["batch_id"]
    assert r_waiting.json()["queued"] is True

    ab = client.post(
        "/api/ab",
        json={"seed": 9, "a": {"prompt": "waiting content"}, "b": {"prompt": "B side"}},
    )
    assert ab.status_code == 422
    detail = ab.json()["detail"]
    assert detail["code"] == "ab_side_a_already_tracked"
    assert detail["queued"] is True

    gate.release(batch_filler)
    gate.release(batch_waiting)
    _drain(client, timeout=5)
