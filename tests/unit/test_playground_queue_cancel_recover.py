"""Cancellation of a waiting queue entry + restart recovery -- Task 2 of docs/
superpowers/plans/2026-09-04-generation-queue.md.

Covers the design's Task-2 pytest contracts: `POST /api/queue/{entry_id}/cancel`
idempotency and its promoted-to-current race-safety (decision 7), settle
correctness for both a single-batch and an atomic two-batch A/B waiting entry,
`POST /api/cancel` still cancelling a *whole* current A/B entry rather than only
its current leg (decision 6, unchanged by Task 1's queue rewrite), a cancelled
waiting entry never blocking the next FIFO entry, and restart recovery: `GET
/api/status`'s new `recoverable` listing and `POST /api/queue/recover/{batch_id}`'s
admission/eligibility/dedup rules (decision 2).

Admission/ordering/dedup/response-shape contracts for `/api/generate` and `/api/ab`
themselves are test_playground_queue.py's (Task 1); `POST /api/cancel`'s own
idle/running/completion-race contracts for a single-batch entry are
test_playground_cancel.py's (predates the queue). This file only adds what Task 2
introduces or what the queue rewrite could plausibly have broken for A/B current-
entry cancellation.

Follows both files' fixture idioms (`app_client`, `_Gate`/blocking fake `run_batch`,
`_FakeComfyClient` for real-`run_batch`-with-fake-ComfyUI-client scenarios, and raw
`Repo.transition` setup for image states that would otherwise need a live ComfyUI to
reach) -- each `test_playground_*.py` file keeps its own copy rather than sharing.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from skua.comfy.client import HistoryEntry, OutputRef
from skua.config import PlaygroundConfig, load_config
from skua.db.engine import connect
from skua.db.repo import Repo
from skua.errors import GenerationCancelled
from skua.generate.runner import RunReport, plan_batch
from skua.playground import app as playground_app_module
from skua.playground.app import create_app
from skua.playground.history import record_request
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
    monkeypatch.setattr(playground_app_module, "_last_model", None)
    yield client, db_path, config
    client.close()


def _drain(client: TestClient, timeout: float = 5) -> None:
    """Copied from test_playground_queue.py -- see its docstring for why polling
    `/api/status` (not joining a specific thread object) is required here."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = client.get("/api/status").json()
        if not status["running"] and status["queued_count"] == 0:
            return
        time.sleep(0.005)
    raise AssertionError("queue did not drain to idle within timeout")


def _plan_recoverable_batch(
    config: Any,
    db_path: Path,
    *,
    prompt: str,
    seed: int,
    count: int = 1,
    name_override: str | None = None,
    record_sidecar: bool = True,
) -> str:
    """Insert a batch + its `planned` image rows directly via `plan_batch`/
    `record_request` -- exactly what `/api/generate` would have produced -- without
    ever routing it through *any* process's in-memory `QueueState` or spawning a
    worker thread for it.

    This is the faithful way to construct "a batch a since-crashed server process
    planned but never started" (design §1's restart scenario): no live thread of
    any kind ever exists for this batch id in this test, so there is nothing to
    keep from racing the DB later, unlike standing up a second `TestClient` whose
    worker has to be carefully prevented from ever touching the row again.
    """
    conn = connect(db_path)
    repo = Repo(conn)
    spec = build_batch_spec(
        prompt=prompt,
        negative=None,
        style="none",
        model=_SD_MODEL,
        lora_strength=0.0,
        seed=seed,
        count=count,
        size="1024x1024",
        config=config.playground,
    )
    if name_override is not None:
        spec = spec.model_copy(update={"name": name_override})
    batch = plan_batch(repo, spec, config)
    if record_sidecar:
        record_request(config, batch.id, {"prompt": prompt, "seed": seed, "count": count})
    conn.close()
    return batch.id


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
# fixture's docstring (and test_playground_queue.py's identical copy, and
# tests/conftest.py's `_no_leaked_playground_queue_workers`) for why this matters.
_ALL_GATES: list[_Gate] = []


class _Gate:
    """Copied from test_playground_queue.py -- see its docstring."""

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
        """Set every gate/entered event this instance has ever created -- see
        test_playground_queue.py's identical method for why. Called from this
        module's autouse teardown fixture, never by test bodies directly."""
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
    returns, whether it passed, failed, or errored -- copied from
    test_playground_queue.py's identical fixture; see its docstring for the full
    leaked-drain-worker mechanism this closes off."""
    yield
    for gate in _ALL_GATES:
        gate.release_all()
    _ALL_GATES.clear()


class _FakeComfyClient:
    """Copied from test_playground_cancel.py -- see its docstring. Stands in for
    `RealComfyClient` so the *real* `run_batch()` runs, exercising the actual
    `cancel_event` plumbing (needed for the A/B-current-entry cancel contracts,
    where a fake `run_batch` that never claims rows can't distinguish "in-flight"
    from "never started")."""

    def __init__(
        self,
        *,
        block_from: int | None = None,
        entered: threading.Event | None = None,
        interrupted_calls: list[int] | None = None,
    ) -> None:
        self.submits = 0
        self._block_from = block_from
        self._entered = entered
        self._interrupted_calls = interrupted_calls if interrupted_calls is not None else []

    def __enter__(self) -> _FakeComfyClient:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def health(self) -> bool:
        return True

    def submit(self, workflow: dict, client_id: str) -> str:
        self.submits += 1
        return f"prompt-{self.submits}"

    def wait(
        self,
        prompt_id: str,
        *,
        timeout_s: float,
        on_progress=None,
        cancel_event: threading.Event | None = None,
    ) -> HistoryEntry:
        n = int(prompt_id.rsplit("-", 1)[1])
        if self._block_from is not None and n >= self._block_from:
            if self._entered is not None:
                self._entered.set()
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    self.interrupt()
                    raise GenerationCancelled(f"cancelled prompt {prompt_id}")
                time.sleep(0.01)
        return HistoryEntry(
            prompt_id=prompt_id,
            outputs=[OutputRef(filename=f"{prompt_id}.png", subfolder="", type="output")],
            status="success",
        )

    def fetch_output(self, ref: OutputRef) -> bytes:
        return b"\x89PNG\r\n\x1a\n" + f"{ref.filename}".encode() + b"\x00" * 16

    def interrupt(self) -> None:
        self._interrupted_calls.append(1)

    def free_memory(self, unload_models: bool = True) -> bool:
        return True


# ------------------------------------------------------------- cancel a waiting entry


def test_cancel_waiting_entry_removes_it_and_marks_all_batches_and_images_cancelled(
    app_client, monkeypatch
):
    client, db_path, _config = app_client
    gate = _Gate()
    monkeypatch.setattr(playground_app_module, "run_batch", gate.fake_run_batch())

    r_a = client.post("/api/generate", json={"prompt": "current"})
    batch_a = r_a.json()["batch_id"]
    assert gate.wait_entered(batch_a)

    r_b = client.post("/api/generate", json={"prompt": "waiting, count 2", "count": 2})
    assert r_b.status_code == 200
    body_b = r_b.json()
    entry_id_b = body_b["entry_id"]
    batch_b = body_b["batch_id"]

    resp = client.post(f"/api/queue/{entry_id_b}/cancel")
    assert resp.status_code == 200
    assert resp.json() == {
        "ok": True,
        "entry_id": entry_id_b,
        "cancelled": True,
        "promoted": False,
        "message": "대기 중인 작업을 취소했습니다.",
    }

    status = client.get("/api/status").json()
    assert status["queued_count"] == 0
    assert status["queue"] == []

    conn = connect(db_path)
    repo = Repo(conn)
    batch = repo.get_batch(batch_b)
    assert batch is not None
    assert batch.status == "cancelled"
    images = repo.images(batch_id=batch_b)
    assert len(images) == 2
    assert all(img.status == "cancelled" for img in images)
    for img in images:
        events = repo.events(img.id)
        last = events[-1]
        assert last.to_status == "cancelled"
        assert last.actor == "generate.cancel"
        assert last.reason == "user_cancelled"
    conn.close()

    gate.release(batch_a)
    _drain(client, timeout=5)


def test_cancel_waiting_ab_entry_cancels_both_legs_atomically(app_client, monkeypatch):
    client, db_path, _config = app_client
    gate = _Gate()
    monkeypatch.setattr(playground_app_module, "run_batch", gate.fake_run_batch())

    r_a = client.post("/api/generate", json={"prompt": "current filler"})
    batch_filler = r_a.json()["batch_id"]
    assert gate.wait_entered(batch_filler)

    ab = client.post(
        "/api/ab", json={"seed": 3, "a": {"prompt": "X leg"}, "b": {"prompt": "Y leg"}}
    )
    assert ab.status_code == 200
    ab_body = ab.json()
    entry_id = ab_body["entry_id"]
    batch_x = ab_body["a"]["batch_id"]
    batch_y = ab_body["b"]["batch_id"]

    resp = client.post(f"/api/queue/{entry_id}/cancel")
    assert resp.status_code == 200
    assert resp.json()["cancelled"] is True
    assert resp.json()["promoted"] is False

    status = client.get("/api/status").json()
    assert status["queued_count"] == 0

    conn = connect(db_path)
    repo = Repo(conn)
    for batch_id in (batch_x, batch_y):
        batch = repo.get_batch(batch_id)
        assert batch is not None
        assert batch.status == "cancelled"
        images = repo.images(batch_id=batch_id)
        assert images and all(img.status == "cancelled" for img in images)
    conn.close()

    gate.release(batch_filler)
    _drain(client, timeout=5)


def test_cancel_waiting_entry_is_idempotent(app_client, monkeypatch):
    client, _db_path, _config = app_client
    gate = _Gate()
    monkeypatch.setattr(playground_app_module, "run_batch", gate.fake_run_batch())

    r_a = client.post("/api/generate", json={"prompt": "current"})
    batch_a = r_a.json()["batch_id"]
    assert gate.wait_entered(batch_a)

    r_b = client.post("/api/generate", json={"prompt": "waiting"})
    entry_id_b = r_b.json()["entry_id"]

    first = client.post(f"/api/queue/{entry_id_b}/cancel")
    assert first.status_code == 200
    assert first.json()["cancelled"] is True

    second = client.post(f"/api/queue/{entry_id_b}/cancel")
    assert second.status_code == 200
    assert second.json() == {
        "ok": True,
        "entry_id": entry_id_b,
        "cancelled": False,
        "promoted": False,
        "message": "이미 취소되었거나 대기열에 없는 작업입니다.",
    }

    # An entry id that never existed at all is the same idempotent no-op.
    never_existed = client.post("/api/queue/01UNKNOWNENTRYID000000000/cancel")
    assert never_existed.status_code == 200
    assert never_existed.json()["cancelled"] is False

    gate.release(batch_a)
    _drain(client, timeout=5)


def test_queued_cancel_racing_with_promotion_signals_current_entry(app_client, monkeypatch):
    """decision 7: a per-entry cancel that lands after the target has *already* been
    promoted from `waiting` to `current` (the classic click-races-promotion window)
    must not silently no-op just because the entry is no longer in the deque -- it
    signals the now-current entry's `cancel_event`, exactly like `POST /api/cancel`
    would, and reports that via `promoted: true`."""
    client, _db_path, _config = app_client
    gate = _Gate()
    monkeypatch.setattr(playground_app_module, "run_batch", gate.fake_run_batch())

    r_a = client.post("/api/generate", json={"prompt": "A"})
    batch_a = r_a.json()["batch_id"]
    assert gate.wait_entered(batch_a)

    r_b = client.post("/api/generate", json={"prompt": "B"})
    entry_id_b = r_b.json()["entry_id"]
    batch_b = r_b.json()["batch_id"]
    assert r_b.json()["queued"] is True

    gate.release(batch_a)
    assert gate.wait_entered(batch_b)  # B has now actually been promoted to current

    queue_state = client.app.state.queue_state
    assert queue_state.current is not None
    assert queue_state.current.id == entry_id_b  # no longer in `waiting` at all

    resp = client.post(f"/api/queue/{entry_id_b}/cancel")
    assert resp.status_code == 200
    assert resp.json() == {
        "ok": True,
        "entry_id": entry_id_b,
        "cancelled": True,
        "promoted": True,
        "message": "이미 진행 중인 작업이라 생성 취소로 처리했습니다.",
    }
    assert queue_state.current is not None
    assert queue_state.current.cancel_event.is_set()

    gate.release(batch_b)
    _drain(client, timeout=5)


def test_cancelled_entry_does_not_prevent_next_fifo_entry_from_starting(app_client, monkeypatch):
    client, db_path, _config = app_client
    gate = _Gate()
    order: list[str] = []
    monkeypatch.setattr(playground_app_module, "run_batch", gate.fake_run_batch(order))

    r_a = client.post("/api/generate", json={"prompt": "A"})
    batch_a = r_a.json()["batch_id"]
    assert gate.wait_entered(batch_a)

    r_b = client.post("/api/generate", json={"prompt": "B, to be cancelled"})
    entry_id_b = r_b.json()["entry_id"]
    batch_b = r_b.json()["batch_id"]

    r_c = client.post("/api/generate", json={"prompt": "C"})
    batch_c = r_c.json()["batch_id"]

    cancel = client.post(f"/api/queue/{entry_id_b}/cancel")
    assert cancel.json()["cancelled"] is True

    status = client.get("/api/status").json()
    assert [e["batch_ids"][0] for e in status["queue"]] == [batch_c]
    assert status["queue"][0]["position"] == 1

    gate.release(batch_a)
    assert gate.wait_entered(batch_c)  # C promoted, skipping cancelled B entirely
    gate.release(batch_c)
    _drain(client, timeout=5)

    assert order == [batch_a, batch_c]  # B's fake run_batch was never invoked

    conn = connect(db_path)
    repo = Repo(conn)
    assert all(img.status == "generated" for img in repo.images(batch_id=batch_a))
    assert all(img.status == "cancelled" for img in repo.images(batch_id=batch_b))
    assert all(img.status == "generated" for img in repo.images(batch_id=batch_c))
    conn.close()


# ------------------------------------------------------ /api/cancel on a current A/B entry


def test_api_cancel_cancels_whole_current_ab_entry_not_only_current_leg(app_client, monkeypatch):
    """decision 6: `POST /api/cancel` on a *current* A/B entry cancels the whole
    entry, not merely the leg that happened to be in flight -- the not-yet-started
    second leg must be swept to `cancelled` too, and must never see a `/prompt`
    submit at all."""
    client, db_path, _config = app_client
    entered = threading.Event()
    interrupted_calls: list[int] = []
    fake_client = _FakeComfyClient(
        block_from=1, entered=entered, interrupted_calls=interrupted_calls
    )
    monkeypatch.setattr(playground_app_module, "RealComfyClient", lambda *a, **kw: fake_client)

    r = client.post(
        "/api/ab", json={"seed": 11, "a": {"prompt": "X leg", "count": 1}, "b": {"prompt": "Y leg"}}
    )
    assert r.status_code == 200
    body = r.json()
    batch_x = body["a"]["batch_id"]
    batch_y = body["b"]["batch_id"]
    assert entered.wait(timeout=5), "leg A never reached its in-flight wait()"

    cancel = client.post("/api/cancel")
    assert cancel.status_code == 200
    assert cancel.json()["cancel_requested"] is True

    _drain(client, timeout=5)

    conn = connect(db_path)
    repo = Repo(conn)
    batch_x_after = repo.get_batch(batch_x)
    batch_y_after = repo.get_batch(batch_y)
    assert batch_x_after is not None and batch_x_after.status == "cancelled"
    assert batch_y_after is not None and batch_y_after.status == "cancelled"
    assert all(img.status == "cancelled" for img in repo.images(batch_id=batch_x))
    assert all(img.status == "cancelled" for img in repo.images(batch_id=batch_y))
    conn.close()

    assert interrupted_calls, "the in-flight leg A row must have been interrupted"
    assert fake_client.submits == 1, "leg B must never have been submitted to ComfyUI"


def test_completed_images_are_preserved_when_current_entry_is_cancelled(app_client, monkeypatch):
    """Leg A of a current A/B entry completes fully *before* cancellation, then leg B
    is cancelled mid-flight -- leg A's already-`generated` image must survive
    untouched even though the whole entry is being cancelled."""
    client, db_path, _config = app_client
    entered = threading.Event()
    fake_client = _FakeComfyClient(block_from=2, entered=entered)
    monkeypatch.setattr(playground_app_module, "RealComfyClient", lambda *a, **kw: fake_client)

    r = client.post(
        "/api/ab", json={"seed": 21, "a": {"prompt": "X leg", "count": 1}, "b": {"prompt": "Y leg"}}
    )
    assert r.status_code == 200
    body = r.json()
    batch_x = body["a"]["batch_id"]
    batch_y = body["b"]["batch_id"]
    assert entered.wait(timeout=5), "leg B never reached its in-flight wait()"

    conn = connect(db_path)
    repo = Repo(conn)
    x_images = repo.images(batch_id=batch_x)
    assert x_images and all(img.status == "generated" for img in x_images)
    conn.close()

    cancel = client.post("/api/cancel")
    assert cancel.status_code == 200

    _drain(client, timeout=5)

    conn = connect(db_path)
    repo = Repo(conn)
    x_after = repo.images(batch_id=batch_x)
    assert all(img.status == "generated" for img in x_after)  # untouched
    assert all(img.sha256 is not None for img in x_after)
    y_after = repo.images(batch_id=batch_y)
    assert all(img.status == "cancelled" for img in y_after)
    conn.close()


# --------------------------------------------------------------------- restart recovery


def test_restart_does_not_auto_enqueue_pending_batches(app_client):
    client, db_path, config = app_client
    batch_id = _plan_recoverable_batch(config, db_path, prompt="pending across restart", seed=101)

    status = client.get("/api/status").json()
    assert status["running"] is False
    assert status["queued_count"] == 0
    assert status["queue"] == []
    recoverable_ids = {r["batch_id"] for r in status["recoverable"]}
    assert batch_id in recoverable_ids


def test_recover_accepts_pending_playground_batch_with_all_images_planned(app_client, monkeypatch):
    client, db_path, config = app_client
    batch_id = _plan_recoverable_batch(config, db_path, prompt="orphaned by restart", seed=102)

    recoverable = client.get("/api/status").json()["recoverable"]
    assert any(item["batch_id"] == batch_id for item in recoverable)

    monkeypatch.setattr(playground_app_module, "run_batch", _fake_run_batch_immediate)
    resp = client.post(f"/api/queue/recover/{batch_id}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["batch_id"] == batch_id
    assert body["entry_id"] is not None
    assert body["queued"] is False
    assert body["position"] == 0
    assert body["deduplicated"] is False

    _drain(client, timeout=5)

    status = client.get("/api/status").json()
    # A recovered (and now finished) entry is no longer "recoverable".
    assert all(item["batch_id"] != batch_id for item in status["recoverable"])

    conn = connect(db_path)
    repo = Repo(conn)
    assert all(img.status == "generated" for img in repo.images(batch_id=batch_id))
    conn.close()


def test_recover_rejects_batch_with_generating_or_terminal_images(app_client):
    client, db_path, config = app_client
    batch_generating = _plan_recoverable_batch(
        config, db_path, prompt="one row stuck generating", seed=103, count=2
    )
    batch_terminal = _plan_recoverable_batch(
        config, db_path, prompt="one row already terminal", seed=104, count=2
    )

    conn = connect(db_path)
    repo = Repo(conn)
    # Simulate a crash mid-flight: one row of `batch_generating` reached `generating`
    # (a live ComfyUI claim) without a live worker around any more to finish it.
    generating_images = repo.images(batch_id=batch_generating)
    repo.transition(
        generating_images[0].id, allowed_from={"planned"}, to="generating", actor="test"
    )
    # And one row of `batch_terminal` reached a terminal status directly (batch.status
    # itself is left `pending`, deliberately -- the endpoint must reject on the
    # per-image check, not merely trust `batch.status`).
    terminal_images = repo.images(batch_id=batch_terminal)
    repo.transition(terminal_images[0].id, allowed_from={"planned"}, to="generating", actor="test")
    repo.transition(
        terminal_images[0].id, allowed_from={"generating"}, to="generated", actor="test"
    )
    conn.close()

    recoverable_ids = {r["batch_id"] for r in client.get("/api/status").json()["recoverable"]}
    assert batch_generating not in recoverable_ids
    assert batch_terminal not in recoverable_ids

    for batch_id in (batch_generating, batch_terminal):
        resp = client.post(f"/api/queue/recover/{batch_id}")
        assert resp.status_code == 422
        assert resp.json()["detail"]["code"] == "recover_not_all_planned"


def test_recover_rejects_non_playground_batch_or_missing_request_sidecar(app_client):
    client, db_path, config = app_client

    # Not a playground batch at all (no `playground-` name prefix).
    non_pg_batch = _plan_recoverable_batch(
        config, db_path, prompt="cli batch", seed=105, name_override="cli-not-playground"
    )

    # A genuine playground-named batch, planned directly with `record_sidecar=False`
    # -- exactly the shape of a batch that predates the history-sidecar feature, or
    # one whose sidecar write failed independently of the DB write.
    pg_batch_no_sidecar = _plan_recoverable_batch(
        config, db_path, prompt="playground batch, no sidecar", seed=106, record_sidecar=False
    )

    resp1 = client.post(f"/api/queue/recover/{non_pg_batch}")
    assert resp1.status_code == 422
    assert resp1.json()["detail"]["code"] == "recover_not_playground_batch"

    resp2 = client.post(f"/api/queue/recover/{pg_batch_no_sidecar}")
    assert resp2.status_code == 422
    assert resp2.json()["detail"]["code"] == "recover_missing_request"

    resp3 = client.post("/api/queue/recover/01UNKNOWNBATCHID00000000")
    assert resp3.status_code == 404


def test_recover_is_deduplicated_if_batch_is_already_current_or_waiting(app_client, monkeypatch):
    client, db_path, config = app_client
    batch_a = _plan_recoverable_batch(config, db_path, prompt="recover target A", seed=107)
    batch_b = _plan_recoverable_batch(config, db_path, prompt="recover target B", seed=108)

    gate = _Gate()
    monkeypatch.setattr(playground_app_module, "run_batch", gate.fake_run_batch())

    # -- already current --
    first_a = client.post(f"/api/queue/recover/{batch_a}")
    assert first_a.status_code == 200
    assert gate.wait_entered(batch_a)  # actually promoted, now blocked mid-run
    first_a_body = first_a.json()
    assert first_a_body["deduplicated"] is False
    assert first_a_body["queued"] is False

    second_a = client.post(f"/api/queue/recover/{batch_a}")
    assert second_a.status_code == 200
    second_a_body = second_a.json()
    assert second_a_body["deduplicated"] is True
    assert second_a_body["entry_id"] == first_a_body["entry_id"]
    assert second_a_body["queued"] is False
    assert second_a_body["position"] == 0

    # -- already waiting -- (batch_a is current and blocked, so batch_b's recovered
    # entry cannot be promoted yet)
    first_b = client.post(f"/api/queue/recover/{batch_b}")
    assert first_b.status_code == 200
    first_b_body = first_b.json()
    assert first_b_body["deduplicated"] is False
    assert first_b_body["queued"] is True
    assert first_b_body["position"] == 1

    second_b = client.post(f"/api/queue/recover/{batch_b}")
    assert second_b.status_code == 200
    second_b_body = second_b.json()
    assert second_b_body["deduplicated"] is True
    assert second_b_body["entry_id"] == first_b_body["entry_id"]
    assert second_b_body["queued"] is True
    assert second_b_body["position"] == 1

    status = client.get("/api/status").json()
    assert status["queued_count"] == 1  # dedup never grew the waiting queue

    gate.release(batch_a)
    gate.release(batch_b)
    _drain(client, timeout=5)
