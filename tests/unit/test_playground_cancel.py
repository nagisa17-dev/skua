"""`POST /api/cancel` — Task 2 of docs/superpowers/plans/2026-08-28-status-cancel.md.

Unlike test_playground_status.py's fakes (which stub `run_batch` entirely to test the
API/thread-registry contract in isolation), these tests keep the *real* `run_batch` and
only fake the ComfyUI client -- so the actual `cancel_event` plumbing through
`run_batch()`/`_generate_one()` (checked here via a fake `wait()` that mirrors
`RealComfyClient.wait()`'s cancellation contract: check the event, `interrupt()`, raise
`GenerationCancelled`) gets exercised end-to-end through the real HTTP endpoints.

Follows test_playground_status.py's fixture idioms (`app_client`, its own copy rather
than a shared import -- matching how every `test_playground_*.py` file does this).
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
from skua.playground import app as playground_app_module
from skua.playground.app import create_app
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


# --------------------------------------------------------------------------- fake client


class _FakeComfyClient:
    """Stands in for `RealComfyClient` on the `/prompt`/`/history`/`/interrupt` seam.

    `wait()` mirrors the real cancellation contract exactly (docs/superpowers/plans/
    2026-08-28-status-cancel.md decision 6): poll a short interval, and on each
    boundary check `cancel_event`; when set, call `self.interrupt()` and raise
    `GenerationCancelled` -- never anything `run_batch()`'s generic exception handling
    would mistake for a job failure.
    """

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


# ------------------------------------------------------------------- cancel: idle no-op


def test_cancel_noop_when_idle_is_idempotent(app_client):
    client, _db_path, _config = app_client
    expected = {
        "ok": True,
        "cancel_requested": False,
        "running": False,
        "message": "취소할 생성 작업이 없습니다.",
    }
    r1 = client.post("/api/cancel")
    assert r1.status_code == 200
    assert r1.json() == expected

    r2 = client.post("/api/cancel")
    assert r2.status_code == 200
    assert r2.json() == expected


# ---------------------------------------------------------------------- cancel: running


def test_cancel_running_settles_inflight_and_planned_rows_preserves_generated(
    app_client, monkeypatch
):
    client, db_path, _config = app_client
    entered = threading.Event()
    interrupted_calls: list[int] = []

    # Row 1 completes immediately (no gate); row 2 (and any later row) blocks in
    # `wait()` until cancelled -- so this exercises both halves of the design's settle
    # contract in one run: the already-`generated` row 1 must survive untouched, and
    # the in-flight row 2 plus the still-`planned` row 3 must both end up `cancelled`.
    fake_client = _FakeComfyClient(
        block_from=2, entered=entered, interrupted_calls=interrupted_calls
    )
    monkeypatch.setattr(playground_app_module, "RealComfyClient", lambda *a, **kw: fake_client)

    r = client.post("/api/generate", json={"prompt": "a girl in a park", "count": 3})
    assert r.status_code == 200
    batch_id = r.json()["batch_id"]
    image_ids = r.json()["image_ids"]
    assert entered.wait(timeout=5), "row 2 never reached its in-flight wait()"

    cancel_resp = client.post("/api/cancel")
    assert cancel_resp.status_code == 200
    assert cancel_resp.json() == {
        "ok": True,
        "cancel_requested": True,
        "running": True,
        "message": "생성 취소를 요청했습니다.",
    }

    # Idempotent: a duplicate click while still running is also a plain 200.
    cancel_resp2 = client.post("/api/cancel")
    assert cancel_resp2.status_code == 200
    assert cancel_resp2.json()["ok"] is True

    thread: threading.Thread = client.app.state.last_thread
    thread.join(timeout=5)
    assert not thread.is_alive()

    conn = connect(db_path)
    repo = Repo(conn)
    rows = sorted(repo.images(batch_id=batch_id), key=lambda r: r.seq)
    assert [r.status for r in rows] == ["generated", "cancelled", "cancelled"]

    # Row 1 (already generated before cancellation) is untouched.
    assert rows[0].sha256 is not None
    assert rows[0].generated_at is not None

    # Row 2 (in-flight, cancelled via GenerationCancelled) has its claim cleaned up.
    assert rows[1].claim_token is None
    assert rows[1].lease_expires_at is None
    assert rows[1].prompt_id is None

    # Row 3 (still `planned`, swept by `_settle_cancellation`) never got a prompt_id --
    # i.e. no second/third `/prompt` submit ever happened for it.
    assert rows[2].claim_token is None
    assert rows[2].prompt_id is None

    for row in rows[1:]:
        events = repo.events(row.id)
        last = events[-1]
        assert last.to_status == "cancelled"
        assert last.actor == "generate.cancel"
        assert last.reason == "user_cancelled"

    batch = repo.get_batch(batch_id)
    assert batch is not None
    assert batch.status == "cancelled"
    assert batch.completed_at is not None
    conn.close()

    assert interrupted_calls, "client.interrupt() must have been called at least once"
    assert fake_client.submits == 2, "row 3 must never have been submitted"
    assert set(image_ids) == {r.id for r in rows}

    idle_status = client.get("/api/status").json()
    assert idle_status["running"] is False
    assert idle_status["cancel_requested"] is False


# ------------------------------------------------------------------ cancel: completion race


def test_cancel_after_natural_completion_never_overwrites_the_result(app_client, monkeypatch):
    """decision 9: if a late `/api/cancel` arrives after the only claimable row has
    already settled to `generated`, there is nothing left to cancel -- the batch still
    completes normally and the generated result is untouched, regardless of exactly how
    the cancel request interleaves with `run_batch`'s own post-loop bookkeeping."""
    client, db_path, _config = app_client
    interrupted_calls: list[int] = []
    fake_client = _FakeComfyClient(interrupted_calls=interrupted_calls)
    monkeypatch.setattr(playground_app_module, "RealComfyClient", lambda *a, **kw: fake_client)

    r = client.post("/api/generate", json={"prompt": "a girl", "count": 1})
    assert r.status_code == 200
    batch_id = r.json()["batch_id"]
    image_id = r.json()["image_ids"][0]

    conn = connect(db_path)
    repo = Repo(conn)
    deadline = time.monotonic() + 5
    settled = False
    while time.monotonic() < deadline:
        image = repo.get_image(image_id)
        if image is not None and image.status == "generated":
            settled = True
            break
        time.sleep(0.01)
    assert settled, "the single row never reached `generated`"

    # By construction there is nothing cancellable left (the row is already terminal),
    # so this call is safe to fire regardless of whether run_batch's own thread has
    # finished its post-loop bookkeeping yet.
    cancel_resp = client.post("/api/cancel")
    assert cancel_resp.status_code == 200
    assert cancel_resp.json()["ok"] is True

    thread: threading.Thread = client.app.state.last_thread
    thread.join(timeout=5)
    assert not thread.is_alive()

    image_after = repo.get_image(image_id)
    assert image_after is not None
    assert image_after.status == "generated"
    batch_after = repo.get_batch(batch_id)
    assert batch_after is not None
    assert batch_after.status == "completed"
    conn.close()

    assert interrupted_calls == [], "a row with nothing left to cancel must never be interrupted"


# --------------------------------------------------------------- cancel: resubmit forks


def test_resubmit_after_cancel_forks_new_batch_old_stays_cancelled(app_client, monkeypatch):
    """Task sc-2 finding: cancel a batch, then resubmit the byte-identical body with a
    fixed seed. `_plan_one`'s `spec_hash` lookup would otherwise resolve straight back
    to the now-fully-cancelled batch (zero claimable rows), and `_finish_batch` would
    silently relabel it `cancelled -> completed` with nothing new ever submitted. The
    resubmit must fork a fresh batch instead, and the cancelled batch must be left
    untouched.
    """
    client, db_path, _config = app_client
    entered = threading.Event()
    blocking_client = _FakeComfyClient(block_from=1, entered=entered)
    monkeypatch.setattr(playground_app_module, "RealComfyClient", lambda *a, **kw: blocking_client)

    body = {"prompt": "a girl in a park", "seed": 12345, "count": 1}
    r1 = client.post("/api/generate", json=body)
    assert r1.status_code == 200
    batch_id_1 = r1.json()["batch_id"]
    assert entered.wait(timeout=5), "row never reached its in-flight wait()"

    cancel_resp = client.post("/api/cancel")
    assert cancel_resp.status_code == 200

    thread1: threading.Thread = client.app.state.last_thread
    thread1.join(timeout=5)
    assert not thread1.is_alive()

    conn = connect(db_path)
    repo = Repo(conn)
    batch1_after_cancel = repo.get_batch(batch_id_1)
    assert batch1_after_cancel is not None
    assert batch1_after_cancel.status == "cancelled"
    conn.close()

    # Resubmit the byte-identical body (same fixed seed): must fork a fresh batch
    # rather than silently resolving back to the all-cancelled one.
    instant_client = _FakeComfyClient()
    monkeypatch.setattr(playground_app_module, "RealComfyClient", lambda *a, **kw: instant_client)

    r2 = client.post("/api/generate", json=body)
    assert r2.status_code == 200
    batch_id_2 = r2.json()["batch_id"]
    assert batch_id_2 != batch_id_1
    assert r2.json()["reused"] is False

    thread2: threading.Thread = client.app.state.last_thread
    thread2.join(timeout=5)
    assert not thread2.is_alive()

    conn = connect(db_path)
    repo = Repo(conn)
    batch1_final = repo.get_batch(batch_id_1)
    batch2_final = repo.get_batch(batch_id_2)
    assert batch1_final is not None
    assert batch2_final is not None
    assert batch1_final.status == "cancelled"  # untouched by the resubmit
    assert batch2_final.status == "completed"
    conn.close()
