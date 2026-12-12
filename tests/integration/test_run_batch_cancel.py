"""`run_batch(..., cancel_event=...)` cooperative cancellation against a real (mock)
ComfyUI server — Task 2 of docs/superpowers/plans/2026-08-28-status-cancel.md.

Reuses `test_run_batch.py`'s `workspace` fixture shape (its own copy, matching how
`tests/unit/test_playground_status.py` keeps its own fixtures rather than importing
another test module's) but talks HTTP/WS to `mock_server` instead of faking `ComfyClient`
directly, so `RealComfyClient.wait()`'s actual poll/WS-tick cancellation checkpoint is
exercised, not just `run_batch()`'s claim-loop checkpoint.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import httpx
import pytest

from skua.db.engine import connect
from skua.db.repo import Repo
from skua.errors import GenerationCancelled
from skua.generate.runner import plan_batch, run_batch
from skua.generate.spec import load_spec
from skua.runtime import Runtime, open_runtime

SPEC_YAML = """
name: cancel-test
model: m.safetensors
prompt_template: "{character}, {hair}"
negative_prompt: "blurry"
variables:
  character: ["char01"]
  hair: ["long black hair", "ponytail"]
params: {steps: 4, cfg: 6.0, sampler: dpmpp_2m, scheduler: karras, width: 1024, height: 1024}
expand: matrix
seeds: {policy: incrementing, base: 900, per_variant: 2}
"""

ONE_IMAGE_SPEC_YAML = """
name: cancel-race-test
model: m.safetensors
prompt_template: "{character}"
negative_prompt: "blurry"
variables:
  character: ["char01"]
params: {steps: 4, cfg: 6.0, sampler: dpmpp_2m, scheduler: karras, width: 1024, height: 1024}
expand: matrix
seeds: {policy: fixed, base: 900}
"""

TWO_ROW_SPEC_YAML = """
name: cancel-mixed-test
model: m.safetensors
prompt_template: "{character}"
negative_prompt: "blurry"
variables:
  character: ["char01", "char02"]
params: {steps: 4, cfg: 6.0, sampler: dpmpp_2m, scheduler: karras, width: 1024, height: 1024}
expand: matrix
seeds: {policy: fixed, base: 900}
"""


@pytest.fixture()
def workspace(tmp_path: Path, mock_comfy_url: str) -> Path:
    (tmp_path / "data").mkdir()
    (tmp_path / "skua.toml").write_text(
        "[paths]\n"
        f'data_root = "{tmp_path / "data"}"\n'
        f'db_path = "{tmp_path / "data" / "skua.db"}"\n'
        "[comfy]\n"
        f'base_url = "{mock_comfy_url}"\n'
        "job_timeout_s = 1800\n"
        "poll_interval_s = 0.05\n"
        "[generate]\n"
        "max_attempts = 2\n",
        encoding="utf-8",
    )
    (tmp_path / "spec.yaml").write_text(SPEC_YAML, encoding="utf-8")
    (tmp_path / "spec-one.yaml").write_text(ONE_IMAGE_SPEC_YAML, encoding="utf-8")
    (tmp_path / "spec-two.yaml").write_text(TWO_ROW_SPEC_YAML, encoding="utf-8")
    return tmp_path


@pytest.fixture()
def workspace_max1(tmp_path: Path, mock_comfy_url: str) -> Path:
    """Same shape as `workspace` but `max_attempts = 1`, so a single failure exhausts a
    row's attempts within one `run_batch()` call -- needed to get a `gen_failed` row that
    stays unclaimable for the rest of that same call, alongside a second row cancelled
    in-flight."""
    (tmp_path / "data").mkdir()
    (tmp_path / "skua.toml").write_text(
        "[paths]\n"
        f'data_root = "{tmp_path / "data"}"\n'
        f'db_path = "{tmp_path / "data" / "skua.db"}"\n'
        "[comfy]\n"
        f'base_url = "{mock_comfy_url}"\n'
        "job_timeout_s = 1800\n"
        "poll_interval_s = 0.05\n"
        "[generate]\n"
        "max_attempts = 1\n",
        encoding="utf-8",
    )
    (tmp_path / "spec-two.yaml").write_text(TWO_ROW_SPEC_YAML, encoding="utf-8")
    return tmp_path


def _client(rt: Runtime):
    from skua.comfy.http_client import RealComfyClient

    return RealComfyClient(rt.config.comfy.base_url, rt.config.comfy)


def _wait_for(predicate, timeout: float = 10.0, interval: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


# --------------------------------------------------------------- 10-step cancellation test


def test_cancel_mid_generation_interrupts_and_settles(
    workspace: Path, mock_comfy_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scenario from the design's "runner-level 취소 테스트":

    1. plan a batch with >= 3 claimable rows (4, from `spec.yaml`).
    2. run_batch(..., cancel_event=event) on a background thread.
    3. wait for the first row to be `generating` with a `prompt_id`.
    4. set the event.
    5. the thread must finish in well under `job_timeout_s` (1800s).
    6. `/interrupt` must have been called at least once.
    7. the first row and the remaining planned rows must be `cancelled`.
    8. each of those transitions carries `generate.cancel` / `user_cancelled`.
    9. the batch must be `cancelled`.
    10. no second `/prompt` call ever happened.
    """
    monkeypatch.setenv("MOCK_HANG", "1")
    rt = open_runtime(workspace / "skua.toml")
    batch = plan_batch(rt.repo, load_spec(workspace / "spec.yaml"), rt.config)
    assert batch.planned_count >= 3

    cancel_event = threading.Event()
    client = _client(rt)
    result: dict[str, object] = {}

    def _run() -> None:
        # A dedicated connection: sqlite3 connections may not cross threads, and
        # run_batch() itself runs on a background thread here (mirroring the
        # playground's real shape -- see `_run_generation`), while `rt.repo` stays on
        # the main/polling thread below.
        conn = connect(rt.config.paths.db_path, check_same_thread=False)
        try:
            result["report"] = run_batch(
                Repo(conn), rt.storage, client, batch.id, rt.config, cancel_event=cancel_event
            )
        finally:
            conn.close()

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    def _first_row_generating() -> bool:
        rows = sorted(rt.repo.images(batch_id=batch.id), key=lambda r: r.seq)
        return rows[0].status == "generating" and bool(rows[0].prompt_id)

    assert _wait_for(_first_row_generating, timeout=10), "row 1 never reached generating"

    cancel_event.set()
    thread.join(timeout=15)  # (5) well under job_timeout_s=1800
    assert not thread.is_alive()

    report = result["report"]
    assert report.generated == 0
    assert report.cancelled == 4  # row 1 (in-flight) + 3 swept planned rows

    rows = sorted(rt.repo.images(batch_id=batch.id), key=lambda r: r.seq)
    assert [r.status for r in rows] == ["cancelled"] * 4  # (7)
    assert rows[0].prompt_id is None
    assert rows[0].claim_token is None
    assert rows[0].lease_expires_at is None
    # (10) no second /prompt call: only row 1 ever got a prompt_id assigned in the DB
    # before being cancelled, and the swept rows never went through `generating` at all.
    for row in rows[1:]:
        assert row.prompt_id is None
        assert row.claim_token is None

    for row in rows:  # (8)
        events = rt.repo.events(row.id)
        last = events[-1]
        assert last.to_status == "cancelled"
        assert last.actor == "generate.cancel"
        assert last.reason == "user_cancelled"

    batch_after = rt.repo.get_batch(batch.id)
    assert batch_after.status == "cancelled"  # (9)
    assert batch_after.completed_at is not None

    interrupt_calls = httpx.get(f"{mock_comfy_url}/_mock/interrupt_calls").json()["count"]
    assert interrupt_calls >= 1  # (6)


# ------------------------------------------------------------------------ completion race


def test_cancel_race_with_natural_completion_never_overwrites_generated(
    workspace: Path,
) -> None:
    """ "추가 race 테스트": a cancel arriving right around natural completion must never
    clobber a settled result. Uses the *normal* (non-hang) mock so the single row
    completes quickly on its own; the test polls until the row is `generating` with a
    `prompt_id` recorded (submit has happened, `wait()` is in flight) and fires the
    cancel essentially immediately after -- close enough to the mock's own render time
    (a couple hundred ms) to genuinely race it, without depending on exact scheduling.
    Whichever conditional UPDATE wins, the invariants below hold either way: exactly one
    terminal transition per row, claim_token cleared, and the batch's own status
    consistent with that row's final state -- never a torn or double-settled write.
    """
    rt = open_runtime(workspace / "skua.toml")
    batch = plan_batch(rt.repo, load_spec(workspace / "spec-one.yaml"), rt.config)
    assert batch.planned_count == 1

    cancel_event = threading.Event()
    client = _client(rt)
    result: dict[str, object] = {}

    def _run() -> None:
        conn = connect(rt.config.paths.db_path, check_same_thread=False)
        try:
            result["report"] = run_batch(
                Repo(conn), rt.storage, client, batch.id, rt.config, cancel_event=cancel_event
            )
        finally:
            conn.close()

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    def _row_submitted() -> bool:
        row = rt.repo.images(batch_id=batch.id)[0]
        return row.status == "generating" and bool(row.prompt_id)

    assert _wait_for(_row_submitted, timeout=10), "row never reached generating"
    cancel_event.set()

    thread.join(timeout=15)
    assert not thread.is_alive()

    row = rt.repo.images(batch_id=batch.id)[0]
    batch_after = rt.repo.get_batch(batch.id)
    assert row.status in {"generated", "cancelled"}
    assert row.claim_token is None

    events = rt.repo.events(row.id)
    terminal = [e for e in events if e.to_status in {"generated", "cancelled"}]
    assert len(terminal) == 1  # exactly one conditional UPDATE ever won

    if row.status == "generated":
        assert row.sha256 is not None
        assert batch_after.status == "completed"
        report = result["report"]
        assert report.generated == 1
        assert report.cancelled == 0
    else:
        assert row.lease_expires_at is None
        assert row.prompt_id is None
        assert batch_after.status == "cancelled"
        report = result["report"]
        assert report.cancelled == 1
        assert report.generated == 0


# --------------------------------------------------------------------- resubmit / rollup


def test_resubmit_of_fully_cancelled_batch_stays_cancelled(workspace: Path) -> None:
    """Task sc-2 finding: a batch cancelled in an earlier run has zero claimable rows
    left. Handing it to `run_batch()` again -- exactly what happens when a fixed-seed
    resubmit resolves to the same `spec_hash` -- must not let `_finish_batch` relabel it
    `completed` with nothing actually generated; it must stay `cancelled`.
    """
    rt = open_runtime(workspace / "skua.toml")
    batch = plan_batch(rt.repo, load_spec(workspace / "spec-one.yaml"), rt.config)
    assert batch.planned_count == 1

    row = rt.repo.images(batch_id=batch.id)[0]
    rt.repo.cancel_settle(row.id, "planned")
    rt.repo.set_batch_status(batch.id, "cancelled")

    report = run_batch(rt.repo, rt.storage, _client(rt), batch.id, rt.config)
    assert (report.generated, report.failed, report.skipped, report.cancelled) == (0, 0, 0, 0)
    assert rt.repo.get_batch(batch.id).status == "cancelled"


class _FailThenBlockClient:
    """First `submit()`'s row fails immediately with a plain exception (-> `gen_failed`,
    attempts charged); second row's `wait()` blocks until `cancel_event` fires, then
    mirrors `RealComfyClient.wait()`'s real cancellation contract: call `interrupt()` and
    raise `GenerationCancelled`."""

    def __init__(self, cancel_event: threading.Event, entered: threading.Event) -> None:
        self._cancel_event = cancel_event
        self._entered = entered
        self.calls = 0
        self.interrupted = 0

    def health(self) -> bool:
        return True

    def submit(self, workflow: dict, client_id: str) -> str:
        self.calls += 1
        return f"prompt-{self.calls}"

    def wait(self, prompt_id: str, *, timeout_s, on_progress=None, cancel_event=None):
        if prompt_id == "prompt-1":
            raise RuntimeError("simulated generation failure")
        self._entered.set()
        while not self._cancel_event.is_set():
            time.sleep(0.01)
        self.interrupt()
        raise GenerationCancelled(f"cancelled {prompt_id}")

    def fetch_output(self, ref):
        raise AssertionError("fetch_output should never be called in this test")

    def interrupt(self) -> None:
        self.interrupted += 1


def test_mixed_gen_failed_and_cancelled_rolls_up_to_failed(workspace_max1: Path) -> None:
    """Task sc-2 finding (deferred mixed-gen_failed Minor): one row exhausts its
    attempts to `gen_failed` and a second row gets cancelled in-flight, in the *same*
    `run_batch()` call. `gen_failed` must win the rollup over `cancelled` -- matching
    `_finish_batch`'s documented precedence -- so the batch ends up `failed`, not
    `cancelled`.
    """
    rt = open_runtime(workspace_max1 / "skua.toml")
    batch = plan_batch(rt.repo, load_spec(workspace_max1 / "spec-two.yaml"), rt.config)
    assert batch.planned_count == 2

    cancel_event = threading.Event()
    entered = threading.Event()
    client = _FailThenBlockClient(cancel_event, entered)
    result: dict[str, object] = {}

    def _run() -> None:
        conn = connect(rt.config.paths.db_path, check_same_thread=False)
        try:
            result["report"] = run_batch(
                Repo(conn), rt.storage, client, batch.id, rt.config, cancel_event=cancel_event
            )
        finally:
            conn.close()

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    assert _wait_for(entered.is_set, timeout=10), "row 2 never reached its in-flight wait()"
    cancel_event.set()
    thread.join(timeout=15)
    assert not thread.is_alive()

    report = result["report"]
    assert (report.generated, report.failed, report.cancelled) == (0, 1, 1)

    rows = sorted(rt.repo.images(batch_id=batch.id), key=lambda r: r.seq)
    assert rows[0].status == "gen_failed"
    assert rows[0].attempts == 1
    assert rows[1].status == "cancelled"

    assert rt.repo.get_batch(batch.id).status == "failed"
    assert client.interrupted >= 1
