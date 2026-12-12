from __future__ import annotations

import json
from pathlib import Path

import pytest

from skua.comfy.client import ComfyClient, HistoryEntry, OutputRef, Progress
from skua.comfy.http_client import RealComfyClient
from skua.db.doctor import run_doctor
from skua.generate.runner import plan_batch, run_batch
from skua.generate.spec import load_spec
from skua.runtime import Runtime, open_runtime

SPEC_YAML = """
name: run-test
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


@pytest.fixture()
def workspace(tmp_path: Path, mock_comfy_url: str) -> Path:
    (tmp_path / "data").mkdir()
    (tmp_path / "skua.toml").write_text(
        "[paths]\n"
        f'data_root = "{tmp_path / "data"}"\n'
        f'db_path = "{tmp_path / "data" / "skua.db"}"\n'
        "[comfy]\n"
        f'base_url = "{mock_comfy_url}"\n'
        "job_timeout_s = 60\n"
        "[generate]\n"
        "max_attempts = 2\n",
        encoding="utf-8",
    )
    (tmp_path / "spec.yaml").write_text(SPEC_YAML, encoding="utf-8")
    return tmp_path


def _client(rt: Runtime) -> RealComfyClient:
    return RealComfyClient(rt.config.comfy.base_url, rt.config.comfy)


class CountingClient:
    """ComfyClient proxy: counts submits and can raise a BaseException mid-batch."""

    def __init__(self, inner: ComfyClient, *, fail_on_submit: int | None = None) -> None:
        self.inner = inner
        self.fail_on_submit = fail_on_submit
        self.submits = 0

    def health(self) -> bool:
        return self.inner.health()

    def submit(self, workflow: dict, client_id: str) -> str:
        self.submits += 1
        if self.fail_on_submit is not None and self.submits == self.fail_on_submit:
            raise KeyboardInterrupt("simulated kill")
        return self.inner.submit(workflow, client_id)

    def wait(
        self, prompt_id: str, *, timeout_s: float, on_progress=None, cancel_event=None
    ) -> HistoryEntry:
        return self.inner.wait(
            prompt_id, timeout_s=timeout_s, on_progress=on_progress, cancel_event=cancel_event
        )

    def fetch_output(self, ref: OutputRef) -> bytes:
        return self.inner.fetch_output(ref)

    def interrupt(self) -> None:
        self.inner.interrupt()


def test_batch_generates_four_images_end_to_end(workspace: Path) -> None:
    rt = open_runtime(workspace / "skua.toml")
    batch = plan_batch(rt.repo, load_spec(workspace / "spec.yaml"), rt.config)

    report = run_batch(rt.repo, rt.storage, _client(rt), batch.id, rt.config)
    assert report == type(report)(generated=4, failed=0, skipped=0)

    rows = sorted(rt.repo.images(batch_id=batch.id), key=lambda r: r.seq)
    assert [r.status for r in rows] == ["generated"] * 4
    assert all(r.prompt_id for r in rows)
    assert all(r.generated_at for r in rows)
    assert len({r.sha256 for r in rows}) == 4

    day = batch.created_at[:10].replace("-", "")
    short = batch.id[-6:].lower()
    for row in rows:
        assert row.file_key is not None
        path = rt.storage.local_path(row.file_key)
        assert path.exists()
        assert path.name == f"char01_{day}_{short}_{row.seq:04d}_{row.seed}.png"
        assert path.stat().st_size == row.file_bytes
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    assert rt.repo.get_batch(batch.id).status == "completed"


def test_rerun_of_completed_batch_is_a_no_op(workspace: Path) -> None:
    rt = open_runtime(workspace / "skua.toml")
    batch = plan_batch(rt.repo, load_spec(workspace / "spec.yaml"), rt.config)
    run_batch(rt.repo, rt.storage, _client(rt), batch.id, rt.config)

    before = {r.id: (r.sha256, r.generated_at) for r in rt.repo.images(batch_id=batch.id)}
    client = CountingClient(_client(rt))
    report = run_batch(rt.repo, rt.storage, client, batch.id, rt.config)

    assert (report.generated, report.failed, report.skipped) == (0, 0, 0)
    assert client.submits == 0
    assert {r.id: (r.sha256, r.generated_at) for r in rt.repo.images(batch_id=batch.id)} == before


def test_kill_mid_batch_resumes_only_the_remaining_rows(workspace: Path) -> None:
    rt = open_runtime(workspace / "skua.toml")
    batch = plan_batch(rt.repo, load_spec(workspace / "spec.yaml"), rt.config)

    killer = CountingClient(_client(rt), fail_on_submit=3)
    with pytest.raises(KeyboardInterrupt):
        run_batch(rt.repo, rt.storage, killer, batch.id, rt.config)

    rows = sorted(rt.repo.images(batch_id=batch.id), key=lambda r: r.seq)
    assert [r.status for r in rows] == ["generated", "generated", "planned", "planned"]
    # attempts is charged at claim time, not on failure: the interrupted row (seq 3) was
    # claimed before the kill and keeps that attempt on release; the never-claimed row
    # (seq 4) still has none.
    assert rows[2].attempts == 1
    assert rows[3].attempts == 0
    assert rows[2].claim_token is None  # released back to `planned`, guard cleared
    done = {r.id: r.sha256 for r in rows if r.status == "generated"}

    resume = CountingClient(_client(rt))
    report = run_batch(rt.repo, rt.storage, resume, batch.id, rt.config)

    assert resume.submits == 2  # only the two survivors were re-submitted
    assert (report.generated, report.failed, report.skipped) == (2, 0, 0)
    rows = sorted(rt.repo.images(batch_id=batch.id), key=lambda r: r.seq)
    assert [r.status for r in rows] == ["generated"] * 4
    assert {r.id: r.sha256 for r in rows if r.id in done} == done


def test_all_rows_fail_after_max_attempts(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOCK_FAIL_RATE", "1.0")
    rt = open_runtime(workspace / "skua.toml")
    batch = plan_batch(rt.repo, load_spec(workspace / "spec.yaml"), rt.config)

    first = run_batch(rt.repo, rt.storage, _client(rt), batch.id, rt.config)
    assert (first.generated, first.failed) == (0, 4)
    assert all(
        r.status == "gen_failed" and r.attempts == 1 for r in rt.repo.images(batch_id=batch.id)
    )

    second = run_batch(rt.repo, rt.storage, _client(rt), batch.id, rt.config)
    assert (second.generated, second.failed) == (0, 4)
    rows = rt.repo.images(batch_id=batch.id)
    assert all(r.status == "gen_failed" and r.attempts == 2 for r in rows)
    assert all(r.error for r in rows)

    third = run_batch(rt.repo, rt.storage, _client(rt), batch.id, rt.config)
    assert (third.generated, third.failed, third.skipped) == (0, 0, 4)
    assert rt.repo.get_batch(batch.id).status == "failed"


def test_doctor_repair_missing_file_then_regenerate_round_trips_to_same_key(
    workspace: Path,
) -> None:
    """`--repair` keeps `file_key` (it's the plan-time value the retry needs, and
    nothing recomputes it): a `generated` row whose file vanishes from disk gets
    reclaimed to `planned` at the same key by the doctor, and a normal `run_batch`
    resume regenerates it back into that exact key."""
    rt = open_runtime(workspace / "skua.toml")
    batch = plan_batch(rt.repo, load_spec(workspace / "spec.yaml"), rt.config)
    run_batch(rt.repo, rt.storage, _client(rt), batch.id, rt.config)

    row = sorted(rt.repo.images(batch_id=batch.id), key=lambda r: r.seq)[0]
    original_file_key = row.file_key
    assert original_file_key is not None
    path = rt.storage.local_path(original_file_key)
    assert path.exists()
    path.unlink()  # simulate the file vanishing from disk

    report = run_doctor(rt.repo, rt.storage, repair=True)
    assert report.repaired == [row.id]
    reclaimed = rt.repo.get_image(row.id)
    assert reclaimed.status == "planned"
    assert reclaimed.file_key == original_file_key  # kept, not cleared
    assert reclaimed.sha256 is None
    assert reclaimed.file_bytes is None
    assert reclaimed.generated_at is None

    resumed = run_batch(rt.repo, rt.storage, _client(rt), batch.id, rt.config)
    assert resumed.generated == 1

    regenerated = rt.repo.get_image(row.id)
    assert regenerated.status == "generated"
    assert regenerated.file_key == original_file_key
    assert path.exists()
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_progress_callback_and_lease_are_recorded(workspace: Path) -> None:
    rt = open_runtime(workspace / "skua.toml")
    batch = plan_batch(rt.repo, load_spec(workspace / "spec.yaml"), rt.config)
    seen: list[Progress] = []

    run_batch(rt.repo, rt.storage, _client(rt), batch.id, rt.config, on_progress=seen.append)

    assert seen, "mock server emits progress events over WS"
    row = sorted(rt.repo.images(batch_id=batch.id), key=lambda r: r.seq)[0]
    assert row.lease_expires_at is not None and row.lease_expires_at > batch.created_at
    assert json.loads(row.lora_json) == []
