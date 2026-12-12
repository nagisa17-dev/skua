from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
from ulid import ULID

from skua.config import Config
from skua.db.models import Image
from skua.db.repo import Repo
from skua.qc.base import CheckOutcome, ImageContext, Severity
from skua.qc.engine import _evaluate, _flush, _ImageResult, run_qc
from skua.runtime import Runtime, open_runtime


def with_qc_override(config: Config, override: dict[str, Any]) -> Config:
    """A new `Config` with `override` deep-merged into its `qc` block.

    `Config` and its check sections are frozen by design (see `skua.config`), so a
    test that wants a different threshold builds a fresh `Config` via `model_copy`
    rather than mutating the loaded one — the same path a batch's own `spec.qc`
    override takes in `qc.engine.effective_qc`.
    """
    return config.model_copy(update={"qc": config.qc.merged_with(override)})


class StubCheck:
    """Records the order it was called in and returns a canned outcome."""

    name: ClassVar[str] = "override-me"

    def __init__(
        self, log: list[tuple[str, int]], *, passed: bool, severity: Severity = Severity.FAIL
    ) -> None:
        self.log = log
        self.passed = passed
        self.severity = severity
        self.cfg: dict[str, Any] = {}
        self.prepared: list[str] = []

    def configure(self, cfg: dict[str, Any]) -> None:
        self.cfg = dict(cfg)

    def prepare(self, contexts: list[ImageContext], repo: Repo) -> None:
        self.prepared = [ctx.meta.id for ctx in contexts]

    def run(self, ctx: ImageContext) -> CheckOutcome:
        self.log.append((self.name, ctx.meta.seq))
        if self.passed:
            return CheckOutcome.ok(self.name, score=1.0, threshold=0.5)
        return CheckOutcome.failure(self.name, severity=self.severity, score=0.1, threshold=0.5)


def make_check(
    check_name: str, log: list[tuple[str, int]], *, passed: bool, severity: Severity = Severity.FAIL
) -> StubCheck:
    stub = StubCheck(log, passed=passed, severity=severity)
    stub.name = check_name  # type: ignore[misc]
    return stub


@pytest.fixture()
def workspace(tmp_path: Path) -> Path:
    (tmp_path / "data").mkdir()
    (tmp_path / "skua.toml").write_text(
        "[paths]\n"
        f'data_root = "{tmp_path / "data"}"\n'
        f'db_path = "{tmp_path / "data" / "skua.db"}"\n'
        "[qc]\n"
        'order = ["resolution", "filesize", "sharpness"]\n'
        "short_circuit = true\n"
        "workers = 2\n",
        encoding="utf-8",
    )
    return tmp_path


def seed_batch(rt: Runtime, n: int = 3) -> str:
    repo = rt.repo
    batch = repo.create_batch(
        name="qc-test",
        spec_path=None,
        spec_json=json.dumps({"spec": {"qc": {}}, "config": {}, "effective_qc": {}}),
        spec_hash=str(ULID()),
        workflow_template="sdxl_txt2img",
        planned_count=n,
    )
    repo.insert_planned_images(
        [
            {
                "id": str(ULID()),
                "batch_id": batch.id,
                "seq": seq,
                "parent_image_id": None,
                "character": "char01",
                "style": None,
                "content_grade": "general",
                "model": "m.safetensors",
                "lora_json": "[]",
                "prompt": "p",
                "negative_prompt": "n",
                "vars_json": json.dumps({"character": "char01"}),
                "seed": 100 + seq,
                "cfg": 6.0,
                "steps": 20,
                "sampler": "dpmpp_2m",
                "scheduler": "karras",
                "width": 1024,
                "height": 1024,
                "file_key": f"generated/2026/08/{batch.id}/img_{seq:04d}.png",
            }
            for seq in range(1, n + 1)
        ]
    )
    for row in repo.images(batch_id=batch.id):
        repo.transition(row.id, allowed_from={"planned"}, to="generating", actor="generate")
        repo.transition(
            row.id,
            allowed_from={"generating"},
            to="generated",
            actor="generate",
            file_key=row.file_key,
            file_bytes=123456,
            sha256=str(ULID()),
        )
    return batch.id


def test_order_follows_config_and_short_circuit_skips_later_checks(workspace: Path) -> None:
    rt = open_runtime(workspace / "skua.toml")
    batch_id = seed_batch(rt, n=2)
    log: list[tuple[str, int]] = []
    checks = [
        make_check("sharpness", log, passed=True),
        make_check("resolution", log, passed=True),
        make_check("filesize", log, passed=False),
    ]

    report = run_qc(rt.repo, rt.storage, batch_id, rt.config, checks=checks)

    assert [name for name, _ in log if _ == 1] == ["resolution", "filesize"]
    assert report.passed == 0 and report.failed == 2
    assert report.per_check_fail == {"filesize": 2}

    rows = sorted(rt.repo.images(batch_id=batch_id), key=lambda r: r.seq)
    assert [r.status for r in rows] == ["qc_auto_fail", "qc_auto_fail"]
    summary = json.loads(rows[0].qc_auto_json)
    assert summary["run_id"] == report.run_id
    assert summary["passed"] is False
    assert summary["failed"] == ["filesize"]
    assert summary["short_circuited_at"] == "filesize"
    assert summary["scores"] == {"resolution": 1.0, "filesize": 0.1}
    assert rows[0].qc_auto_at


def test_prepare_runs_once_on_the_main_thread_with_all_contexts(workspace: Path) -> None:
    rt = open_runtime(workspace / "skua.toml")
    batch_id = seed_batch(rt, n=3)
    log: list[tuple[str, int]] = []
    check = make_check("resolution", log, passed=True)

    run_qc(rt.repo, rt.storage, batch_id, rt.config, checks=[check])

    ids = [r.id for r in sorted(rt.repo.images(batch_id=batch_id), key=lambda r: r.seq)]
    assert check.prepared == ids


def test_non_blocking_failure_warns_without_failing_the_image(workspace: Path) -> None:
    rt = open_runtime(workspace / "skua.toml")
    config = with_qc_override(rt.config, {"filesize": {"blocking": False}})
    batch_id = seed_batch(rt, n=2)
    log: list[tuple[str, int]] = []
    checks = [
        make_check("resolution", log, passed=True),
        make_check("filesize", log, passed=False),
        make_check("sharpness", log, passed=True),
    ]

    report = run_qc(rt.repo, rt.storage, batch_id, config, checks=checks)

    assert (report.passed, report.failed) == (2, 0)
    assert report.per_check_fail == {"filesize": 2}
    assert [name for name, seq in log if seq == 1] == ["resolution", "filesize", "sharpness"]

    row = sorted(rt.repo.images(batch_id=batch_id), key=lambda r: r.seq)[0]
    assert row.status == "qc_auto_pass"
    summary = json.loads(row.qc_auto_json)
    assert summary["passed"] is True
    assert summary["failed"] == []
    assert summary["warned"] == ["filesize"]
    assert summary["short_circuited_at"] is None


def test_disabled_checks_are_skipped(workspace: Path) -> None:
    rt = open_runtime(workspace / "skua.toml")
    config = with_qc_override(rt.config, {"filesize": {"enabled": False}})
    batch_id = seed_batch(rt, n=1)
    log: list[tuple[str, int]] = []
    checks = [
        make_check("resolution", log, passed=True),
        make_check("filesize", log, passed=False),
    ]

    report = run_qc(rt.repo, rt.storage, batch_id, config, checks=checks)

    assert [name for name, _ in log] == ["resolution"]
    assert (report.passed, report.failed) == (1, 0)


def test_raising_check_becomes_a_failed_outcome(workspace: Path) -> None:
    rt = open_runtime(workspace / "skua.toml")
    batch_id = seed_batch(rt, n=1)

    class Boom:
        name: ClassVar[str] = "sharpness"

        def configure(self, cfg: dict[str, Any]) -> None:
            return None

        def run(self, ctx: ImageContext) -> CheckOutcome:
            raise RuntimeError("decode exploded")

    report = run_qc(rt.repo, rt.storage, batch_id, rt.config, checks=[Boom()])

    assert (report.passed, report.failed) == (0, 1)
    row = rt.repo.images(batch_id=batch_id)[0]
    assert row.status == "qc_auto_fail"
    assert "decode exploded" in row.qc_auto_json


def test_rerun_replaces_status_and_writes_a_new_run_id(workspace: Path) -> None:
    rt = open_runtime(workspace / "skua.toml")
    batch_id = seed_batch(rt, n=2)
    log: list[tuple[str, int]] = []

    first = run_qc(
        rt.repo,
        rt.storage,
        batch_id,
        rt.config,
        checks=[make_check("resolution", log, passed=False)],
    )
    assert first.failed == 2
    assert all(r.status == "qc_auto_fail" for r in rt.repo.images(batch_id=batch_id))

    second = run_qc(
        rt.repo,
        rt.storage,
        batch_id,
        rt.config,
        checks=[make_check("resolution", log, passed=True)],
    )
    assert second.run_id != first.run_id
    assert second.passed == 2
    assert all(r.status == "qc_auto_pass" for r in rt.repo.images(batch_id=batch_id))

    rows = rt.repo.conn.execute(
        "SELECT run_id, check_name, passed, score, threshold, duration_ms "
        "FROM qc_results ORDER BY run_id, check_name"
    ).fetchall()
    assert len(rows) == 4
    assert {r["run_id"] for r in rows} == {first.run_id, second.run_id}
    assert all(r["check_name"] == "resolution" for r in rows)
    assert all(r["duration_ms"] is not None for r in rows)
    assert all(r["threshold"] == 0.5 for r in rows)


def test_batch_qc_override_from_spec_json_is_applied(workspace: Path) -> None:
    rt = open_runtime(workspace / "skua.toml")
    batch_id = seed_batch(rt, n=1)
    rt.repo.conn.execute(
        "UPDATE batches SET spec_json = ? WHERE id = ?",
        (json.dumps({"spec": {"qc": {"resolution": {"enabled": False}}}}), batch_id),
    )
    log: list[tuple[str, int]] = []

    run_qc(
        rt.repo,
        rt.storage,
        batch_id,
        rt.config,
        checks=[
            make_check("resolution", log, passed=False),
            make_check("filesize", log, passed=True),
        ],
    )

    assert [name for name, _ in log] == ["filesize"]


def test_qc_auto_json_summary_sanitizes_numpy_scores_and_nan_detail(workspace: Path) -> None:
    """A check may hand back raw numpy scalars (np.float32 scores are common from
    OpenCV/MediaPipe) or a non-finite float in `detail`. Both must survive the trip
    into `images.qc_auto_json`, which has a `json_valid(...)` CHECK — the same class
    of bug `Repo.record_qc_results` already guards against for `qc_results.detail_json`."""
    rt = open_runtime(workspace / "skua.toml")
    batch_id = seed_batch(rt, n=1)

    class Weird:
        name: ClassVar[str] = "resolution"

        def configure(self, cfg: dict[str, Any]) -> None:
            return None

        def run(self, ctx: ImageContext) -> CheckOutcome:
            return CheckOutcome.ok(
                self.name,
                score=np.float32(0.875),
                detail={"nan_val": float("nan"), "np_val": np.float32(1.5)},
            )

    run_qc(rt.repo, rt.storage, batch_id, rt.config, checks=[Weird()])

    row = rt.repo.images(batch_id=batch_id)[0]
    summary = json.loads(row.qc_auto_json)  # raises if qc_auto_json isn't valid JSON
    assert summary["scores"]["resolution"] == pytest.approx(0.875, rel=1e-3)
    assert summary["detail"]["resolution"]["nan_val"] is None
    assert summary["detail"]["resolution"]["np_val"] == 1.5


def test_flush_degrades_the_summary_when_it_cannot_be_serialized(workspace: Path) -> None:
    """`sanitize_json_floats`/`json_default` handle non-finite floats and numpy scalars,
    but a detail blob can still carry something neither fixes (a plain object with no
    `.item()`, say). That must degrade the `qc_auto_json` summary to a minimal valid
    payload rather than raise out of `_flush` and lose every other image's already
    -written `qc_results` audit rows in the same chunk."""
    rt = open_runtime(workspace / "skua.toml")
    batch_id = seed_batch(rt, n=1)
    row = rt.repo.images(batch_id=batch_id)[0]

    outcome = CheckOutcome.ok("resolution", score=1.0, threshold=0.5)
    summary = {
        "passed": False,
        "failed": ["resolution"],
        "warned": [],
        "scores": {},
        "detail": {"resolution": {"blob": object()}},
        "short_circuited_at": None,
    }
    results = [
        _ImageResult(
            image_id=row.id, status="qc_auto_fail", outcomes=[outcome], summary=summary, phash=None
        )
    ]

    raced = _flush(rt.repo, "run-bad-summary", results)

    assert raced == 0
    stored = json.loads(rt.repo.get_image(row.id).qc_auto_json)
    assert stored == {
        "run_id": "run-bad-summary",
        "passed": False,
        "error": "summary_serialization_failed",
    }


def test_flush_counts_raced_transitions_without_aborting_the_chunk(workspace: Path) -> None:
    """A reviewer verdict (or any other actor) can move an image out of
    `QC_INPUT_STATES` between this engine reading it and the flush committing. That
    row's transition must lose the race and get counted, not blow up the chunk and
    lose the qc_results audit rows already written for its neighbours."""
    rt = open_runtime(workspace / "skua.toml")
    batch_id = seed_batch(rt, n=2)
    rows = sorted(rt.repo.images(batch_id=batch_id), key=lambda r: r.seq)

    rt.repo.transition(rows[0].id, allowed_from={"generated"}, to="qc_auto_pass", actor="qc.auto")
    rt.repo.transition(rows[0].id, allowed_from={"qc_auto_pass"}, to="qc_pass", actor="review")

    summary = {
        "passed": True,
        "failed": [],
        "warned": [],
        "scores": {},
        "detail": {},
        "short_circuited_at": None,
    }
    outcome = CheckOutcome.ok("resolution", score=1.0, threshold=0.5)
    results = [
        _ImageResult(
            image_id=rows[0].id,
            status="qc_auto_fail",
            outcomes=[outcome],
            summary=summary,
            phash=None,
        ),
        _ImageResult(
            image_id=rows[1].id,
            status="qc_auto_pass",
            outcomes=[outcome],
            summary=summary,
            phash=None,
        ),
    ]

    raced = _flush(rt.repo, "run-race", results)

    assert raced == 1
    assert rt.repo.get_image(rows[0].id).status == "qc_pass"  # verdict wins, untouched
    assert rt.repo.get_image(rows[1].id).status == "qc_auto_pass"
    result_rows = rt.repo.conn.execute(
        "SELECT image_id FROM qc_results WHERE run_id = 'run-race'"
    ).fetchall()
    assert {r["image_id"] for r in result_rows} == {rows[0].id, rows[1].id}


def test_evaluate_produces_an_engine_outcome_when_context_fails_outside_check_run() -> None:
    """A failure anywhere in `_evaluate`'s own bookkeeping — not just inside a
    `check.run()` call, which `_run_checks` already guards — must become a single
    'engine' FAIL outcome for that image rather than propagate out of `pool.map`
    and discard every other image's already-computed results."""

    class BadCtx:
        meta = type("Meta", (), {"id": "img-1", "seq": 1})()

        def release(self) -> None:
            raise RuntimeError("release exploded")

    check = make_check("resolution", [], passed=True)

    result = _evaluate(BadCtx(), [check], {"resolution": True}, short_circuit=True)

    assert result.image_id == "img-1"
    assert result.status == "qc_auto_fail"
    assert [o.name for o in result.outcomes] == ["engine"]
    assert "release exploded" in result.summary["detail"]["engine"]["error"]


def test_image_context_caches_and_releases(tmp_path: Path) -> None:
    from PIL import Image as PILImage

    from skua.storage.local import LocalStorage

    storage = LocalStorage(tmp_path)
    key = "generated/2026/08/b/x.png"
    target = tmp_path / key
    target.parent.mkdir(parents=True, exist_ok=True)
    PILImage.new("RGB", (32, 24), (10, 200, 30)).save(target)

    meta = rt_image_stub(key)
    ctx = ImageContext(meta, storage, peers=[meta])
    assert ctx.path == target
    assert ctx.pil.size == (32, 24)
    assert ctx.bgr.shape == (24, 32, 3)
    assert ctx.gray.shape == (24, 32)
    assert ctx.batch_peers == [meta]
    assert "bgr" in ctx.__dict__
    ctx.release()
    assert "bgr" not in ctx.__dict__ and "pil" not in ctx.__dict__
    assert ctx.pil.size == (32, 24)  # re-decodes on demand


def rt_image_stub(file_key: str) -> Image:
    return Image(
        id=str(ULID()),
        batch_id="b",
        seq=1,
        parent_image_id=None,
        status="generated",
        character="char01",
        style=None,
        content_grade="general",
        model="m.safetensors",
        lora_json="[]",
        prompt="p",
        negative_prompt="n",
        vars_json="{}",
        seed=1,
        cfg=6.0,
        steps=20,
        sampler="dpmpp_2m",
        scheduler="karras",
        width=32,
        height=24,
        prompt_id=None,
        file_key=file_key,
        file_bytes=None,
        sha256=None,
        phash=None,
        export_key=None,
        qc_score=None,
        qc_auto_json=None,
        qc_note=None,
        error=None,
        attempts=0,
        lease_expires_at=None,
        claim_token=None,
        favorite=0,
        excluded=0,
        created_at="2026-08-24T00:00:00Z",
        updated_at="2026-08-24T00:00:00Z",
        generated_at=None,
        qc_auto_at=None,
        reviewed_at=None,
        exported_at=None,
    )
