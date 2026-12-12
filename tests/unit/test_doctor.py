from __future__ import annotations

import pytest
from typer.testing import CliRunner

from skua.cli import app
from skua.db.doctor import (
    find_missing_files,
    reclaim_expired_leases,
    reclaim_missing_generated,
    run_doctor,
)
from skua.db.repo import Increment
from skua.errors import IllegalTransition, SkuaError
from skua.generate.runner import _settle_generated
from skua.storage.local import LocalStorage

runner = CliRunner()

PAST = "2020-01-01T00:00:00.000000Z"
FUTURE = "2999-01-01T00:00:00.000000Z"
NOW = "2026-08-24T12:00:00.000000Z"


def test_expired_lease_is_reclaimed_to_planned(repo, make_image, conn):
    stale = make_image(status="generating")
    conn.execute("UPDATE images SET lease_expires_at = ? WHERE id = ?", (PAST, stale))
    assert reclaim_expired_leases(repo, NOW) == [stale]
    image = repo.get_image(stale)
    assert image.status == "planned"
    assert image.lease_expires_at is None
    events = repo.events(stale)
    assert events[-1].actor == "doctor"
    assert events[-1].from_status == "generating"
    assert events[-1].to_status == "planned"
    assert "lease" in (events[-1].reason or "")


def test_unexpired_lease_is_untouched(repo, make_image, conn):
    fresh = make_image(status="generating")
    conn.execute("UPDATE images SET lease_expires_at = ? WHERE id = ?", (FUTURE, fresh))
    assert reclaim_expired_leases(repo, NOW) == []
    assert repo.get_image(fresh).status == "generating"
    assert repo.events(fresh) == []


def test_generating_without_lease_is_untouched(repo, make_image):
    no_lease = make_image(status="generating")
    assert reclaim_expired_leases(repo, NOW) == []
    assert repo.get_image(no_lease).status == "generating"


def test_other_statuses_with_expired_lease_are_untouched(repo, make_image, conn):
    done = make_image(status="generated")
    conn.execute("UPDATE images SET lease_expires_at = ? WHERE id = ?", (PAST, done))
    assert reclaim_expired_leases(repo, NOW) == []
    assert repo.get_image(done).status == "generated"


def test_reclaim_is_idempotent(repo, make_image, conn):
    stale = make_image(status="generating")
    conn.execute("UPDATE images SET lease_expires_at = ? WHERE id = ?", (PAST, stale))
    assert reclaim_expired_leases(repo, NOW) == [stale]
    assert reclaim_expired_leases(repo, NOW) == []


def test_stale_worker_loses_the_race_after_doctor_reclaims_its_lease(
    repo, make_image, conn, tmp_path
):
    """End-to-end simulation of the crash-resume hazard fix waves 1 hardens against:

    worker A claims a row, its lease expires (crash / GPU stall), `doctor` reclaims it
    back to `planned`, worker B claims it fresh with a new token and is still running.
    Worker A - unaware it lost ownership - now tries to settle its (stale) result. Its
    claim_token no longer matches the row's current one, so the guarded transition must
    raise `IllegalTransition` instead of overwriting worker B's claim, and the bytes it
    fetched must never reach storage.
    """
    image_id = make_image(status="planned", file_key="generated/2026/08/b/img_0001_1.png")

    # Worker A claims the row and its lease promptly expires (simulated stall/crash).
    repo.transition(
        image_id,
        {"planned"},
        "generating",
        actor="generate",
        claim_token="token-a",
        lease_expires_at=PAST,
        attempts=Increment(1),
    )
    assert reclaim_expired_leases(repo, NOW) == [image_id]
    assert repo.get_image(image_id).status == "planned"
    assert repo.get_image(image_id).claim_token is None

    # Worker B claims the same (now-planned) row with a fresh token and is still busy.
    repo.transition(
        image_id,
        {"planned"},
        "generating",
        actor="generate",
        claim_token="token-b",
        lease_expires_at=FUTURE,
        attempts=Increment(1),
    )

    # Worker A finishes late and tries to settle under its now-superseded token.
    storage = LocalStorage(tmp_path)
    stale_row = repo.get_image(image_id)  # still carries worker A's own view of the row
    with pytest.raises(IllegalTransition):
        _settle_generated(repo, stale_row, storage, b"PNGDATA", claim_token="token-a")

    image = repo.get_image(image_id)
    assert image.status == "generating"
    assert image.claim_token == "token-b"  # worker B's claim survives untouched
    assert not storage.exists(stale_row.file_key)  # worker A's bytes were never written


class _FakeStorage:
    def __init__(self, present: set[str]) -> None:
        self.present = present

    def exists(self, key: str) -> bool:
        return key in self.present


def test_missing_files_are_reported(repo, make_image, conn):
    here = make_image(status="generated")
    gone = make_image(status="qc_pass")
    never = make_image(status="planned")
    conn.execute("UPDATE images SET file_key = 'a.png' WHERE id = ?", (here,))
    conn.execute("UPDATE images SET file_key = 'b.png' WHERE id = ?", (gone,))
    storage = _FakeStorage({"a.png"})
    assert find_missing_files(repo, storage) == [(gone, "b.png")]
    assert never not in [image_id for image_id, _ in find_missing_files(repo, storage)]


def test_run_doctor_combines_both(repo, make_image, conn):
    stale = make_image(status="generating")
    conn.execute("UPDATE images SET lease_expires_at = ? WHERE id = ?", (PAST, stale))
    gone = make_image(status="generated")
    conn.execute("UPDATE images SET file_key = 'b.png' WHERE id = ?", (gone,))
    report = run_doctor(repo, _FakeStorage(set()), NOW)
    assert report.reclaimed == [stale]
    assert report.missing_files == [(gone, "b.png")]


def test_run_doctor_without_storage_skips_orphan_scan(repo, make_image, conn):
    gone = make_image(status="generated")
    conn.execute("UPDATE images SET file_key = 'b.png' WHERE id = ?", (gone,))
    assert run_doctor(repo, None, NOW).missing_files == []


def test_reclaim_missing_generated_requires_repair_flag(repo, make_image, conn):
    """Without `repair=True`, `run_doctor` only *reports* a generated row with a
    missing file - it must not touch the row (the pre-existing, default behavior)."""
    gone = make_image(status="generated", file_key="b.png", prompt_id="p1")
    conn.execute(
        "UPDATE images SET lease_expires_at = ?, claim_token = 'tok' WHERE id = ?",
        (FUTURE, gone),
    )
    storage = _FakeStorage(set())

    report = run_doctor(repo, storage, NOW)  # repair defaults to False
    assert report.missing_files == [(gone, "b.png")]
    assert report.repaired == []
    image = repo.get_image(gone)
    assert image.status == "generated"
    assert image.file_key == "b.png"


def test_reclaim_missing_generated_with_repair_reclaims_to_planned(repo, make_image, conn):
    gone = make_image(status="generated", file_key="b.png", prompt_id="p1")
    conn.execute(
        "UPDATE images SET lease_expires_at = ?, claim_token = 'tok',"
        " generated_at = ?, file_bytes = 123, sha256 = ? WHERE id = ?",
        (FUTURE, NOW, "d" * 64, gone),
    )
    storage = _FakeStorage(set())

    report = run_doctor(repo, storage, NOW, repair=True)
    assert report.missing_files == [(gone, "b.png")]
    assert report.repaired == [gone]

    image = repo.get_image(gone)
    assert image.status == "planned"
    # file_key is the plan-time value the retry needs - nothing recomputes it, so it
    # must be KEPT, not cleared (only what described the now-missing artifact is).
    assert image.file_key == "b.png"
    assert image.file_bytes is None
    assert image.sha256 is None
    assert image.generated_at is None
    assert image.prompt_id is None
    assert image.lease_expires_at is None
    assert image.claim_token is None
    event = repo.events(gone)[-1]
    assert event.actor == "doctor"
    assert event.from_status == "generated"
    assert event.to_status == "planned"
    assert event.reason == "generated_file_missing"


def test_reclaim_missing_generated_with_repair_preserves_favorite(repo, make_image, conn):
    """`favorite` is human metadata, never in the field list `reclaim_missing_generated`
    passes to `transition()` - it must survive doctor's `--repair` reclaim exactly like
    it survives every other transition."""
    gone = make_image(status="generated", file_key="b.png", prompt_id="p1")
    repo.set_favorite(gone, True)
    conn.execute(
        "UPDATE images SET lease_expires_at = ?, claim_token = 'tok',"
        " generated_at = ?, file_bytes = 123, sha256 = ? WHERE id = ?",
        (FUTURE, NOW, "d" * 64, gone),
    )
    storage = _FakeStorage(set())

    report = run_doctor(repo, storage, NOW, repair=True)
    assert report.repaired == [gone]

    image = repo.get_image(gone)
    assert image.status == "planned"
    assert image.favorite == 1


def test_reclaim_missing_generated_leaves_present_files_alone(repo, make_image, conn):
    here = make_image(status="generated", file_key="a.png")
    storage = _FakeStorage({"a.png"})
    assert reclaim_missing_generated(repo, storage) == []
    assert repo.get_image(here).status == "generated"


def test_reclaim_missing_generated_only_touches_generated_status(repo, make_image, conn):
    """QC/export statuses also track a `file_key`, but reclaiming those back to
    `planned` would discard review/export history - out of scope for this path."""
    reviewed = make_image(status="qc_pass", file_key="c.png")
    storage = _FakeStorage(set())
    assert reclaim_missing_generated(repo, storage) == []
    assert repo.get_image(reviewed).status == "qc_pass"


def test_force_status_allows_any_to_any(repo, make_image):
    image_id = make_image(status="exported")
    repo.force_status(image_id, "planned", actor="cli.admin", reason="manual redo")
    image = repo.get_image(image_id)
    assert image.status == "planned"
    event = repo.events(image_id)[-1]
    assert event.actor == "cli.admin"
    assert event.from_status == "exported"
    assert event.to_status == "planned"
    assert event.reason == "manual redo"


def test_force_status_rejects_unknown_status_and_missing_image(repo, make_image):
    image_id = make_image()
    with pytest.raises(SkuaError):
        repo.force_status(image_id, "bogus")
    with pytest.raises(SkuaError):
        repo.force_status("no-such-image", "planned")


def test_admin_set_status_cli(tmp_path, monkeypatch, repo, make_image, db_path):
    image_id = make_image(status="generated")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "skua.toml").write_text(
        f'[paths]\ndata_root = "{tmp_path}"\ndb_path = "{db_path}"\n', encoding="utf-8"
    )
    result = runner.invoke(app, ["admin", "set-status", image_id, "qc_pass", "--reason", "rescue"])
    assert result.exit_code == 0, result.stdout
    assert "generated -> qc_pass" in result.stdout


def test_doctor_cli_reports_counts(tmp_path, monkeypatch, repo, make_image, conn, db_path):
    stale = make_image(status="generating")
    conn.execute("UPDATE images SET lease_expires_at = ? WHERE id = ?", (PAST, stale))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "skua.toml").write_text(
        f'[paths]\ndata_root = "{tmp_path}"\ndb_path = "{db_path}"\n', encoding="utf-8"
    )
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0, result.stdout
    assert "reclaimed 1" in result.stdout


def test_doctor_cli_repair_flag_reclaims_missing_generated(
    tmp_path, monkeypatch, repo, make_image, conn, db_path
):
    gone = make_image(status="generated", file_key="missing/img.png")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "skua.toml").write_text(
        f'[paths]\ndata_root = "{tmp_path}"\ndb_path = "{db_path}"\n', encoding="utf-8"
    )

    without_repair = runner.invoke(app, ["doctor"])
    assert without_repair.exit_code == 0, without_repair.stdout
    assert "missing files: 1" in without_repair.stdout
    assert repo.get_image(gone).status == "generated"

    with_repair = runner.invoke(app, ["doctor", "--repair"])
    assert with_repair.exit_code == 0, with_repair.stdout
    assert "repaired 1" in with_repair.stdout
    image = repo.get_image(gone)
    assert image.status == "planned"
    assert image.file_key == "missing/img.png"  # kept: it's what the retry regenerates into
