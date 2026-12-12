from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from skua.db.engine import tx
from skua.db.models import Batch, Image
from skua.db.repo import Increment
from skua.db.states import TRANSITIONS, ImageStatus
from skua.errors import IllegalTransition, SkuaError
from skua.util import utc_now_iso


@pytest.mark.parametrize("to", list(ImageStatus), ids=lambda s: f"to_{s.value}")
@pytest.mark.parametrize("frm", list(ImageStatus), ids=lambda s: f"from_{s.value}")
def test_transition_matrix_is_exhaustively_enforced(repo, make_image, frm, to):
    image_id = make_image(status=frm.value)
    legal = to in TRANSITIONS[frm]
    if legal:
        repo.transition(image_id, {frm.value}, to.value, actor="test")
        assert repo.get_image(image_id).status == to.value
    else:
        with pytest.raises(IllegalTransition) as exc:
            repo.transition(image_id, {frm.value}, to.value, actor="test")
        assert exc.value.image_id == image_id
        assert exc.value.to == to.value
        assert repo.get_image(image_id).status == frm.value


def test_transition_writes_an_event_row(repo, make_image):
    image_id = make_image(status="generated")
    repo.transition(image_id, {"generated"}, "qc_auto_pass", actor="qc.auto", reason="run-1")
    events = repo.events(image_id)
    assert len(events) == 1
    assert events[0].from_status == "generated"
    assert events[0].to_status == "qc_auto_pass"
    assert events[0].actor == "qc.auto"
    assert events[0].reason == "run-1"


def test_transition_applies_extra_field_updates(repo, make_image):
    image_id = make_image(status="generating")
    stamp = utc_now_iso()
    repo.transition(
        image_id,
        {"generating"},
        "generated",
        actor="generate",
        file_key="generated/2026/08/b/x.png",
        file_bytes=123456,
        sha256="d" * 64,
        generated_at=stamp,
    )
    image = repo.get_image(image_id)
    assert image.file_key == "generated/2026/08/b/x.png"
    assert image.file_bytes == 123456
    assert image.sha256 == "d" * 64
    assert image.generated_at == stamp
    assert image.updated_at >= stamp


def test_transition_supports_increment_sentinel(repo, make_image):
    image_id = make_image(status="generating")
    repo.transition(
        image_id,
        {"generating"},
        "gen_failed",
        actor="generate",
        attempts=Increment(1),
        error="boom",
    )
    assert repo.get_image(image_id).attempts == 1
    repo.transition(image_id, {"gen_failed"}, "generating", actor="generate")
    repo.transition(image_id, {"generating"}, "gen_failed", actor="generate", attempts=Increment(1))
    assert repo.get_image(image_id).attempts == 2


def test_transition_rejects_unknown_field(repo, make_image):
    image_id = make_image(status="generating")
    with pytest.raises(SkuaError):
        repo.transition(image_id, {"generating"}, "generated", actor="x", not_a_column=1)


def test_transition_rejects_empty_allowed_from(repo, make_image):
    image_id = make_image(status="generating")
    with pytest.raises(SkuaError):
        repo.transition(image_id, set(), "generated", actor="x")


def test_transition_lost_race_raises_and_writes_no_event(repo, make_image):
    """allowed_from is legal for `to`, but the row is in a different state."""
    image_id = make_image(status="planned")
    with pytest.raises(IllegalTransition):
        repo.transition(image_id, {"generating"}, "generated", actor="generate")
    assert repo.get_image(image_id).status == "planned"
    assert repo.events(image_id) == []


def test_transition_accepts_multiple_allowed_from(repo, make_image):
    image_id = make_image(status="gen_failed")
    repo.transition(image_id, {"planned", "gen_failed"}, "generating", actor="generate")
    assert repo.get_image(image_id).status == "generating"


def test_transition_guard_mismatch_raises_illegal_transition(repo, make_image, conn):
    """A `guard={"claim_token": ...}` that no longer matches the row's current value
    must behave exactly like any other lost race: `IllegalTransition`, no status
    change, no event row - not a silent no-op and not a clobber."""
    image_id = make_image(status="generating")
    conn.execute("UPDATE images SET claim_token = 'token-a' WHERE id = ?", (image_id,))
    with pytest.raises(IllegalTransition):
        repo.transition(
            image_id,
            {"generating"},
            "generated",
            actor="generate",
            guard={"claim_token": "token-b"},
            file_key="x.png",
        )
    image = repo.get_image(image_id)
    assert image.status == "generating"
    assert image.claim_token == "token-a"
    assert image.file_key is None
    assert repo.events(image_id) == []


def test_transition_guard_match_succeeds(repo, make_image, conn):
    image_id = make_image(status="generating")
    conn.execute("UPDATE images SET claim_token = 'token-a' WHERE id = ?", (image_id,))
    repo.transition(
        image_id,
        {"generating"},
        "generated",
        actor="generate",
        guard={"claim_token": "token-a"},
        file_key="x.png",
    )
    image = repo.get_image(image_id)
    assert image.status == "generated"
    assert image.file_key == "x.png"


def test_transition_rejects_unguardable_column(repo, make_image):
    image_id = make_image(status="generating")
    with pytest.raises(SkuaError):
        repo.transition(image_id, {"generating"}, "generated", actor="generate", guard={"id": "x"})


def test_cancel_settle_from_planned(repo, make_image):
    image_id = make_image(status="planned")
    repo.cancel_settle(image_id, "planned")
    image = repo.get_image(image_id)
    assert image.status == "cancelled"


def test_cancel_settle_generating_without_any_token_is_rejected_up_front(repo, make_image):
    """design decision 8: a generating row may never be cancelled unguarded."""
    image_id = make_image(status="generating")
    with pytest.raises(ValueError, match="claim_token"):
        repo.cancel_settle(image_id, "generating")
    assert repo.get_image(image_id).status == "generating"


def test_cancel_settle_from_generating_requires_claim_token_guard(repo, make_image, conn):
    image_id = make_image(status="generating")
    conn.execute(
        "UPDATE images SET claim_token = 'tok-a', lease_expires_at = 't', prompt_id = 'p1'"
        " WHERE id = ?",
        (image_id,),
    )
    repo.cancel_settle(image_id, "generating", claim_token="tok-a")
    image = repo.get_image(image_id)
    assert image.status == "cancelled"


def test_cancel_settle_clears_lease_prompt_and_claim_token(repo, make_image, conn):
    image_id = make_image(status="generating")
    conn.execute(
        "UPDATE images SET claim_token = 'tok-a', lease_expires_at = 't', prompt_id = 'p1'"
        " WHERE id = ?",
        (image_id,),
    )
    repo.cancel_settle(image_id, "generating", claim_token="tok-a")
    image = repo.get_image(image_id)
    assert image.lease_expires_at is None
    assert image.prompt_id is None
    assert image.claim_token is None


def test_cancel_settle_writes_generate_cancel_event(repo, make_image):
    image_id = make_image(status="planned")
    repo.cancel_settle(image_id, "planned")
    events = repo.events(image_id)
    assert len(events) == 1
    assert events[0].from_status == "planned"
    assert events[0].to_status == "cancelled"
    assert events[0].actor == "generate.cancel"
    assert events[0].reason == "user_cancelled"


def test_cancel_settle_from_generating_without_matching_claim_token_raises(repo, make_image, conn):
    """A stale worker's cancel attempt (claim already reclaimed by `doctor` and
    re-issued to a second claimant) must lose the race atomically, exactly like any
    other guarded transition -- not cancel a row it no longer owns."""
    image_id = make_image(status="generating")
    conn.execute("UPDATE images SET claim_token = 'tok-a' WHERE id = ?", (image_id,))
    with pytest.raises(IllegalTransition):
        repo.cancel_settle(image_id, "generating", claim_token="tok-stale")
    image = repo.get_image(image_id)
    assert image.status == "generating"
    assert image.claim_token == "tok-a"
    assert repo.events(image_id) == []


def test_cancel_settle_loses_race_to_a_settle_that_already_won(repo, make_image, conn):
    """Decision 9: whichever conditional UPDATE lands first wins. If the row already
    settled to `generated` before the cancel worker's UPDATE runs, cancel must not
    clobber it."""
    image_id = make_image(status="generating")
    conn.execute("UPDATE images SET claim_token = 'tok-a' WHERE id = ?", (image_id,))
    repo.transition(
        image_id,
        {"generating"},
        "generated",
        actor="generate",
        guard={"claim_token": "tok-a"},
        file_key="x.png",
    )
    with pytest.raises(IllegalTransition):
        repo.cancel_settle(image_id, "generating", claim_token="tok-a")
    image = repo.get_image(image_id)
    assert image.status == "generated"
    assert image.file_key == "x.png"


def test_cancel_settle_wins_race_against_a_late_settle(repo, make_image, conn):
    """The mirror case: cancel's conditional UPDATE lands first, so the late
    `generating -> generated` settle attempt (same claim_token) loses instead of
    overwriting the cancelled result."""
    image_id = make_image(status="generating")
    conn.execute("UPDATE images SET claim_token = 'tok-a' WHERE id = ?", (image_id,))
    repo.cancel_settle(image_id, "generating", claim_token="tok-a")
    with pytest.raises(IllegalTransition):
        repo.transition(
            image_id,
            {"generating"},
            "generated",
            actor="generate",
            guard={"claim_token": "tok-a"},
            file_key="x.png",
        )
    image = repo.get_image(image_id)
    assert image.status == "cancelled"
    assert image.file_key is None


def test_cancel_settle_cannot_cancel_an_already_generated_row(repo, make_image):
    image_id = make_image(status="generated")
    with pytest.raises(IllegalTransition):
        repo.cancel_settle(image_id, "generated")
    assert repo.get_image(image_id).status == "generated"


def test_renew_lease_extends_when_token_matches(repo, make_image, conn):
    image_id = make_image(status="generating")
    conn.execute(
        "UPDATE images SET claim_token = 'token-a',"
        " lease_expires_at = '2020-01-01T00:00:00.000000Z' WHERE id = ?",
        (image_id,),
    )
    repo.renew_lease(image_id, "token-a", "2030-01-01T00:00:00.000000Z")
    assert repo.get_image(image_id).lease_expires_at == "2030-01-01T00:00:00.000000Z"


def test_renew_lease_no_ops_on_token_mismatch(repo, make_image, conn):
    """A stale worker's renewal must be a silent no-op - it discovers it lost
    ownership at settle time, via `transition(..., guard=...)`, not here."""
    image_id = make_image(status="generating")
    conn.execute(
        "UPDATE images SET claim_token = 'token-a',"
        " lease_expires_at = '2020-01-01T00:00:00.000000Z' WHERE id = ?",
        (image_id,),
    )
    repo.renew_lease(image_id, "token-b", "2030-01-01T00:00:00.000000Z")
    image = repo.get_image(image_id)
    assert image.lease_expires_at == "2020-01-01T00:00:00.000000Z"
    assert image.claim_token == "token-a"


def test_renew_lease_no_ops_when_not_generating(repo, make_image, conn):
    image_id = make_image(status="planned")
    conn.execute("UPDATE images SET claim_token = 'token-a' WHERE id = ?", (image_id,))
    repo.renew_lease(image_id, "token-a", "2030-01-01T00:00:00.000000Z")
    assert repo.get_image(image_id).lease_expires_at is None


def test_set_favorite_marks_and_unmarks(repo, make_image):
    image_id = make_image(status="generated")
    assert repo.get_image(image_id).favorite == 0

    repo.set_favorite(image_id, True)
    assert repo.get_image(image_id).favorite == 1

    repo.set_favorite(image_id, False)
    assert repo.get_image(image_id).favorite == 0


def test_set_favorite_does_not_write_an_image_event(repo, make_image):
    """`favorite` is human metadata, not a pipeline state - it must never go through
    `transition()` or leave an `image_events` row."""
    image_id = make_image(status="generated")
    repo.set_favorite(image_id, True)
    assert repo.events(image_id) == []


def test_set_favorite_unknown_id_raises(repo):
    with pytest.raises(SkuaError):
        repo.set_favorite("does-not-exist", True)


def test_images_filters_by_favorite(repo, make_image):
    fav = make_image(status="generated")
    make_image(status="generated")
    repo.set_favorite(fav, True)
    assert [img.id for img in repo.images(favorite=True)] == [fav]
    assert len(repo.images(favorite=False)) == 1
    assert len(repo.images()) == 2


def test_create_and_find_batch(repo, batch):
    assert isinstance(batch, Batch)
    assert repo.get_batch(batch.id).name == batch.name
    assert repo.get_batch_by_hash(batch.spec_hash).id == batch.id
    assert repo.find_batch(batch.id).id == batch.id
    assert repo.find_batch(batch.id[:8]).id == batch.id
    assert repo.find_batch("char01-studio-01").id == batch.id
    with pytest.raises(SkuaError):
        repo.find_batch("nope")


def test_find_batch_ambiguous_prefix(repo):
    for suffix in ("AA", "AB"):
        repo.create_batch(
            name=f"n{suffix}",
            spec_path=None,
            spec_json="{}",
            spec_hash=f"hash{suffix}",
            workflow_template="sdxl_txt2img",
            planned_count=0,
        )
    conn = repo.conn
    conn.execute("UPDATE batches SET id = 'ZZZ1' WHERE spec_hash = 'hashAA'")
    conn.execute("UPDATE batches SET id = 'ZZZ2' WHERE spec_hash = 'hashAB'")
    with pytest.raises(SkuaError) as exc:
        repo.find_batch("ZZZ")
    assert "ambiguous" in str(exc.value)


def test_find_batch_ambiguous_name(repo):
    for i in (1, 2):
        repo.create_batch(
            name="same-name",
            spec_path=None,
            spec_json="{}",
            spec_hash=f"h{i}",
            workflow_template="sdxl_txt2img",
            planned_count=0,
        )
    with pytest.raises(SkuaError):
        repo.find_batch("same-name")


def test_set_batch_status_stamps_completed_at(repo, batch):
    repo.set_batch_status(batch.id, "running")
    assert repo.get_batch(batch.id).completed_at is None
    repo.set_batch_status(batch.id, "completed")
    assert repo.get_batch(batch.id).completed_at is not None


def test_images_filters_and_pagination(repo, make_image):
    make_image(status="planned")
    make_image(status="generated", character="char02")
    make_image(status="generated")
    assert len(repo.images()) == 3
    assert len(repo.images(status="generated")) == 2
    assert len(repo.images(status={"planned", "generated"})) == 3
    assert len(repo.images(character="char02")) == 1
    assert len(repo.images(limit=2)) == 2
    assert len(repo.images(limit=2, offset=2)) == 1
    assert [img.seq for img in repo.images()] == [1, 2, 3]


def test_image_model_mirrors_every_column(repo, make_image):
    image_id = make_image()
    image = repo.get_image(image_id)
    assert isinstance(image, Image)
    assert image.resolution == "1024x1536"
    columns = {row["name"] for row in repo.conn.execute("PRAGMA table_info(images)").fetchall()}
    assert columns == {f.name for f in Image.__dataclass_fields__.values()}


def test_counts_by_status(repo, make_image, batch):
    make_image(status="planned")
    make_image(status="generated")
    make_image(status="generated")
    assert repo.counts_by_status() == {"planned": 1, "generated": 2}
    assert repo.counts_by_status(batch.id) == {"planned": 1, "generated": 2}
    assert repo.counts_by_status("other") == {}


def test_phash_candidates_filters_status_and_character(repo, make_image, conn):
    a = make_image(status="qc_pass")
    b = make_image(status="qc_auto_fail")
    c = make_image(status="qc_pass", character="char02")
    conn.execute("UPDATE images SET phash = 'ffffffffffffffff' WHERE id = ?", (a,))
    conn.execute("UPDATE images SET phash = '0000000000000000' WHERE id = ?", (b,))
    conn.execute("UPDATE images SET phash = '1111111111111111' WHERE id = ?", (c,))
    got = repo.phash_candidates("char01", {"qc_pass", "exported", "published"})
    assert got == [(a, "ffffffffffffffff")]


def test_last_human_event_only_sees_reviewer(repo, make_image):
    image_id = make_image(status="generated")
    repo.transition(image_id, {"generated"}, "qc_auto_fail", actor="qc.auto")
    assert repo.last_human_event(image_id) is None
    repo.transition(image_id, {"qc_auto_fail"}, "qc_pass", actor="qc.review")
    event = repo.last_human_event(image_id)
    assert event is not None
    assert event.from_status == "qc_auto_fail"
    assert event.to_status == "qc_pass"


@dataclass(frozen=True)
class _Outcome:
    name: str
    passed: bool
    severity: str
    score: float | None
    threshold: float | None
    detail: dict


def test_record_qc_results_is_upsert_per_run(repo, make_image):
    image_id = make_image(status="generated")
    outcome = _Outcome("sharpness", False, "fail", 42.0, 100.0, {"var": 42.0})
    repo.record_qc_results(image_id, "run-1", [outcome])
    repo.record_qc_results(image_id, "run-1", [outcome])  # rerun of the same run_id
    rows = repo.conn.execute("SELECT * FROM qc_results WHERE image_id = ?", (image_id,)).fetchall()
    assert len(rows) == 1
    assert rows[0]["passed"] == 0
    assert rows[0]["severity"] == "fail"
    assert rows[0]["score"] == 42.0
    assert json.loads(rows[0]["detail_json"]) == {"var": 42.0}


def test_insert_planned_images_rejects_unknown_column(repo, batch):
    with pytest.raises(SkuaError):
        repo.insert_planned_images([{"id": "x", "batch_id": batch.id, "bogus": 1}])


def _minimal_image_row(batch_id: str, seq: int, image_id: str, **overrides: object) -> dict:
    row = {
        "id": image_id,
        "batch_id": batch_id,
        "seq": seq,
        "character": "char01",
        "style": "photorealistic",
        "model": "juggernautXL_v9.safetensors",
        "prompt": "char01, 1girl, solo",
        "seed": 1000 + seq,
        "cfg": 6.0,
        "steps": 28,
        "sampler": "dpmpp_2m",
        "scheduler": "karras",
        "width": 1024,
        "height": 1536,
    }
    row.update(overrides)
    return row


def test_insert_planned_images_row_omitting_default_column_gets_schema_default(repo, batch):
    """A row that doesn't set content_grade must not be forced to NULL just because a
    sibling row in the same call supplies that key (regression for the UNION-of-keys
    bug: differing column shapes across rows used to poison each other with NULL)."""
    row_without_grade = _minimal_image_row(batch.id, 1, "img-no-grade")
    row_with_grade = _minimal_image_row(batch.id, 2, "img-with-grade", content_grade="premium")
    repo.insert_planned_images([row_without_grade, row_with_grade])

    without_grade = repo.get_image("img-no-grade")
    with_grade = repo.get_image("img-with-grade")
    assert without_grade.content_grade == "general"  # schema DEFAULT, not NULL
    assert with_grade.content_grade == "premium"
    # sanity: the other NOT-NULL-with-DEFAULT columns also got their defaults
    assert without_grade.lora_json == "[]"
    assert without_grade.negative_prompt == ""
    assert without_grade.vars_json == "{}"
    assert without_grade.attempts == 0


def test_record_qc_results_sanitizes_nan_detail_to_null(repo, make_image):
    image_id = make_image(status="generated")
    outcome = _Outcome("sharpness", False, "fail", None, None, {"v": float("nan")})
    repo.record_qc_results(image_id, "run-nan", [outcome])
    row = repo.conn.execute(
        "SELECT detail_json FROM qc_results WHERE image_id = ? AND run_id = ?",
        (image_id, "run-nan"),
    ).fetchone()
    assert json.loads(row["detail_json"]) == {"v": None}


def test_record_qc_results_sanitizes_infinity_detail_to_null(repo, make_image):
    image_id = make_image(status="generated")
    outcome = _Outcome(
        "sharpness",
        False,
        "fail",
        None,
        None,
        {"pos": float("inf"), "neg": float("-inf"), "nested": {"v": math.inf}},
    )
    repo.record_qc_results(image_id, "run-inf", [outcome])
    row = repo.conn.execute(
        "SELECT detail_json FROM qc_results WHERE image_id = ? AND run_id = ?",
        (image_id, "run-inf"),
    ).fetchone()
    assert json.loads(row["detail_json"]) == {"pos": None, "neg": None, "nested": {"v": None}}


def test_record_qc_results_coerces_numpy_scalars_in_detail(repo, make_image):
    image_id = make_image(status="generated")
    outcome = _Outcome("sharpness", True, "info", 1.0, 0.5, {"v": np.float32(1.5)})
    repo.record_qc_results(image_id, "run-np", [outcome])
    row = repo.conn.execute(
        "SELECT detail_json FROM qc_results WHERE image_id = ? AND run_id = ?",
        (image_id, "run-np"),
    ).fetchone()
    assert json.loads(row["detail_json"]) == {"v": 1.5}


def test_record_qc_results_rejects_non_serializable_detail(repo, make_image):
    image_id = make_image(status="generated")
    outcome = _Outcome("sharpness", True, "info", 1.0, 0.5, {"v": object()})
    with pytest.raises(SkuaError):
        repo.record_qc_results(image_id, "run-bad", [outcome])


def test_transition_is_atomic_under_outer_transaction(repo, make_image, conn):
    """If an outer caller opens the transaction, transition's UPDATE+INSERT pair must be
    isolated in a SAVEPOINT: a failing event INSERT must not leave the status UPDATE
    intact for the outer transaction to commit."""
    image_id = make_image(status="generated")
    with tx(conn):
        conn.execute("ALTER TABLE image_events RENAME TO image_events_broken")
        try:
            with pytest.raises(sqlite3.OperationalError):
                repo.transition(image_id, {"generated"}, "qc_auto_pass", actor="qc.auto")
        finally:
            conn.execute("ALTER TABLE image_events_broken RENAME TO image_events")
    assert repo.get_image(image_id).status == "generated"
    assert repo.events(image_id) == []


def test_batches_lists_newest_first(repo):
    for name in ("playground-aaa", "cli-batch", "playground-bbb"):
        repo.create_batch(name, None, "{}", f"hash-{name}", "sdxl_txt2img", 1)
    names = [b.name for b in repo.batches()]
    assert names == ["playground-bbb", "cli-batch", "playground-aaa"]


def test_batches_filters_by_name_prefix(repo):
    for name in ("playground-aaa", "cli-batch", "playground-bbb"):
        repo.create_batch(name, None, "{}", f"hash-{name}", "sdxl_txt2img", 1)
    assert [b.name for b in repo.batches(name_prefix="playground-")] == [
        "playground-bbb",
        "playground-aaa",
    ]


def test_batches_name_prefix_escapes_like_wildcards(repo):
    repo.create_batch("play%ground", None, "{}", "h1", "sdxl_txt2img", 1)
    repo.create_batch("playXground", None, "{}", "h2", "sdxl_txt2img", 1)
    assert [b.name for b in repo.batches(name_prefix="play%")] == ["play%ground"]


def test_batches_honours_limit_and_offset(repo):
    for i in range(5):
        repo.create_batch(f"playground-{i}", None, "{}", f"h{i}", "sdxl_txt2img", 1)
    page = repo.batches(name_prefix="playground-", limit=2, offset=1)
    assert [b.name for b in page] == ["playground-3", "playground-2"]


def test_batches_before_returns_only_strictly_older_rows(repo, conn):
    # Created in order row0..row3, so ULIDs sort row0 < row1 < row2 < row3. Rows 1
    # and 2 are forced to the *same* created_at, so newest-first order must fall
    # back to the `id` tiebreak between them: row3, row2, row1, row0.
    rows = [
        repo.create_batch(f"playground-{i}", None, "{}", f"h{i}", "sdxl_txt2img", 1)
        for i in range(4)
    ]
    stamps = [
        "2026-01-01T00:00:01.000000Z",
        "2026-01-01T00:00:02.000000Z",
        "2026-01-01T00:00:02.000000Z",
        "2026-01-01T00:00:03.000000Z",
    ]
    for row, stamp in zip(rows, stamps, strict=True):
        conn.execute("UPDATE batches SET created_at = ? WHERE id = ?", (stamp, row.id))
    conn.commit()

    newest_first = repo.batches(name_prefix="playground-")
    assert [b.id for b in newest_first] == [rows[3].id, rows[2].id, rows[1].id, rows[0].id]

    cursor_row = newest_first[1]  # row2: (t2, id2)
    older = repo.batches(name_prefix="playground-", before=(cursor_row.created_at, cursor_row.id))
    assert [b.id for b in older] == [rows[1].id, rows[0].id]


def test_cursor_queries_are_sqlite_postgres_portable(repo, conn, monkeypatch):
    """Pins the explicit OR-form the design doc requires -- a tuple/row-value
    comparison like `(created_at, id) < (?, ?)` would behave the same on SQLite but
    isn't the agreed-portable shape, so assert the literal, still-parameterized SQL
    text (via a spy on `execute`, since `sqlite3`'s trace callback only hands back
    the fully-substituted statement, which would hide a tuple-comparison rewrite
    just as well)."""

    # `sqlite3.Connection.execute` is a read-only attribute on an immutable C type,
    # so it can't be monkeypatched directly -- swap `repo.conn` (a plain Python
    # attribute) for a thin spy that forwards everything to the real connection.
    class _SpyConn:
        def __init__(self, real: sqlite3.Connection) -> None:
            self._real = real
            self.captured: list[str] = []

        def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
            self.captured.append(sql)
            return self._real.execute(sql, *args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._real, name)

    spy_conn = _SpyConn(conn)
    monkeypatch.setattr(repo, "conn", spy_conn)
    repo.batches(before=("2026-01-01T00:00:00.000000Z", "some-id"))
    assert any(
        "(created_at < ?) OR (created_at = ? AND id < ?)" in sql for sql in spy_conn.captured
    ), spy_conn.captured

    spy_conn.captured.clear()
    repo.gallery_images("playground-", before=("2026-01-01T00:00:00.000000Z", "some-id"))
    assert any(
        "(i.created_at < ?) OR (i.created_at = ? AND i.id < ?)" in sql for sql in spy_conn.captured
    ), spy_conn.captured


# ------------------------------------------------------------------------- gallery


def test_gallery_images_excludes_cli_batches_and_missing_files(repo, make_image, batch):
    playground = repo.create_batch("playground-x", None, "{}", "hx", "sdxl_txt2img", 0)
    file_backed = make_image(
        status="generated", batch_id=playground.id, file_key="a.png", sha256="a" * 64
    )
    make_image(status="generated", batch_id=playground.id)  # no file at all -> excluded
    make_image(
        status="generated", batch_id=batch.id, file_key="b.png", sha256="b" * 64
    )  # not playground- -> excluded

    assert [img.id for img in repo.gallery_images("playground-")] == [file_backed]


def test_gallery_images_excludes_file_key_without_sha256(repo, make_image, batch):
    """`file_key` alone is plan-time and never cleared (doctor.py keeps it on purpose
    when a `generated` file vanishes), so a planned/generating/gen_failed/cancelled row
    that carries a `file_key` but was never actually settled to a real file (no
    `sha256`) must not show up in the gallery -- it has nothing to display, and
    listing it is exactly the /media 500-per-tile bug this test pins."""
    playground = repo.create_batch("playground-x", None, "{}", "hx", "sdxl_txt2img", 0)
    make_image(status="gen_failed", batch_id=playground.id, file_key="a.png", sha256=None)
    make_image(status="cancelled", batch_id=playground.id, file_key="b.png", sha256=None)

    assert repo.gallery_images("playground-") == []


def test_gallery_images_includes_qc_transitioned_file_backed_rows(repo, make_image, batch):
    """An image that has moved past `generated` into QC keeps appearing as long as it
    still has a real file (`sha256` set) -- the filter is status-independent."""
    playground = repo.create_batch("playground-x", None, "{}", "hx", "sdxl_txt2img", 0)
    qc_passed = make_image(
        status="qc_auto_pass", batch_id=playground.id, file_key="a.png", sha256="c" * 64
    )

    assert [img.id for img in repo.gallery_images("playground-")] == [qc_passed]


def test_gallery_images_filters_by_favorite_excluded_and_model(repo):
    playground = repo.create_batch("playground-x", None, "{}", "hx", "sdxl_txt2img", 0)
    repo.insert_planned_images(
        [
            {
                "id": "img-fav",
                "batch_id": playground.id,
                "seq": 1,
                "character": "char01",
                "style": "photorealistic",
                "content_grade": "general",
                "model": "modelA.safetensors",
                "lora_json": "[]",
                "prompt": "p",
                "negative_prompt": "",
                "vars_json": "{}",
                "seed": 1,
                "cfg": 6.0,
                "steps": 28,
                "sampler": "dpmpp_2m",
                "scheduler": "karras",
                "width": 1024,
                "height": 1536,
                "file_key": "fav.png",
                "sha256": "1" * 64,
            },
            {
                "id": "img-excluded",
                "batch_id": playground.id,
                "seq": 2,
                "character": "char01",
                "style": "photorealistic",
                "content_grade": "general",
                "model": "modelB.safetensors",
                "lora_json": "[]",
                "prompt": "p",
                "negative_prompt": "",
                "vars_json": "{}",
                "seed": 2,
                "cfg": 6.0,
                "steps": 28,
                "sampler": "dpmpp_2m",
                "scheduler": "karras",
                "width": 1024,
                "height": 1536,
                "file_key": "excluded.png",
                "sha256": "2" * 64,
            },
        ]
    )
    repo.set_favorite("img-fav", True)
    repo.set_excluded("img-excluded", True)

    assert [img.id for img in repo.gallery_images("playground-", favorite=True)] == ["img-fav"]
    assert [img.id for img in repo.gallery_images("playground-", excluded=True)] == ["img-excluded"]
    assert [img.id for img in repo.gallery_images("playground-", excluded=False)] == ["img-fav"]
    assert [img.id for img in repo.gallery_images("playground-", model="modelB.safetensors")] == [
        "img-excluded"
    ]


def test_gallery_images_before_keyset_cursor_matches_batches_convention(repo, conn):
    playground = repo.create_batch("playground-x", None, "{}", "hx", "sdxl_txt2img", 0)
    ids = ["img-0", "img-1", "img-2", "img-3"]
    for i, image_id in enumerate(ids):
        repo.insert_planned_images(
            [
                {
                    "id": image_id,
                    "batch_id": playground.id,
                    "seq": i + 1,
                    "character": "char01",
                    "style": "photorealistic",
                    "content_grade": "general",
                    "model": "modelA.safetensors",
                    "lora_json": "[]",
                    "prompt": "p",
                    "negative_prompt": "",
                    "vars_json": "{}",
                    "seed": i,
                    "cfg": 6.0,
                    "steps": 28,
                    "sampler": "dpmpp_2m",
                    "scheduler": "karras",
                    "width": 1024,
                    "height": 1536,
                    "file_key": f"{image_id}.png",
                    "sha256": f"{i}" * 64,
                }
            ]
        )
    stamps = [
        "2026-01-01T00:00:01.000000Z",
        "2026-01-01T00:00:02.000000Z",
        "2026-01-01T00:00:02.000000Z",
        "2026-01-01T00:00:03.000000Z",
    ]
    for image_id, stamp in zip(ids, stamps, strict=True):
        conn.execute("UPDATE images SET created_at = ? WHERE id = ?", (stamp, image_id))
    conn.commit()

    newest_first = repo.gallery_images("playground-")
    assert [img.id for img in newest_first] == ["img-3", "img-2", "img-1", "img-0"]

    cursor_row = newest_first[1]  # img-2: (t2, id2)
    older = repo.gallery_images("playground-", before=(cursor_row.created_at, cursor_row.id))
    assert [img.id for img in older] == ["img-1", "img-0"]


def test_gallery_models_scoped_to_playground_and_file_backed(repo, make_image, batch):
    playground = repo.create_batch("playground-x", None, "{}", "hx", "sdxl_txt2img", 0)
    make_image(
        status="generated",
        batch_id=playground.id,
        file_key="a.png",
        sha256="a" * 64,
        model="modelA.safetensors",
    )
    make_image(
        status="generated",
        batch_id=playground.id,
        file_key="b.png",
        sha256="b" * 64,
        model="modelB.safetensors",
    )
    make_image(status="generated", batch_id=playground.id, model="modelC.safetensors")  # no file
    make_image(
        status="generated",
        batch_id=batch.id,
        file_key="c.png",
        sha256="c" * 64,
        model="modelD.safetensors",
    )

    assert repo.gallery_models("playground-") == ["modelA.safetensors", "modelB.safetensors"]
