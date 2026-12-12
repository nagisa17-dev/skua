"""Loader audit for Task 11's Codex directive: every LoRA candidate-sourcing query in
train/cli.py must filter `excluded`, not just the two the brief calls out by name
(--batches / --favorites). Exercises the three private loaders directly against a real
`Repo`, bypassing the ComfyUI/ [train]-extra plumbing `dataset build` needs end to end.
"""

from __future__ import annotations

from skua.runtime import Runtime
from skua.train.captions import CHARACTER
from skua.train.cli import _load_candidates, _load_favorite_candidates, _newest_image_with_status


def _rt(repo, conn) -> Runtime:
    # `_load_candidates`/`_load_favorite_candidates`/`_newest_image_with_status` only
    # ever touch `rt.repo` -- config/storage are unused by these three, so a stand-in
    # Runtime with those two fields is enough (Runtime is a plain frozen dataclass, no
    # validation on construction).
    return Runtime(config=None, conn=conn, repo=repo, storage=None)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- --batches


def test_load_candidates_drops_excluded_qc_auto_pass_rows(repo, conn, make_image, batch):
    kept = make_image(status="qc_auto_pass", file_key="a.png")
    dropped = make_image(status="qc_auto_pass", file_key="b.png")
    repo.set_excluded(dropped, True)

    rows, excluded_dropped = _load_candidates(_rt(repo, conn), [batch.id])

    assert [row.id for row in rows] == [kept]
    assert excluded_dropped == 1


def test_load_candidates_reports_zero_when_nothing_is_excluded(repo, conn, make_image, batch):
    make_image(status="qc_auto_pass", file_key="a.png")
    rows, excluded_dropped = _load_candidates(_rt(repo, conn), [batch.id])
    assert len(rows) == 1
    assert excluded_dropped == 0


# -------------------------------------------------------------------------- --favorites


def test_load_favorite_candidates_drops_excluded_favourites(repo, conn, make_image, batch):
    kept = make_image(status="qc_auto_pass", file_key="a.png")
    repo.set_favorite(kept, True)
    excluded_but_never_favourited = make_image(status="qc_auto_pass", file_key="b.png")
    repo.set_excluded(excluded_but_never_favourited, True)

    rows, _missing = _load_favorite_candidates(_rt(repo, conn), character="char01")

    assert [row.id for row in rows] == [kept]


def test_load_favorite_candidates_drops_a_legacy_row_with_both_flags_set(
    repo, conn, make_image, batch
):
    """Codex directive (a): a row can only carry favorite=1 AND excluded=1 through a
    write path Repo does not expose (e.g. a pre-0004/pre-invariant row edited directly).
    The resolution --favorites commits to is ✕ wins: such a row is dropped from sourcing
    exactly like any other excluded image, because `excluded=False` is one of the query's
    filters regardless of what `favorite` says."""
    legacy = make_image(status="qc_auto_pass", file_key="a.png")
    conn.execute("UPDATE images SET favorite = 1, excluded = 1 WHERE id = ?", (legacy,))
    conn.commit()

    rows, _missing = _load_favorite_candidates(_rt(repo, conn), character="char01")

    assert rows == []


# ---------------------------------------------------------------- reference resolution


def test_newest_image_with_status_skips_an_excluded_row(repo, conn, make_image, batch):
    """`_resolve_reference`'s identity anchor must not be pulled from an image a reviewer
    explicitly threw out, for the same reason it is dropped from the candidate pool."""
    older = make_image(
        status="qc_auto_pass",
        character=CHARACTER,
        file_key="older.png",
        created_at="2026-08-20T00:00:00Z",
    )
    newer = make_image(
        status="qc_auto_pass",
        character=CHARACTER,
        file_key="newer.png",
        created_at="2026-08-21T00:00:00Z",
    )
    repo.set_excluded(newer, True)

    picked = _newest_image_with_status(_rt(repo, conn), {"qc_auto_pass"})

    assert picked is not None
    assert picked.id == older


def test_newest_image_with_status_returns_none_when_every_candidate_is_excluded(
    repo, conn, make_image, batch
):
    only = make_image(status="qc_auto_pass", character=CHARACTER, file_key="a.png")
    repo.set_excluded(only, True)

    assert _newest_image_with_status(_rt(repo, conn), {"qc_auto_pass"}) is None
