"""The image state machine. This table is the single source of truth; the SQL CHECK
constraint on `images.status` is only a backstop."""

from __future__ import annotations

from enum import StrEnum


class ImageStatus(StrEnum):
    PLANNED = "planned"
    GENERATING = "generating"
    GENERATED = "generated"
    GEN_FAILED = "gen_failed"
    QC_AUTO_PASS = "qc_auto_pass"
    QC_AUTO_FAIL = "qc_auto_fail"
    QC_PASS = "qc_pass"
    QC_FIX = "qc_fix"
    QC_REJECT = "qc_reject"
    EXPORTED = "exported"
    PUBLISHED = "published"
    CANCELLED = "cancelled"


_AUTO = frozenset({ImageStatus.QC_AUTO_PASS, ImageStatus.QC_AUTO_FAIL})
_VERDICTS = frozenset({ImageStatus.QC_PASS, ImageStatus.QC_FIX, ImageStatus.QC_REJECT})

TRANSITIONS: dict[ImageStatus, frozenset[ImageStatus]] = {
    # generate.runner
    ImageStatus.PLANNED: frozenset({ImageStatus.GENERATING, ImageStatus.CANCELLED}),
    ImageStatus.GENERATING: frozenset(
        {ImageStatus.GENERATED, ImageStatus.GEN_FAILED, ImageStatus.PLANNED, ImageStatus.CANCELLED}
    ),  # -> planned is the doctor's expired-lease reclaim
    ImageStatus.GEN_FAILED: frozenset({ImageStatus.GENERATING}),
    # generate.cancel — user-initiated, cooperative cancellation. Terminal: unlike
    # gen_failed (retried by run_batch) a cancelled row never resumes on its own; a
    # fresh generation would need a new row (planning/matrix concern, not this one).
    ImageStatus.CANCELLED: frozenset(),
    # qc.engine — re-runnable while no human verdict exists yet
    ImageStatus.GENERATED: _AUTO | frozenset({ImageStatus.PLANNED}),
    # -> planned (GENERATED) mirrors GENERATING -> PLANNED: doctor's reclaim path for a
    # `generated` row whose file has gone missing on disk (`--repair`), so it gets
    # regenerated instead of sitting on a dangling file_key forever.
    ImageStatus.QC_AUTO_PASS: _AUTO | _VERDICTS,
    ImageStatus.QC_AUTO_FAIL: _AUTO | _VERDICTS,
    # review.app — verdict, and undo back to the auto state it came from
    ImageStatus.QC_PASS: _AUTO | frozenset({ImageStatus.EXPORTED}),
    ImageStatus.QC_FIX: _AUTO,
    ImageStatus.QC_REJECT: _AUTO,
    # export.exporter
    ImageStatus.EXPORTED: frozenset({ImageStatus.PUBLISHED}),
    ImageStatus.PUBLISHED: frozenset(),
}

TERMINAL: frozenset[ImageStatus] = frozenset(
    {ImageStatus.QC_FIX, ImageStatus.QC_REJECT, ImageStatus.PUBLISHED, ImageStatus.CANCELLED}
)


def is_legal(frm: ImageStatus | str, to: ImageStatus | str) -> bool:
    """True when `frm -> to` is in the transition table."""
    return ImageStatus(to) in TRANSITIONS[ImageStatus(frm)]
