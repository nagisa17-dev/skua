from __future__ import annotations

import itertools

from skua.db.states import TERMINAL, TRANSITIONS, ImageStatus, is_legal

S = ImageStatus


def test_every_status_has_an_entry():
    assert set(TRANSITIONS) == set(ImageStatus)


def test_forward_path_is_legal():
    path = [
        S.PLANNED,
        S.GENERATING,
        S.GENERATED,
        S.QC_AUTO_PASS,
        S.QC_PASS,
        S.EXPORTED,
        S.PUBLISHED,
    ]
    for frm, to in itertools.pairwise(path):
        assert is_legal(frm, to), f"{frm} -> {to} should be legal"


def test_generation_failure_and_retry():
    assert is_legal(S.GENERATING, S.GEN_FAILED)
    assert is_legal(S.GEN_FAILED, S.GENERATING)
    assert not is_legal(S.GEN_FAILED, S.GENERATED)


def test_doctor_reclaims_expired_generating():
    assert is_legal(S.GENERATING, S.PLANNED)
    assert not is_legal(S.PLANNED, S.GENERATED)


def test_doctor_reclaims_generated_with_missing_file():
    assert is_legal(S.GENERATED, S.PLANNED)


def test_qc_auto_can_rerun_in_place():
    for frm in (S.GENERATED, S.QC_AUTO_PASS, S.QC_AUTO_FAIL):
        assert is_legal(frm, S.QC_AUTO_PASS)
        assert is_legal(frm, S.QC_AUTO_FAIL)


def test_review_verdicts_from_both_auto_states():
    for frm in (S.QC_AUTO_PASS, S.QC_AUTO_FAIL):
        for to in (S.QC_PASS, S.QC_FIX, S.QC_REJECT):
            assert is_legal(frm, to)


def test_review_undo_returns_to_auto_states():
    for frm in (S.QC_PASS, S.QC_FIX, S.QC_REJECT):
        assert is_legal(frm, S.QC_AUTO_PASS)
        assert is_legal(frm, S.QC_AUTO_FAIL)


def test_undo_is_impossible_after_export():
    assert TRANSITIONS[S.EXPORTED] == frozenset({S.PUBLISHED})
    assert TRANSITIONS[S.PUBLISHED] == frozenset()
    assert not is_legal(S.EXPORTED, S.QC_PASS)


def test_qc_fix_and_reject_are_terminal_for_forward_progress():
    assert frozenset({S.QC_FIX, S.QC_REJECT, S.PUBLISHED, S.CANCELLED}) == TERMINAL
    assert not is_legal(S.QC_FIX, S.GENERATING)
    assert not is_legal(S.QC_REJECT, S.QC_PASS)


def test_no_transition_skips_qc():
    assert not is_legal(S.GENERATED, S.QC_PASS)
    assert not is_legal(S.GENERATED, S.EXPORTED)
    assert not is_legal(S.QC_AUTO_PASS, S.EXPORTED)


def test_is_legal_accepts_plain_strings():
    assert is_legal("planned", "generating")
    assert not is_legal("planned", "exported")


def test_cancel_reachable_from_planned_and_generating():
    assert is_legal(S.PLANNED, S.CANCELLED)
    assert is_legal(S.GENERATING, S.CANCELLED)


def test_cancelled_has_no_exits():
    assert TRANSITIONS[S.CANCELLED] == frozenset()
    assert not is_legal(S.CANCELLED, S.PLANNED)
    assert not is_legal(S.CANCELLED, S.GENERATING)


def test_cancelled_is_terminal():
    assert S.CANCELLED in TERMINAL


def test_generated_and_gen_failed_cannot_be_cancelled():
    """Cancellation only targets rows that haven't produced a result yet -- once an
    image is `generated` (or in the retryable `gen_failed` state) cancelling it is
    not in the transition table; those are settled outcomes, not cancellable ones."""
    assert not is_legal(S.GENERATED, S.CANCELLED)
    assert not is_legal(S.GEN_FAILED, S.CANCELLED)
