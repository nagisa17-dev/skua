from __future__ import annotations

import hashlib
import math

import pytest

from skua.errors import SkuaError
from skua.train.curate import Candidate, select_dataset

REFERENCE = (1.0, 0.0)

_UNSET = object()


def _auto_phash(image_id: str) -> str:
    """A stable, valid 64-bit hex pHash derived from `image_id` - distinct per id and
    never a near-duplicate of another `_auto_phash` output at the near_dup_max
    thresholds these tests use, so tests that aren't *about* pHash behaviour don't
    accidentally trip the "missing pHash" exclusion added for I3."""
    return hashlib.sha256(image_id.encode()).hexdigest()[:16]


def make(image_id: str, similarity: float, phash: str | None = _UNSET) -> Candidate:  # type: ignore[assignment]
    """A candidate whose cosine against REFERENCE is exactly `similarity`. `phash`
    defaults to a stable auto-derived hash (see `_auto_phash`) rather than `None`, so
    callers only need to pass an explicit `phash=` when the test is about pHash
    behaviour itself (near-dup or missing/malformed hash)."""
    angle = math.acos(max(-1.0, min(1.0, similarity)))
    resolved_phash = _auto_phash(image_id) if phash is _UNSET else phash
    return Candidate(
        image_id=image_id,
        file_key=f"generated/{image_id}.png",
        seed=1,
        prompt="char01, 1girl",
        variables={"character": "char01, blue eyes"},
        phash=resolved_phash,
        embedding=(math.cos(angle), math.sin(angle)),
    )


def hexhash(value: int) -> str:
    return f"{value:016x}"


def test_selects_in_descending_similarity_order():
    candidates = [make("b", 0.70), make("a", 0.90), make("c", 0.80)]
    report = select_dataset(candidates, REFERENCE, identity_min=0.0, near_dup_max=1.01, count=3)
    assert [s.candidate.image_id for s in report.selected] == ["a", "c", "b"]
    assert report.selected[0].similarity == pytest.approx(0.90)


def test_ties_break_on_image_id_ascending():
    candidates = [make("z", 0.80), make("a", 0.80), make("m", 0.80)]
    report = select_dataset(candidates, REFERENCE, identity_min=0.0, near_dup_max=1.01, count=3)
    assert [s.candidate.image_id for s in report.selected] == ["a", "m", "z"]


def test_identity_min_cut():
    candidates = [make("a", 0.90), make("b", 0.59), make("c", 0.61)]
    report = select_dataset(candidates, REFERENCE, identity_min=0.60, near_dup_max=1.01, count=10)
    assert [s.candidate.image_id for s in report.selected] == ["a", "c"]
    assert [(r.candidate.image_id, r.reason) for r in report.rejected] == [("b", "identity_min")]


def test_near_duplicates_are_excluded_against_already_selected_images():
    # 0x0 vs 0x1 differ in 1 bit -> similarity 63/64 = 0.984 >= 0.92 -> near-dup.
    # 0xffff... differs in 64 bits -> similarity 0.0 -> kept.
    candidates = [
        make("a", 0.90, hexhash(0x0)),
        make("b", 0.85, hexhash(0x1)),
        make("c", 0.80, hexhash(0xFFFFFFFFFFFFFFFF)),
    ]
    report = select_dataset(candidates, REFERENCE, identity_min=0.0, near_dup_max=0.92, count=10)
    assert [s.candidate.image_id for s in report.selected] == ["a", "c"]
    rejected = report.rejected[0]
    assert (rejected.candidate.image_id, rejected.reason) == ("b", "near_dup")
    assert "a" in rejected.detail


def test_near_dup_compares_against_every_selected_image_not_just_the_last():
    candidates = [
        make("a", 0.90, hexhash(0x0)),
        make("b", 0.85, hexhash(0xFFFFFFFFFFFFFFFF)),
        make("c", 0.80, hexhash(0x1)),  # duplicate of "a", two steps back
    ]
    report = select_dataset(candidates, REFERENCE, identity_min=0.0, near_dup_max=0.92, count=10)
    assert [s.candidate.image_id for s in report.selected] == ["a", "b"]
    assert report.rejected[0].candidate.image_id == "c"


def test_count_stops_the_walk_and_leaves_the_remainder_unvisited():
    candidates = [make(chr(ord("a") + i), 0.9 - i / 100) for i in range(10)]
    report = select_dataset(candidates, REFERENCE, identity_min=0.0, near_dup_max=1.01, count=3)
    assert len(report.selected) == 3
    assert report.rejected == ()  # not visited is not the same as rejected
    assert report.shortfall == 0


def test_shortfall_is_reported_when_the_pool_is_too_small():
    report = select_dataset(
        [make("a", 0.90)], REFERENCE, identity_min=0.0, near_dup_max=1.01, count=110
    )
    assert report.shortfall == 109


def test_mean_similarity_of_the_selection():
    report = select_dataset(
        [make("a", 0.90), make("b", 0.70)],
        REFERENCE,
        identity_min=0.0,
        near_dup_max=1.01,
        count=10,
    )
    assert report.mean_similarity == pytest.approx(0.80)


def test_empty_pool_is_an_empty_report_not_an_error():
    report = select_dataset([], REFERENCE, identity_min=0.6, near_dup_max=0.92, count=110)
    assert report.selected == () and report.rejected == ()
    assert report.mean_similarity == 0.0
    assert report.shortfall == 110


def test_count_must_be_positive():
    with pytest.raises(ValueError, match="count"):
        select_dataset([], REFERENCE, identity_min=0.6, near_dup_max=0.92, count=0)


# ---------------------------------------------------------------- I3: missing/malformed pHash


def test_a_candidate_without_a_phash_is_excluded_not_kept():
    """A missing pHash used to be kept with the near-dup check skipped; I3 makes it an
    exclusion instead - a curated set must never include an image no near-dup check
    ever ran against."""
    candidates = [
        make("a", 0.90, None),
        make("b", 0.85, hexhash(0x1)),
        make("c", 0.80, hexhash(0x2)),
        make("d", 0.75, hexhash(0x3)),
        make("e", 0.70, hexhash(0x4)),
    ]
    # 1/5 = 20%, at (not over) the threshold - excluded and warned, not a hard error.
    report = select_dataset(candidates, REFERENCE, identity_min=0.0, near_dup_max=1.01, count=10)
    assert "a" not in [s.candidate.image_id for s in report.selected]
    assert ("a", "no_phash") in [(r.candidate.image_id, r.reason) for r in report.rejected]
    assert [s.candidate.image_id for s in report.selected] == ["b", "c", "d", "e"]


def test_a_malformed_phash_is_excluded_not_kept():
    candidates = [
        make("a", 0.90, "zzzz"),
        make("b", 0.80, hexhash(0x1)),
        make("c", 0.75, hexhash(0x2)),
        make("d", 0.70, hexhash(0x3)),
        make("e", 0.65, hexhash(0x4)),
    ]
    report = select_dataset(candidates, REFERENCE, identity_min=0.0, near_dup_max=1.01, count=10)
    assert [s.candidate.image_id for s in report.selected] == ["b", "c", "d", "e"]
    assert ("a", "no_phash") in [(r.candidate.image_id, r.reason) for r in report.rejected]


def test_more_than_20_percent_missing_phashes_raises():
    candidates = [make("a", 0.9, None), make("b", 0.8, None), make("c", 0.7, hexhash(0x1))]
    # 2/3 ~= 66.7% > 20%.
    with pytest.raises(SkuaError, match="pHash"):
        select_dataset(candidates, REFERENCE, identity_min=0.0, near_dup_max=0.92, count=10)


def test_exactly_20_percent_missing_phashes_does_not_raise():
    candidates = [make(str(i), 0.9 - i / 100, None if i == 0 else hexhash(i)) for i in range(5)]
    # 1/5 == 20% exactly: the threshold is "> 20%", not ">= 20%".
    report = select_dataset(candidates, REFERENCE, identity_min=0.0, near_dup_max=1.01, count=10)
    assert "0" not in [s.candidate.image_id for s in report.selected]
    assert len(report.selected) == 4


def test_missing_phash_count_is_over_the_whole_pool_not_just_the_walked_prefix():
    """The 20% gate looks at the entire candidate pool passed in, not just the
    candidates the walk actually visits before `count` is reached."""
    candidates = [make(str(i), 0.9 - i / 100, None) for i in range(3)] + [
        make(str(i), 0.5 - i / 100, hexhash(i)) for i in range(3, 10)
    ]
    # 3/10 = 30% > 20%, even though `count=1` would only ever walk the first candidate.
    with pytest.raises(SkuaError, match="pHash"):
        select_dataset(candidates, REFERENCE, identity_min=0.0, near_dup_max=0.92, count=1)
