from __future__ import annotations

import pytest

from skua.errors import StorageError
from skua.storage.paths import (
    batch_last6,
    character_slug,
    date_parts,
    exported_key,
    generated_key,
    image_filename,
    qc_pass_key,
    rejected_key,
    thumb_key,
    validate_key,
)

CREATED = "2026-08-24T01:02:03.456789Z"
BATCH = "01J8XQ7Z9K2M3N4P5Q6R7S8T9V"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("char01", "char01"),
        ("Char01", "char01"),
        ("char 01", "char-01"),
        ("char__01", "char-01"),
        ("  char01  ", "char01"),
        ("char01!!", "char01"),
        ("char01, blue eyes", "char01-blue-eyes"),
        ("Café Noir", "cafe-noir"),
        ("Ångström", "angstrom"),
        ("한글이름", "unnamed"),
        ("한글 char01", "char01"),
        ("", "unnamed"),
        ("---", "unnamed"),
        ("a" * 40, "a" * 24),
        ("aaaaaaaaaaaaaaaaaaaaaaa-bbbb", "aaaaaaaaaaaaaaaaaaaaaaa"),
    ],
)
def test_character_slug_golden(raw, expected):
    assert character_slug(raw) == expected


def test_character_slug_is_always_key_safe():
    for raw in ("../../etc/passwd", "a/b", "a\\b", "%20", "日本語 name"):
        slug = character_slug(raw)
        assert slug == validate_key(slug)
        assert "/" not in slug and "\\" not in slug and ".." not in slug


def test_batch_last6():
    assert batch_last6(BATCH) == "7s8t9v"
    assert batch_last6("abc") == "abc"


def test_date_parts():
    assert date_parts(CREATED) == ("2026", "08", "20260824")
    assert date_parts("2026-08-24T01:02:03+00:00") == ("2026", "08", "20260824")


def test_date_parts_rejects_garbage():
    for bad in ("", "not-a-date", "20260824"):
        with pytest.raises(StorageError):
            date_parts(bad)


def test_image_filename_golden():
    assert (
        image_filename("char01", CREATED, BATCH, 7, 1234571)
        == "char01_20260824_7s8t9v_0007_1234571.png"
    )
    assert (
        image_filename("char01", CREATED, BATCH, 7, 1234571, ext="webp")
        == "char01_20260824_7s8t9v_0007_1234571.webp"
    )
    assert (
        image_filename("Café Noir", CREATED, BATCH, 1234, 42)
        == "cafe-noir_20260824_7s8t9v_1234_42.png"
    )


def test_image_filename_rejects_bad_seq():
    with pytest.raises(StorageError):
        image_filename("char01", CREATED, BATCH, 0, 1)
    with pytest.raises(StorageError):
        image_filename("char01", CREATED, BATCH, -1, 1)


def test_key_builders_golden():
    name = "char01_20260824_7s8t9v_0007_1234571.png"
    assert generated_key(CREATED, BATCH, name) == f"generated/2026/08/{BATCH}/{name}"
    assert qc_pass_key(CREATED, "char01", name) == f"qc_pass/2026/08/char01/{name}"
    assert rejected_key(CREATED, BATCH, name) == f"rejected/2026/08/{BATCH}/{name}"
    assert exported_key(CREATED, "Café Noir", name) == f"exported/2026/08/cafe-noir/{name}"
    assert thumb_key("01ABC") == ".cache/thumbs/01ABC_512.webp"
    assert thumb_key("01ABC", 256) == ".cache/thumbs/01ABC_256.webp"


@pytest.mark.parametrize(
    "bad",
    [
        "/absolute/x.png",
        "../escape.png",
        "generated/../../etc/passwd",
        "generated\\win.png",
        "",
        "   ",
        "generated//double.png",
        "./relative.png",
        "generated/x.png/",
    ],
)
def test_validate_key_rejects_traversal_and_junk(bad):
    with pytest.raises(StorageError):
        validate_key(bad)


def test_validate_key_accepts_conventional_keys():
    for good in (
        "generated/2026/08/B/a.png",
        ".cache/thumbs/01ABC_512.webp",
        "a.png",
        "a/b/c/d_e-f.1.png",
    ):
        assert validate_key(good) == good
