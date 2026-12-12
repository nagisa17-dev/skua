from __future__ import annotations

import pytest

from skua.train.captions import CAPTION_VAR_ORDER, TRIGGER, derive_caption, split_tags

STUDIO_VARS = {
    "character": "char01, blue eyes",
    "hair": "long black hair",
    "outfit": "white blouse and navy pleated skirt",
    "setting": "plain seamless studio backdrop",
    "pose": "standing, hands at sides, looking at camera",
    "lighting": "soft key light with gentle fill",
    "angle": "waist-up framing, eye level",
    "style": "photorealistic",
}
STUDIO_CAPTION = (
    "char01, 1girl, long black hair, blue eyes, "
    "white blouse and navy pleated skirt, plain seamless studio backdrop, "
    "standing, hands at sides, looking at camera, soft key light with gentle fill, "
    "photorealistic"
)

CLOSEUP_VARS = {
    "character": "char01, blue eyes",
    "hair": "long black hair",
    "outfit": "cream knit sweater",
    "setting": "softly blurred neutral background",
    "pose": "head and shoulders, looking at camera, subtle smile",
    "lighting": "warm window light from the side",
    "angle": "close-up portrait, eye level",
    "style": "photorealistic",
}
CLOSEUP_CAPTION = (
    "char01, 1girl, long black hair, blue eyes, cream knit sweater, "
    "softly blurred neutral background, head and shoulders, looking at camera, "
    "subtle smile, warm window light from the side, photorealistic"
)


def test_studio_caption_is_golden():
    assert derive_caption(STUDIO_VARS) == STUDIO_CAPTION


def test_closeup_caption_is_golden():
    assert derive_caption(CLOSEUP_VARS) == CLOSEUP_CAPTION


def test_trigger_is_always_first():
    caption = derive_caption(STUDIO_VARS)
    assert caption.split(", ")[0] == TRIGGER


def test_angle_and_style_are_not_captioned():
    """Spec §1.3 fixes the tag set to hair/eyes/outfit/setting/pose/lighting; `angle`
    is a generation axis only, and the style tag is appended once at the end."""
    assert "angle" not in CAPTION_VAR_ORDER
    assert "waist-up framing" not in derive_caption(STUDIO_VARS)
    assert derive_caption(STUDIO_VARS).count("photorealistic") == 1


def test_duplicate_tags_are_dropped_and_order_is_first_occurrence():
    caption = derive_caption(
        {
            "character": "char01, blue eyes",
            "hair": "long black hair",
            "outfit": "blue eyes, white dress",  # contrived duplicate
            "setting": "plain seamless studio backdrop",
        }
    )
    assert caption == (
        "char01, 1girl, long black hair, blue eyes, white dress, "
        "plain seamless studio backdrop, photorealistic"
    )


def test_missing_and_blank_variables_are_skipped():
    caption = derive_caption({"character": "char01, blue eyes", "outfit": "  ,, "})
    assert caption == "char01, 1girl, blue eyes, photorealistic"


def test_derivation_is_case_insensitive_when_deduplicating():
    caption = derive_caption({"character": "char01, Blue Eyes", "outfit": "blue eyes, red scarf"})
    assert caption == "char01, 1girl, Blue Eyes, red scarf, photorealistic"


def test_missing_character_still_emits_the_trigger():
    assert derive_caption({}) == "char01, 1girl, photorealistic"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("a, b", ["a", "b"]),
        ("  a ,, b  ", ["a", "b"]),
        ("", []),
        ("a,,,", ["a"]),
    ],
)
def test_split_tags(raw, expected):
    assert split_tags(raw) == expected
