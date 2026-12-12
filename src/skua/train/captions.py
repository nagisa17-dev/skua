"""Prompt-to-caption derivation for the training set (spec §1.3, decision §0 row 4).

Because the data is synthetic and this pipeline generated it, the "correct" caption is
already known - the generation `vars` are the ground truth. That is why there is no WD14
tagger anywhere: reversing our own prompt is exact, free and deterministic, and a tagger
would only add noise plus a large model dependency.

Pure: no I/O, no config, no ML imports. That keeps it callable from `export_dataset` and
from the tests without any part of the `[train]` extra, and makes the golden strings in
`tests/unit/test_train_captions.py` a real contract rather than a snapshot of a side effect.

Note the caption is *exported but not consumed by training* under this plan's caption
decision: diffusers 0.40.0 only reads per-image captions through `--dataset_name` +
`--caption_column`, never as `.txt` sidecars next to `--instance_data_dir`, and enabling
that path would keep both SDXL text encoders resident for the whole MPS run. The captions
are written anyway (spec §1.3) so switching later is a trainer-only change.
"""

from __future__ import annotations

from collections.abc import Mapping

TRIGGER = "char01"
# The `variables.character` value every dataset/eval spec uses. Its storage slug is
# "char01-blue-eyes" (see `skua.storage.paths.character_slug`), which is what the existing
# qc_pass/exported trees on disk already use.
CHARACTER = "char01, blue eyes"
# spec §0 row 8 - the single prompt every training image is trained against.
INSTANCE_PROMPT = "char01, 1girl, long black hair, blue eyes"
# Emitted right after the trigger, before anything derived from vars.
BASE_TAGS: tuple[str, ...] = ("1girl",)
STYLE_TAG = "photorealistic"
# spec §1.3's tag set, in caption order. `character` carries the eye colour (and the
# trigger, which is stripped because it is emitted first); `hair` precedes it so hair
# comes before eye colour in the emitted caption ("... long black hair, blue eyes, ...").
# `angle` is deliberately absent: framing is a generation axis, not an identity
# attribute, and baking it into captions under an instance-prompt-only training run
# would teach nothing.
CAPTION_VAR_ORDER: tuple[str, ...] = (
    "hair",
    "character",
    "outfit",
    "setting",
    "pose",
    "lighting",
)


def split_tags(value: str) -> list[str]:
    """Split a comma-separated variable value into non-empty, stripped tags."""
    return [tag for tag in (part.strip() for part in value.split(",")) if tag]


def derive_caption(variables: Mapping[str, str]) -> str:
    """`char01, 1girl, <hair>, <eyes>, <outfit>, <setting>, <pose>, <lighting>, photorealistic`.

    The trigger is always token 0 (spec §1.3). Tags are de-duplicated case-insensitively,
    keeping the first occurrence's original casing, so a variable that happens to repeat a
    canonical tag cannot dilute it. Missing or blank variables are simply skipped - a spec
    is free not to declare `lighting`.
    """
    tags: list[str] = [TRIGGER, *BASE_TAGS]
    seen = {tag.casefold() for tag in tags}

    for name in CAPTION_VAR_ORDER:
        for tag in split_tags(str(variables.get(name, ""))):
            folded = tag.casefold()
            if folded in seen or folded == STYLE_TAG.casefold():
                continue
            seen.add(folded)
            tags.append(tag)

    if STYLE_TAG.casefold() not in seen:
        tags.append(STYLE_TAG)
    return ", ".join(tags)
