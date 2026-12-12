"""Resolve a Playground request to exactly one `PlaygroundPreset`.

A preset is "this checkpoint plus every setting it wants", applied atomically — see
`config.PlaygroundPreset`'s docstring for why that matters.

This module also owns the *fallback* presets. Before presets existed, `spec_builder` chose
sampler/scheduler/cfg and the anime tag preset by substring-matching the checkpoint filename
("animagine" / "noobai"). That knowledge did not disappear: it moved here, as
`legacy_preset(model, style)`, which builds exactly the values the old branches produced.
So a config with no `[[playground.presets]]` tables behaves as the pre-preset code did, and
a request that names no preset takes the old path bit-for-bit. Presets are strictly additive;
the eps flow is untouched.
"""

from __future__ import annotations

from typing import Literal

from skua.config import PlaygroundConfig, PlaygroundPreset

Style = Literal["photo", "anime", "none"]

# --- The pre-preset family knowledge, verbatim, as data -----------------------------
# Each family's model-card-recommended settings are independent facts that happen to
# currently agree; they stay separate constants so one can move without dragging the other.

_DEFAULT_SAMPLER = ("dpmpp_2m", "karras", 6.0)
_ANIMAGINE_SAMPLER = ("euler_ancestral", "normal", 5.5)
_NOOBAI_SAMPLER = ("euler_ancestral", "normal", 5.5)

_STYLE_TAILS: dict[str, str] = {
    "photo": "photorealistic, detailed skin, 85mm, shallow depth of field",
    "anime": "anime illustration, cel shading, clean lineart, vibrant colors",
    "none": "",
}

_STYLE_NEGATIVES: dict[str, str] = {
    "photo": (
        "lowres, bad anatomy, bad hands, extra fingers, missing fingers, blurry, "
        "watermark, text, logo, cropped, deformed, ugly, duplicate, multiple girls, "
        "bad face, bad eyes"
    ),
    "anime": (
        "photorealistic, photo, 3d render, lowres, bad anatomy, bad hands, extra "
        "fingers, extra limbs, blurry, watermark, text, logo, deformed, multiple girls"
    ),
    "none": "lowres, bad anatomy, watermark, text",
}

_ANIMAGINE_ANIME_TAIL = "masterpiece, high score, great score, absurdres"
_ANIMAGINE_ANIME_NEGATIVE = (
    "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, "
    "fewer digits, cropped, worst quality, low quality, low score, bad score, "
    "average score, signature, watermark, username, blurry, multiple girls"
)

_NOOBAI_ANIME_TAIL = "masterpiece, best quality, newest, absurdres, safe"
_NOOBAI_ANIME_NEGATIVE = (
    "lowres, worst quality, low quality, old, early, bad anatomy, bad hands, "
    "missing fingers, extra digit, fewer digits, watermark, signature, username, "
    "text, blurry, multiple girls, photorealistic, 3d"
)


def is_animagine(model: str) -> bool:
    return "animagine" in model.lower()


def is_noobai(model: str) -> bool:
    return "noobai" in model.lower()


def legacy_preset(model: str, style: Style) -> PlaygroundPreset:
    """The preset a bare `model` name implies, reproducing the pre-preset behaviour."""
    if is_animagine(model):
        sampler, scheduler, cfg = _ANIMAGINE_SAMPLER
        tail = _ANIMAGINE_ANIME_TAIL if style == "anime" else _STYLE_TAILS[style]
        negative = _ANIMAGINE_ANIME_NEGATIVE if style == "anime" else _STYLE_NEGATIVES[style]
    elif is_noobai(model):
        sampler, scheduler, cfg = _NOOBAI_SAMPLER
        tail = _NOOBAI_ANIME_TAIL if style == "anime" else _STYLE_TAILS[style]
        negative = _NOOBAI_ANIME_NEGATIVE if style == "anime" else _STYLE_NEGATIVES[style]
    else:
        sampler, scheduler, cfg = _DEFAULT_SAMPLER
        tail = _STYLE_TAILS[style]
        negative = _STYLE_NEGATIVES[style]
    return PlaygroundPreset(
        id=f"model:{model}",
        label=model,
        model=model,
        workflow="sdxl_txt2img",
        prediction="eps",
        steps=28,
        cfg=cfg,
        sampler=sampler,
        scheduler=scheduler,
        rescale_multiplier=None,
        quality_tags=tail,
        negative=negative,
    )


_FALLBACK_STYLES: tuple[Style, ...] = ("photo", "anime", "none")

_STYLE_LABELS: dict[Style, str] = {"photo": "실사", "anime": "애니", "none": "무보정"}

_FAMILY_LABELS: dict[str, str] = {"animagine": "Animagine XL", "noobai": "NoobAI-XL"}
_DEFAULT_FAMILY_LABEL = "SDXL"


def _family_slug_and_label(model: str) -> tuple[str, str]:
    """A short id fragment and a human family name for one checkpoint filename.

    Recognised families get their own slug/label; anything else falls back to the generic
    "sdxl"/"SDXL" pair, matching `legacy_preset`'s own fallback assumption that an
    unrecognised checkpoint is an ordinary SDXL-family model. Two differently-named
    checkpoints in the same family (two "noobai" models, or two unrecognised ones) collide
    on this slug; `resolve_presets` disambiguates any collision so ids stay unique, but the
    common case (one checkpoint per family) gets the short, readable id.
    """
    if is_animagine(model):
        return "animagine", _FAMILY_LABELS["animagine"]
    if is_noobai(model):
        return "noobai", _FAMILY_LABELS["noobai"]
    return "sdxl", _DEFAULT_FAMILY_LABEL


def _fallback_presets_for_model(model: str) -> list[PlaygroundPreset]:
    """Every legacy (model, style) combination for one model, as its own selectable preset.

    The Playground UI used to offer a model `<select>` plus independent style radios, so a
    request could reach any (model, style) pair `legacy_preset` knows how to build. Once the
    style radios are gone in favour of a single preset dropdown (see `playground.js`), the
    only way to reach a style still has to be *some* dropdown entry -- so with no
    `[[playground.presets]]` configured, each model expands to one fallback preset per style
    instead of one flat preset per model.
    """
    slug, family_label = _family_slug_and_label(model)
    presets = []
    for style in _FALLBACK_STYLES:
        base = legacy_preset(model, style)
        presets.append(
            base.model_copy(
                update={
                    "id": f"{slug}-{style}",
                    "label": f"{family_label} · {_STYLE_LABELS[style]}",
                }
            )
        )
    return presets


def resolve_presets(config: PlaygroundConfig) -> list[PlaygroundPreset]:
    """Every preset the UI should offer: the configured ones, or one per (model, style)."""
    if config.presets:
        return list(config.presets)
    presets: list[PlaygroundPreset] = []
    seen_ids: set[str] = set()
    for model in config.models:
        for preset in _fallback_presets_for_model(model):
            preset_id = preset.id
            suffix = 2
            while preset_id in seen_ids:
                # A rare family-slug collision (two differently-named checkpoints that
                # both match "noobai", or two unrecognised ones both falling back to
                # "sdxl"): keep every id unique instead of silently shadowing an earlier
                # preset the dropdown already offered.
                preset_id = f"{preset.id}-{suffix}"
                suffix += 1
            seen_ids.add(preset_id)
            if preset_id != preset.id:
                preset = preset.model_copy(update={"id": preset_id})
            presets.append(preset)
    return presets


def find_preset(config: PlaygroundConfig, preset_id: str) -> PlaygroundPreset:
    """Look a preset up by id. Raises `KeyError` for an unknown id."""
    for preset in resolve_presets(config):
        if preset.id == preset_id:
            return preset
    raise KeyError(preset_id)
