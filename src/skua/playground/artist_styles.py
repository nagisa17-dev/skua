"""Load the artist-style registry: which chip maps to which prompt tag, and — for a
trained artist — which LoRA file and default strength.

Two layers, same shape as `skua.playground.tag_data`: `src/skua/playground/artist_styles.yaml`
ships with the code and is upgraded by `git pull`; `<data_root>/playground/artist_styles.yaml`
belongs to the user and is never written by the code. Entries are keyed by `id`; the shipped
list comes first and a user id that collides with a shipped one is dropped (first occurrence
wins) rather than silently overriding it — same "never silently corrected" rule tags.yaml
uses for its per-category tag lists, just applied to whole records here since a record (not
a bare string) is the unit an artist entry is made of.

A malformed entry (missing id/label/prompt_tag, a non-string field, an out-of-range
`default_strength`) is skipped with a warning rather than raising: one bad line in a
hand-edited YAML file should cost you that one artist, not the whole registry (matches
`tag_data`'s "a half-finished manual edit shouldn't brick the palette" contract).

Boot-time validation (조용한 실패 금지 규칙): a registered `lora_name` must actually exist
under `config.train.comfy_loras_dir`. When it doesn't -- wrong machine, not-yet-published
LoRA, typo -- the entry degrades to prompt-tag-only (its `lora_name`/`default_strength`
become `None`) rather than either crashing the Playground or silently pretending the LoRA
loaded; `load_registry` logs a warning naming the exact missing file every time it degrades
one, so this is loud, not a silent failure downgraded to "eventually a bad-file 400 twenty
minutes into a batch" (mirrors `playground.preflight.detail_preflight`'s reasoning).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from skua.config import Config
from skua.logging import get_logger
from skua.playground.store import playground_dir

log = get_logger(__name__)

SHIPPED_ARTIST_STYLES_PATH = Path(__file__).resolve().parent / "artist_styles.yaml"


@dataclass(frozen=True)
class ArtistStyle:
    id: str
    label: str
    prompt_tag: str
    lora_name: str | None = None
    default_strength: float | None = None


def user_artist_styles_path(config: Config) -> Path:
    return playground_dir(config) / "artist_styles.yaml"


def _read_yaml_entries(path: Path) -> list[dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    try:
        raw = yaml.safe_load(text) or {}
    except yaml.YAMLError:
        log.warning("playground artist styles: ignoring malformed yaml", path=str(path))
        return []
    if not isinstance(raw, dict):
        log.warning("playground artist styles: top-level yaml is not a mapping", path=str(path))
        return []
    artists = raw.get("artists") or []
    if not isinstance(artists, list):
        log.warning("playground artist styles: `artists` is not a list", path=str(path))
        return []
    return [a for a in artists if isinstance(a, dict)]


def _coerce_entry(raw: dict[str, Any], *, source: Path) -> ArtistStyle | None:
    entry_id = str(raw.get("id", "")).strip()
    label = str(raw.get("label", "")).strip()
    prompt_tag = str(raw.get("prompt_tag", "")).strip()
    if not entry_id or not label or not prompt_tag:
        log.warning(
            "playground artist styles: skipping entry missing id/label/prompt_tag",
            path=str(source),
            entry=raw,
        )
        return None

    lora_name_raw = raw.get("lora_name")
    lora_name = str(lora_name_raw).strip() if lora_name_raw else None
    if lora_name_raw and not lora_name:
        log.warning(
            "playground artist styles: skipping entry with blank lora_name",
            path=str(source),
            id=entry_id,
        )
        return None

    default_strength_raw = raw.get("default_strength")
    default_strength: float | None = None
    if default_strength_raw is not None:
        try:
            default_strength = float(default_strength_raw)
        except (TypeError, ValueError):
            log.warning(
                "playground artist styles: skipping entry with non-numeric default_strength",
                path=str(source),
                id=entry_id,
            )
            return None
        if not (0.0 <= default_strength <= 1.0):
            log.warning(
                "playground artist styles: skipping entry with out-of-range default_strength",
                path=str(source),
                id=entry_id,
                default_strength=default_strength,
            )
            return None

    return ArtistStyle(
        id=entry_id,
        label=label,
        prompt_tag=prompt_tag,
        lora_name=lora_name,
        default_strength=default_strength,
    )


def _merge(config: Config) -> list[ArtistStyle]:
    """Shipped entries in file order, then any id only the user declares. A user id that
    collides with a shipped one is dropped -- first occurrence wins, same as tag_data's
    per-category tag dedup.
    """
    merged: dict[str, ArtistStyle] = {}
    order: list[str] = []
    for source in (SHIPPED_ARTIST_STYLES_PATH, user_artist_styles_path(config)):
        for raw in _read_yaml_entries(source):
            style = _coerce_entry(raw, source=source)
            if style is None:
                continue
            if style.id in merged:
                if source != SHIPPED_ARTIST_STYLES_PATH:
                    log.warning(
                        "playground artist styles: ignoring user entry that collides with"
                        " a shipped id",
                        path=str(source),
                        id=style.id,
                    )
                continue
            merged[style.id] = style
            order.append(style.id)
    return [merged[i] for i in order]


def _degrade_if_lora_missing(config: Config, style: ArtistStyle) -> ArtistStyle:
    if style.lora_name is None:
        return style
    lora_path = Path(config.train.comfy_loras_dir) / style.lora_name
    if lora_path.is_file():
        return style
    log.warning(
        "playground artist styles: registered lora_name not found, degrading to prompt-tag-only",
        id=style.id,
        lora_name=style.lora_name,
        comfy_loras_dir=str(config.train.comfy_loras_dir),
    )
    return ArtistStyle(
        id=style.id,
        label=style.label,
        prompt_tag=style.prompt_tag,
        lora_name=None,
        default_strength=None,
    )


def load_registry(config: Config) -> list[ArtistStyle]:
    """Shipped + user artist-style entries, each individually degraded to
    prompt-tag-only if its `lora_name` isn't actually installed under
    `config.train.comfy_loras_dir`.
    """
    return [_degrade_if_lora_missing(config, style) for style in _merge(config)]


def find_style(config: Config, style_id: str) -> ArtistStyle | None:
    for style in load_registry(config):
        if style.id == style_id:
            return style
    return None
