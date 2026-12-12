"""Artist blender: 2-4 artist tags with individual weights, savable as named combos.

Weights render as A1111/ComfyUI attention syntax — `(by someone:1.2)` — and weight 1.0
renders bare, because `(tag:1.0)` and `tag` are identical to the encoder and the parentheses
are pure noise in a saved prompt you will read back later.

Combos persist to `<data_root>/playground/artist_combos.json` through
`skua.playground.store`; see that module's docstring for why this is a server-side file and
not `localStorage`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skua.config import Config
from skua.logging import get_logger
from skua.playground.store import playground_dir, read_json, write_json_atomic

log = get_logger(__name__)

MIN_WEIGHT = 0.5
MAX_WEIGHT = 1.5
MAX_ARTISTS = 4

# Matches a tag that is already in `(core:weight)` form -- typed by hand, or the output of
# an earlier call to `format_weighted` -- so a re-weight doesn't double-wrap it. `inner` may
# contain backslash-escaped parens (`\(`, `\)`) but no *unescaped* ones, so a multi-tag
# string like `"(a:1.2), (b:0.8)"` (which has an unescaped `)` then `(` in the middle) fails
# to match here and passes through unwrapped instead of being swallowed as one giant
# "weighted tag".
_WEIGHTED_FORM = re.compile(r"^\((?P<inner>(?:\\.|[^()])*):(?P<weight>[0-9.]+)\)$")


@dataclass(frozen=True)
class ArtistCombo:
    name: str
    artists: list[dict[str, Any]]  # [{"tag": str, "weight": float}, ...]


def _path(config: Config) -> Path:
    return playground_dir(config) / "artist_combos.json"


def _escape_for_weight_syntax(text: str) -> str:
    """Escape literal `\\`, `(`, `)`, `:` so they can't be mistaken for attention-weight
    syntax once `text` is wrapped in `(text:weight)`. Order matters: backslashes first, so
    the backslashes this inserts for `(`/`)`/`:` are not themselves re-escaped.
    """
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)").replace(":", "\\:")


def format_weighted(tag: str, weight: float) -> str:
    """`(tag:1.2)`, or a bare `tag` at weight 1.0.

    Literal `(`, `)`, `:` inside `tag` are escaped before wrapping, so a tag like
    `"chen (touhou)"` doesn't get its own parens confused with the weight syntax. If `tag`
    is already in `(core:w)` form (hand-typed, or a previous call's output), the outer
    wrapper is stripped and `core` is reused as-is -- it is already correctly escaped --
    rather than wrapped a second time.
    """
    cleaned = tag.strip()
    match = _WEIGHTED_FORM.match(cleaned)
    core = match.group("inner") if match else cleaned
    rounded = round(float(weight), 2)
    if rounded == 1.0:
        return core
    if not match:
        core = _escape_for_weight_syntax(core)
    text = f"{rounded:.2f}".rstrip("0").rstrip(".")
    return f"({core}:{text})"


def render_artists(artists: list[dict[str, Any]]) -> str:
    """Comma-joined weighted artist tags, ready to drop into the [C] block."""
    parts = [
        format_weighted(str(item.get("tag", "")), float(item.get("weight", 1.0)))
        for item in artists
        if str(item.get("tag", "")).strip()
    ]
    return ", ".join(parts)


def _coerce_artist(a: Any) -> dict[str, Any] | None:
    """One artist entry from a hand-editable JSON file -> `{"tag", "weight"}`, or `None`.

    Never raises: a missing/non-numeric `weight`, a non-dict entry, or a blank tag is a
    half-finished manual edit, not a reason to brick the whole combo file (matches
    `skua.playground.store`'s "reads never raise" contract).
    """
    if not isinstance(a, dict):
        log.warning("playground store: skipping non-dict artist entry", entry=a)
        return None
    tag = str(a.get("tag", "")).strip()
    if not tag:
        return None
    try:
        # `.get("weight")` (no default) is `Any | None` -- a missing key becomes `None`,
        # which `float()` rejects with TypeError just like a non-numeric value rejects with
        # ValueError. Both are legitimate "malformed entry" outcomes, caught below.
        weight = float(a.get("weight"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        log.warning("playground store: skipping artist entry with malformed weight", tag=tag)
        return None
    return {"tag": tag, "weight": weight}


def _coerce(raw: Any) -> list[ArtistCombo]:
    if not isinstance(raw, list):
        return []
    out: list[ArtistCombo] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name", "")).strip()
        artists = entry.get("artists")
        if not name or not isinstance(artists, list):
            continue
        cleaned = [c for a in artists if (c := _coerce_artist(a)) is not None]
        if cleaned:
            out.append(ArtistCombo(name=name, artists=cleaned))
    return out


def load_combos(config: Config) -> list[ArtistCombo]:
    return _coerce(read_json(_path(config), default=[]))


def _persist(config: Config, combos: list[ArtistCombo]) -> list[ArtistCombo]:
    write_json_atomic(_path(config), [{"name": c.name, "artists": c.artists} for c in combos])
    return combos


def save_combo(config: Config, name: str, artists: list[dict[str, Any]]) -> list[ArtistCombo]:
    """Upsert by name, preserving the existing position of an overwritten combo."""
    incoming = ArtistCombo(
        name=name.strip(),
        artists=[
            {"tag": str(a["tag"]).strip(), "weight": round(float(a["weight"]), 2)} for a in artists
        ],
    )
    combos = load_combos(config)
    for index, existing in enumerate(combos):
        if existing.name == incoming.name:
            combos[index] = incoming
            return _persist(config, combos)
    combos.append(incoming)
    return _persist(config, combos)


def delete_combo(config: Config, name: str) -> list[ArtistCombo]:
    """Remove a combo by name. Deleting an unknown name is a no-op, not an error."""
    combos = [c for c in load_combos(config) if c.name != name.strip()]
    return _persist(config, combos)
