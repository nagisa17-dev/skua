"""Load the tag palette: a shipped default merged with the user's own file.

Two layers, on purpose. `src/skua/playground/tags.yaml` ships with the code and is upgraded
by `git pull`; `<data_root>/playground/tags.yaml` belongs to the user and is never written
by the code. Within a category the shipped tags come first, the user's are appended, and
duplicates are dropped with the first occurrence winning — so an upgrade can add tags and can
never remove one the user added, and the user can never be silently "corrected".

A malformed user file is ignored with a warning rather than raising: a half-finished manual
edit should cost you your new tags until you fix the YAML, not the whole Playground.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from skua.config import Config
from skua.logging import get_logger
from skua.playground.store import playground_dir, read_json, write_json_atomic

log = get_logger(__name__)

SHIPPED_TAGS_PATH = Path(__file__).resolve().parent / "tags.yaml"
_MAX_FAVORITES = 200


@dataclass(frozen=True)
class TagCategory:
    id: str
    label: str  # Korean; shown as the palette section heading
    tags: list[str]


def user_tags_path(config: Config) -> Path:
    return playground_dir(config) / "tags.yaml"


def _favorites_path(config: Config) -> Path:
    return playground_dir(config) / "tag_favorites.json"


def _read_yaml_categories(path: Path) -> list[dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    try:
        raw = yaml.safe_load(text) or {}
    except yaml.YAMLError:
        log.warning("playground tags: ignoring malformed yaml", path=str(path))
        return []
    if not isinstance(raw, dict):
        log.warning("playground tags: top-level yaml is not a mapping", path=str(path))
        return []
    categories = raw.get("categories") or []
    if not isinstance(categories, list):
        log.warning("playground tags: `categories` is not a list", path=str(path))
        return []
    return [c for c in categories if isinstance(c, dict) and c.get("id")]


def _clean_tags(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, str):
            continue
        tag = value.strip()
        if tag and tag not in seen:
            seen.add(tag)
            out.append(tag)
    return out


def load_categories(config: Config) -> list[TagCategory]:
    """Shipped categories in file order, then any category only the user declares."""
    merged: dict[str, TagCategory] = {}
    order: list[str] = []
    for source in (SHIPPED_TAGS_PATH, user_tags_path(config)):
        for raw in _read_yaml_categories(source):
            cid = str(raw["id"])
            tags = _clean_tags(raw.get("tags"))
            existing = merged.get(cid)
            if existing is None:
                order.append(cid)
                merged[cid] = TagCategory(id=cid, label=str(raw.get("label") or cid), tags=tags)
            else:
                combined = _clean_tags([*existing.tags, *tags])
                merged[cid] = TagCategory(id=cid, label=existing.label, tags=combined)
    return [merged[cid] for cid in order]


def load_favorites(config: Config) -> list[str]:
    return _clean_tags(read_json(_favorites_path(config), default=[]))


def save_favorites(config: Config, tags: list[str]) -> list[str]:
    """Persist a de-duplicated, blank-stripped favourites list and return it."""
    cleaned = _clean_tags(tags)[:_MAX_FAVORITES]
    write_json_atomic(_favorites_path(config), cleaned)
    return cleaned
