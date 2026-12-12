"""Saved combos: a whole `/api/generate` body under a name and a memo.

Deliberately schema-free about `body`. A combo is "the exact request that produced
something I liked", and pinning its shape here would mean every new `GenerateBody` field
silently invalidates every combo saved before it. `GenerateBody` validates on the way back
in; a combo whose body no longer validates surfaces as a normal 422 when the user replays
it, which is honest, rather than as a combo that vanished from the list.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skua.config import Config
from skua.playground.store import playground_dir, read_json, write_json_atomic
from skua.runtime import utc_now_iso


@dataclass(frozen=True)
class SavedCombo:
    name: str
    memo: str
    body: dict[str, Any]
    saved_at: str


def _path(config: Config) -> Path:
    return playground_dir(config) / "saved_combos.json"


def _coerce(raw: Any) -> list[SavedCombo]:
    if not isinstance(raw, list):
        return []
    out: list[SavedCombo] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name", "")).strip()
        body = entry.get("body")
        if not name or not isinstance(body, dict):
            continue
        out.append(
            SavedCombo(
                name=name,
                memo=str(entry.get("memo", "")),
                body=body,
                saved_at=str(entry.get("saved_at", "")),
            )
        )
    return out


def load_saved(config: Config) -> list[SavedCombo]:
    return _coerce(read_json(_path(config), default=[]))


def _persist(config: Config, combos: list[SavedCombo]) -> list[SavedCombo]:
    write_json_atomic(
        _path(config),
        [{"name": c.name, "memo": c.memo, "body": c.body, "saved_at": c.saved_at} for c in combos],
    )
    return combos


def save_saved(config: Config, name: str, memo: str, body: dict[str, Any]) -> list[SavedCombo]:
    """Upsert by name, keeping an overwritten combo in its existing list position."""
    incoming = SavedCombo(name=name.strip(), memo=memo, body=body, saved_at=utc_now_iso())
    combos = load_saved(config)
    for index, existing in enumerate(combos):
        if existing.name == incoming.name:
            combos[index] = incoming
            return _persist(config, combos)
    combos.append(incoming)
    return _persist(config, combos)


def delete_saved(config: Config, name: str) -> list[SavedCombo]:
    return _persist(config, [c for c in load_saved(config) if c.name != name.strip()])
