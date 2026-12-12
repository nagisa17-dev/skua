"""One place for every JSON artefact the Playground persists.

Everything the user authors in the Playground — tag favourites, artist combos, saved
combos, the per-batch history request bodies — is a JSON file under
`<data_root>/playground/`, written through `write_json_atomic` here. Server-side, not
`localStorage`: the files are directly editable, survive a cleared browser profile, and sit
next to `skua.db` in the one directory that is already gitignored and already backed up as
a unit.

Reads never raise. A missing file is a first run; a corrupt one is a half-finished manual
edit. Both mean "you have no saved data yet", and neither should take the whole UI down —
the write path is atomic precisely so a corrupt file cannot originate here.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from skua.config import Config
from skua.logging import get_logger

log = get_logger(__name__)


def playground_dir(config: Config) -> Path:
    """`<data_root>/playground`, created if absent."""
    directory = Path(config.paths.data_root) / "playground"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def read_json(path: Path, default: Any) -> Any:
    """Parse `path`, or return `default` if it is missing, unreadable or malformed."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return default
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        log.warning("playground store: ignoring malformed json", path=str(path))
        return default


def write_json_atomic(path: Path, payload: Any) -> None:
    """Write via a sibling temp file + `os.replace`, so a reader never sees a half file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Assigned then entered as a context manager below (rather than `with ... as handle:`)
    # so `handle.name` stays reachable in the `except` clause for cleanup.
    handle = tempfile.NamedTemporaryFile(  # noqa: SIM115
        mode="w", encoding="utf-8", dir=str(path.parent), delete=False, suffix=".tmp"
    )
    try:
        with handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(handle.name, path)
    except BaseException:
        Path(handle.name).unlink(missing_ok=True)
        raise
