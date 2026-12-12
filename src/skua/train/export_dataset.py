"""Write the curated training set to disk (design spec §1.3).

Layout (and why it is not literally "the .txt next to the .png"):

    <data_root>/train/char01_lora/current/img/<name>.png        images, and nothing else
    <data_root>/train/char01_lora/current/captions/<name>.txt   same stem, sibling dir
    <data_root>/train/char01_lora/current/manifest.json         reproducibility record
    <data_root>/train/char01_lora/output/                       created by the trainer

`current/` is deliberately its own directory rather than `img/`/`captions/`/
`manifest.json` living directly under `char01_lora/` - see "Non-destructive-atomic
replace" below for why: it is the exact, and only, thing a re-export ever swaps.
`output/` (and `eval/`, `centroid.json`, `run_manifest.json`), which `pipeline lora
train`/`test` write directly under `char01_lora/`, are siblings of `current/`, never
touched by export.

diffusers 0.40.0's `train_dreambooth_lora_sdxl.py` builds its instance set with
`[Image.open(path) for path in Path(instance_data_root).iterdir()]` - every entry, no
filter, no suffix check. A sidecar `.txt` (or a macOS `.DS_Store`) in `img/` therefore
aborts training with `PIL.UnidentifiedImageError` before step 1. Captions still get
written, because the spec requires them and because switching to the `--dataset_name`
caption path later must be a trainer-only change - they simply live one directory over.

Export is a replace, not a merge: `current/` is rebuilt from scratch on every export. A
training set that silently accumulates images from an earlier, differently-curated run
is not a set you can reproduce a checkpoint from.

Non-destructive-atomic replace
-------------------------------
The replace itself never destroys the old set before the new one is fully built, and it
swaps in as a SINGLE unit rather than one rename per sub-path - two separate renames
(one for `img/`, one for `captions/`, one more for `manifest.json`) would leave a window
where `img/` is already the new set but `captions/`/`manifest.json` are still the old
one, which is exactly the "half old, half new" state atomicity is supposed to rule out.

Export instead builds the entire new `img/`+`captions/`+`manifest.json` triple under a
sibling staging directory, `current.tmp/`, first. Only once every image is copied, every
caption written and the manifest serialized does it do the swap: `current/` (if it
exists) -> `current.bak/`, then `current.tmp/` -> `current/` - two `Path.rename` calls
(each a single `rename(2)` on a POSIX filesystem), not a copy - and only then deletes
`current.bak/`. A kill any time before the first rename leaves the previous `current/`
untouched, byte for byte. A kill after the second rename leaves the new `current/` fully
in place, `.bak` still recoverable. The one window this does NOT cover is a kill landing
in the gap between the two renames themselves - `current/` would momentarily not exist
at all, with the complete old tree sitting one rename away at `current.bak/` and the
complete new tree sitting at `current.tmp/` (already renamed away, so no longer at that
path) - not a mix of old and new content, but also not "fully old or fully new at the
`current/` path" for that instant. That gap is two syscalls wide, versus the
multi-file, potentially slow copy loop building `current.tmp/`; it is not eliminated by
this design, only shrunk to the practical vanishing point.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from skua.errors import SkuaError
from skua.storage.base import Storage
from skua.train.captions import CHARACTER, TRIGGER, derive_caption
from skua.train.curate import CurationReport

DATASET_DIRNAME = "char01_lora"
# The single directory swapped atomically on every export. See the module docstring's
# "Non-destructive-atomic replace".
DATASET_CONTENT_DIRNAME = "current"
MANIFEST_VERSION = 1
# See the module docstring and the plan's DECISION 1: captions are exported but training
# runs off a single --instance_prompt. Recorded in the manifest so a future run can tell
# which regime produced a given checkpoint.
CAPTION_MODE = "instance_prompt"


@dataclass(frozen=True)
class ExportReport:
    root: Path
    image_dir: Path
    caption_dir: Path
    manifest_path: Path
    count: int


def dataset_root(data_root: Path, name: str = DATASET_DIRNAME) -> Path:
    """`<data_root>/train/<name>` - the parent of `current/` (the exported dataset) and
    `output/` (the trainer's own state, never touched by export). `name` defaults to
    `DATASET_DIRNAME` ("char01_lora"), the only dataset this pipeline built before
    `pipeline dataset import` and `pipeline lora train --dataset-name` existed - every
    existing call site that doesn't pass `name` keeps resolving to that exact path."""
    return Path(data_root) / "train" / name


def dataset_content_dir(root: Path) -> Path:
    """`<root>/current` - the single directory export swaps in atomically. `root` is
    `dataset_root(data_root)`; callers that need `--instance_data_dir` or the training
    manifest read `img/`/`manifest.json` from underneath this, never from `root`
    directly."""
    return Path(root) / DATASET_CONTENT_DIRNAME


def _fresh_dir(path: Path) -> None:
    """`path` exists and is empty afterwards - a leftover `.tmp`/`.bak` from an earlier
    interrupted export must never silently contribute files to this one."""
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _swap_in(tmp: Path, live: Path, bak: Path) -> None:
    """Bring `tmp` (fully built) live via rename, moving the previous `live` (if any)
    to `bak` first rather than deleting it outright - see the module docstring's
    "Non-destructive-atomic replace". Both renames are plain `Path.rename` (a single
    `rename(2)` on a POSIX filesystem each); the caller is responsible for deleting
    `bak` once the swap has fully completed.
    """
    if live.exists():
        if bak.exists():
            shutil.rmtree(bak)
        live.rename(bak)
    tmp.rename(live)


def export_dataset(
    report: CurationReport,
    *,
    storage: Storage,
    root: Path,
    instance_prompt: str,
    now: str,
    reference_unreviewed: bool = False,
) -> ExportReport:
    """Materialise `report.selected` into the training-set layout. Idempotent, and
    non-destructive-atomic (see the module docstring): the previous export is never
    torn down before the new one is fully built, and `img/`, `captions/` and
    `manifest.json` swap in together as one unit - never independently.

    `reference_unreviewed` (spec §0 row 5 / `train/cli.py`'s `_resolve_reference`) is
    stamped into the manifest so a QC gate - or a human - can refuse to ship a LoRA
    trained against a dataset that anchored on an unreviewed reference image.
    """
    if not report.selected:
        raise SkuaError("nothing to export: curation selected no images")

    content_dir = dataset_content_dir(root)
    image_dir = content_dir / "img"
    caption_dir = content_dir / "captions"
    manifest_path = content_dir / "manifest.json"

    staging = root / f"{DATASET_CONTENT_DIRNAME}.tmp"
    bak = root / f"{DATASET_CONTENT_DIRNAME}.bak"

    sources: list[tuple[Path, str]] = []
    for item in report.selected:
        source = storage.local_path(item.candidate.file_key)
        if not source.is_file():
            raise SkuaError(f"selected image is missing on disk: {source}")
        sources.append((source, source.name))

    names = [name for _, name in sources]
    if len(set(names)) != len(names):
        raise SkuaError("selected images collide on file name; refusing to export")

    root.mkdir(parents=True, exist_ok=True)
    _fresh_dir(staging)
    (staging / "img").mkdir()
    (staging / "captions").mkdir()

    rows: list[dict[str, object]] = []
    for (source, name), item in zip(sources, report.selected, strict=True):
        shutil.copy2(source, staging / "img" / name)
        caption = derive_caption(item.candidate.variables)
        (staging / "captions" / f"{Path(name).stem}.txt").write_text(caption, encoding="utf-8")
        rows.append(
            {
                "image_id": item.candidate.image_id,
                "file_name": name,
                "file_key": item.candidate.file_key,
                "seed": item.candidate.seed,
                "prompt": item.candidate.prompt,
                "caption": caption,
                "similarity": round(item.similarity, 6),
                # Spec §1.3's per-image field list. Export is one atomic run over the
                # whole selection, so every row shares `now` - there is no separate
                # per-image selection moment to record.
                "selected_at": now,
            }
        )

    manifest = {
        "version": MANIFEST_VERSION,
        "character": CHARACTER,
        "trigger": TRIGGER,
        "instance_prompt": instance_prompt,
        "caption_mode": CAPTION_MODE,
        "created_at": now,
        "count": len(rows),
        "identity_min": report.identity_min,
        "near_dup_max": report.near_dup_max,
        "target_count": report.target_count,
        "reference_unreviewed": reference_unreviewed,
        "images": rows,
    }
    (staging / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # The single swap: current/ -> current.bak/, current.tmp/ -> current/. img/,
    # captions/ and manifest.json move together, not independently - see the module
    # docstring for exactly what window this does and does not close.
    _swap_in(staging, content_dir, bak)
    if bak.exists():
        shutil.rmtree(bak)

    return ExportReport(
        root=root,
        image_dir=image_dir,
        caption_dir=caption_dir,
        manifest_path=manifest_path,
        count=len(rows),
    )
