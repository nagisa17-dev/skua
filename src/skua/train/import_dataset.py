"""`pipeline dataset import SRC_DIR` - build a style-LoRA training set from EXTERNAL
images (no batch/QC pipeline involved), captioned by a WD14 tagger (`tagger.py`).

This is deliberately a *second*, independent producer of the same `current/img/` +
`current/captions/` + `manifest.json` layout `export_dataset.py` builds from curated
in-pipeline candidates - not a variant of `export_dataset()` itself. The two have almost
nothing in common past the target layout: export copies already-QC-passed files and
derives captions from known generation `vars` (`captions.py`); import decodes arbitrary
external files (validating and deduping them, which export never needs to do - its
inputs already passed QC) and captions them by running a tagger, because there is no
known ground truth to derive from. What genuinely IS shared - the non-destructive-atomic
`current.tmp/` -> `current/` swap - is imported directly from `export_dataset` (see the
`_fresh_dir`/`_swap_in` import below) rather than re-implemented, since a second,
independently-maintained copy of that swap is exactly the kind of thing that quietly
drifts and reopens the race window the original already closed.

Validation, in order, per file (non-recursive scan of SRC_DIR):

1. Decodable at all (`PIL.Image.open` + `.load()`) - anything else can't be trained on.
2. `min(width, height) >= min_edge` - SDXL trains at 1024px; a source image that can't
   even cover that on its short edge is mostly upsampling noise once it's cropped/resized
   into a training batch.
3. Not a near-duplicate (pHash similarity `>= 0.95`, `skua.qc.phash_index.similarity` -
   the same int/hamming metric `curate.py`/`qc/checks/phash.py` already use, not
   `imagehash`'s own `-` operator) of an *earlier* accepted file in this same import run.
   Only within-import: there is no DB/QC corpus for an external import to check against.
   Later files lose (matches `qc/checks/phash.py`'s "earlier survives" convention).

`plan_import` does exactly that decode-validate-dedupe pass and nothing else - it is
side-effect-free (no writes, no tagger, no [train] extra needed) by design, which is what
lets `--dry-run` and the CLI's accept/reject table run without a WD14 model in reach.
`write_import` takes an already-built `ImportPlan` plus a tagger and does the actual
staging-build + caption-write + manifest + atomic swap.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import imagehash
from PIL import Image as PILImage

from skua.errors import SkuaError
from skua.qc.phash_index import HASH_MASK
from skua.qc.phash_index import similarity as phash_similarity
from skua.train.export_dataset import _fresh_dir, _swap_in, dataset_content_dir, dataset_root
from skua.train.tagger import build_caption, flatten_to_rgb

SUPPORTED_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp"})
DEFAULT_MIN_EDGE = 640
# Same 8x8 pHash the rest of the pipeline uses (qc/checks/phash.py::HASH_SIZE,
# curate.py's near-dup check) - 64 bits, so it plugs directly into
# `skua.qc.phash_index.similarity`/`HASH_MASK` with no reshaping.
PHASH_HASH_SIZE = 8
DEDUP_SIMILARITY_THRESHOLD = 0.95
MANIFEST_VERSION = 1

__all__ = [
    "DEDUP_SIMILARITY_THRESHOLD",
    "DEFAULT_MIN_EDGE",
    "SUPPORTED_SUFFIXES",
    "Accepted",
    "ImportPlan",
    "ImportReport",
    "Rejected",
    "Tagger",
    "dataset_root",
    "import_dataset",
    "plan_import",
    "scan_source_images",
    "write_import",
]


class Tagger(Protocol):
    """Anything that can caption one RGB image - `tagger.WD14Tagger` or a test stub."""

    def tag_image(self, image: PILImage.Image) -> list[str]: ...


@dataclass(frozen=True)
class Accepted:
    """One file that passed validation+dedupe. `image` is the decoded, RGB-converted
    copy - independent of the source file handle (already closed by the time
    `plan_import` returns it), so it is safe to hold and later save/tag. The CALLER is
    responsible for `.close()`ing it once done (see `write_import`'s `finally`)."""

    source_path: Path
    image: PILImage.Image
    phash_hex: str


@dataclass(frozen=True)
class Rejected:
    source_path: Path
    reason: str


@dataclass(frozen=True)
class ImportPlan:
    accepted: tuple[Accepted, ...]
    rejected: tuple[Rejected, ...]


@dataclass(frozen=True)
class ImportReport:
    root: Path
    image_dir: Path
    caption_dir: Path
    manifest_path: Path
    accepted: tuple[Accepted, ...]
    rejected: tuple[Rejected, ...]


def scan_source_images(src_dir: Path) -> list[Path]:
    """Every supported-suffix file directly under `src_dir` (non-recursive), name-sorted
    - the sort matters: dedupe compares each file only against *earlier* ones in this
    same order, so the order is the whole "who wins a near-dup pair" contract."""
    directory = Path(src_dir)
    if not directory.is_dir():
        raise SkuaError(f"source directory does not exist: {directory}")
    return sorted(
        entry
        for entry in directory.iterdir()
        if entry.is_file() and entry.suffix.lower() in SUPPORTED_SUFFIXES
    )


def _phash_hex(image: PILImage.Image) -> str:
    return str(imagehash.phash(image, hash_size=PHASH_HASH_SIZE))


def _hash_int(phash_hex: str) -> int:
    return int(phash_hex, 16) & HASH_MASK


def plan_import(src_dir: Path, *, min_edge: int = DEFAULT_MIN_EDGE) -> ImportPlan:
    """Decode, validate and dedupe every candidate under `src_dir`. Pure with respect to
    the training-set layout: nothing is written, no tagger is invoked, no [train] extra
    is required - safe to call for `--dry-run` or just to render the accept/reject table.
    """
    accepted: list[Accepted] = []
    accepted_hashes: list[tuple[Path, int]] = []
    rejected: list[Rejected] = []

    for path in scan_source_images(src_dir):
        try:
            with PILImage.open(path) as raw:
                raw.load()
                image = flatten_to_rgb(raw)
        except Exception as exc:
            rejected.append(Rejected(path, f"cannot decode image: {type(exc).__name__}: {exc}"))
            continue

        width, height = image.size
        if min(width, height) < min_edge:
            rejected.append(Rejected(path, f"below --min-edge {min_edge} (got {width}x{height})"))
            image.close()
            continue

        phash_hex = _phash_hex(image)
        phash_value = _hash_int(phash_hex)

        duplicate_of: Path | None = None
        for other_path, other_value in accepted_hashes:
            if phash_similarity(phash_value, other_value) >= DEDUP_SIMILARITY_THRESHOLD:
                duplicate_of = other_path
                break
        if duplicate_of is not None:
            rejected.append(
                Rejected(
                    path,
                    f"near-duplicate of {duplicate_of.name}"
                    f" (pHash similarity >= {DEDUP_SIMILARITY_THRESHOLD})",
                )
            )
            image.close()
            continue

        accepted.append(Accepted(source_path=path, image=image, phash_hex=phash_hex))
        accepted_hashes.append((path, phash_value))

    return ImportPlan(accepted=tuple(accepted), rejected=tuple(rejected))


def write_import(
    plan: ImportPlan,
    *,
    name: str,
    trigger: str,
    data_root: Path,
    tagger: Tagger,
    now: str,
) -> ImportReport:
    """Materialise `plan.accepted` into `data_root/train/<name>/current/` - staging +
    atomic swap, exactly `export_dataset.export_dataset`'s pattern (imported, not
    reimplemented; see the module docstring). Closes every `Accepted.image` before
    returning, success or failure.
    """
    if not plan.accepted:
        raise SkuaError("no images accepted for import; nothing to write")

    root = dataset_root(data_root, name)
    content_dir = dataset_content_dir(root)
    staging = root / "current.tmp"
    bak = root / "current.bak"

    root.mkdir(parents=True, exist_ok=True)
    _fresh_dir(staging)
    (staging / "img").mkdir()
    (staging / "captions").mkdir()

    rows: list[dict[str, object]] = []
    try:
        for index, item in enumerate(plan.accepted, start=1):
            stem = f"{name}_{index:04d}"
            item.image.save(staging / "img" / f"{stem}.png", format="PNG")
            tags = tagger.tag_image(item.image)
            caption = build_caption(trigger, tags)
            (staging / "captions" / f"{stem}.txt").write_text(caption, encoding="utf-8")
            rows.append(
                {
                    "file": f"{stem}.png",
                    "source_filename": item.source_path.name,
                    "phash": item.phash_hex,
                    "tags": tags,
                    "tag_count": len(tags),
                    "imported_at": now,
                }
            )
    finally:
        for item in plan.accepted:
            item.image.close()

    manifest = {
        "version": MANIFEST_VERSION,
        "name": name,
        "trigger": trigger,
        "source_dir": str(Path(plan.accepted[0].source_path).parent),
        "created_at": now,
        "count": len(rows),
        "images": rows,
    }
    (staging / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    _swap_in(staging, content_dir, bak)
    if bak.exists():
        shutil.rmtree(bak)

    return ImportReport(
        root=root,
        image_dir=content_dir / "img",
        caption_dir=content_dir / "captions",
        manifest_path=content_dir / "manifest.json",
        accepted=plan.accepted,
        rejected=plan.rejected,
    )


def import_dataset(
    src_dir: Path,
    *,
    name: str,
    trigger: str,
    data_root: Path,
    tagger: Tagger,
    min_edge: int = DEFAULT_MIN_EDGE,
    now: str,
) -> ImportReport:
    """`plan_import` + `write_import` in one call - the non-CLI, non-dry-run entry point
    tests and scripts can use directly."""
    plan = plan_import(src_dir, min_edge=min_edge)
    if not plan.accepted:
        raise SkuaError(f"no images accepted from {src_dir}; nothing to import")
    return write_import(
        plan, name=name, trigger=trigger, data_root=data_root, tagger=tagger, now=now
    )
