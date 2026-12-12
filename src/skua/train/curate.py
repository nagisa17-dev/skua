"""Automatic dataset curation (design spec §1.2).

Pure and dependency-free by design: no I/O, no ML imports, no config object. Everything
it needs (embeddings, pHashes) is already computed by the caller, which is what makes the
three-clause selection rule directly testable with hand-built vectors instead of a GPU.

The rule, verbatim from the spec: walk in descending CLIP similarity to the reference
image and (a) drop anything under `identity_min`, (b) drop anything whose pHash is
`>= near_dup_max` similar to something already selected, (c) stop at `count`.

Two deliberate refinements the spec leaves implicit:

* Ties break on `image_id` ascending. Two renders can score bit-identically, and a
  dataset that changes composition between two runs over the same pool is not a dataset
  you can reproduce a training run from.
* "Not visited" and "rejected" are different outcomes. Once `count` is reached the walk
  stops, and the untouched tail is absent from `rejected` rather than being reported as
  if it had failed a threshold - otherwise the report lies about why images were dropped.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from skua.errors import SkuaError
from skua.logging import get_logger
from skua.qc.phash_index import HASH_MASK
from skua.qc.phash_index import similarity as phash_similarity
from skua.train.embed import Vector, cosine

log = get_logger(__name__)

# If more than this fraction of the candidate pool lacks a valid 64-bit pHash, the QC
# pipeline that should have produced one is itself broken - curating a "dataset" whose
# near-duplicate check silently can't run for a fifth or more of its inputs is not a
# dataset worth training on. See select_dataset's docstring.
_MAX_MISSING_PHASH_FRACTION = 0.20


@dataclass(frozen=True)
class Candidate:
    """One qc-passed image, with everything selection needs already resolved."""

    image_id: str
    file_key: str
    seed: int
    prompt: str
    variables: Mapping[str, str]
    phash: str | None
    embedding: Vector


@dataclass(frozen=True)
class Selection:
    candidate: Candidate
    similarity: float
    detail: str = ""


@dataclass(frozen=True)
class Rejection:
    candidate: Candidate
    similarity: float
    reason: str  # "identity_min" | "near_dup"
    detail: str


@dataclass(frozen=True)
class CurationReport:
    selected: tuple[Selection, ...]
    rejected: tuple[Rejection, ...]
    target_count: int
    identity_min: float
    near_dup_max: float

    @property
    def shortfall(self) -> int:
        """How many images short of `target_count` the selection came (0 when met)."""
        return max(0, self.target_count - len(self.selected))

    @property
    def mean_similarity(self) -> float:
        if not self.selected:
            return 0.0
        return sum(item.similarity for item in self.selected) / len(self.selected)

    def rejected_by(self, reason: str) -> tuple[Rejection, ...]:
        return tuple(item for item in self.rejected if item.reason == reason)


def _hash_int(phash_hex: str) -> int | None:
    """Parse a hex pHash, masked to 64 bits. `None` for anything unparseable - a bad DB
    row must cost that one comparison, not the whole curation run."""
    try:
        return int(phash_hex, 16) & HASH_MASK
    except (TypeError, ValueError):
        return None


def select_dataset(
    candidates: Sequence[Candidate],
    reference: Vector,
    *,
    identity_min: float,
    near_dup_max: float,
    count: int,
) -> CurationReport:
    """Spec §1.2's selection, deterministic for a given (candidates, reference) pair.

    A candidate without a valid 64-bit pHash is EXCLUDED from selection (reason
    `"no_phash"`), not silently kept with the near-duplicate check skipped - a curated
    set that includes images no near-dup check ever ran against is not the dataset the
    spec describes. If more than `_MAX_MISSING_PHASH_FRACTION` (20%) of the whole
    candidate pool lacks a hash, that is not "a few bad rows" but a broken upstream QC
    pipeline, and this raises rather than quietly curating a degraded dataset.
    """
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")

    missing_phash = [
        candidate
        for candidate in candidates
        if candidate.phash is None or _hash_int(candidate.phash) is None
    ]
    if candidates and len(missing_phash) / len(candidates) > _MAX_MISSING_PHASH_FRACTION:
        raise SkuaError(
            f"{len(missing_phash)}/{len(candidates)} candidates lack a valid 64-bit"
            f" pHash (> {_MAX_MISSING_PHASH_FRACTION:.0%}) - refusing to curate a"
            " dataset whose near-duplicate check can't run for that much of the pool."
            " Check the QC pHash pipeline before re-running."
        )
    if missing_phash:
        log.warning(
            "curate: excluding candidates without a valid pHash",
            count=len(missing_phash),
            total=len(candidates),
        )

    scored = sorted(
        ((cosine(candidate.embedding, reference), candidate) for candidate in candidates),
        key=lambda pair: (-pair[0], pair[1].image_id),
    )

    selected: list[Selection] = []
    rejected: list[Rejection] = []
    selected_hashes: list[tuple[str, int]] = []

    for score, candidate in scored:
        if len(selected) >= count:
            break

        if score < identity_min:
            rejected.append(
                Rejection(
                    candidate=candidate,
                    similarity=score,
                    reason="identity_min",
                    detail=f"similarity {score:.4f} < identity_min {identity_min}",
                )
            )
            continue

        value = _hash_int(candidate.phash) if candidate.phash else None
        if value is None:
            rejected.append(
                Rejection(
                    candidate=candidate,
                    similarity=score,
                    reason="no_phash",
                    detail="missing or invalid pHash: excluded from selection",
                )
            )
            continue

        duplicate: tuple[str, float] | None = None
        for other_id, other_hash in selected_hashes:
            sim = phash_similarity(value, other_hash)
            if sim >= near_dup_max:
                duplicate = (other_id, sim)
                break
        if duplicate is not None:
            other_id, other_similarity = duplicate
            rejected.append(
                Rejection(
                    candidate=candidate,
                    similarity=score,
                    reason="near_dup",
                    detail=(
                        f"pHash similarity {other_similarity:.4f} to {other_id}"
                        f" >= near_dup_max {near_dup_max}"
                    ),
                )
            )
            continue
        selected_hashes.append((candidate.image_id, value))
        selected.append(Selection(candidate=candidate, similarity=score))

    return CurationReport(
        selected=tuple(selected),
        rejected=tuple(rejected),
        target_count=count,
        identity_min=identity_min,
        near_dup_max=near_dup_max,
    )
