"""In-memory perceptual-hash index: int64 hashes plus brute-force popcount.

64-bit pHashes as Python ints and `int.bit_count()` clear ~1e5 candidates in well under
10ms, which is far past the corpus size this pipeline will see.  When it stops being
enough the replacement is a 4x16-bit banded prefix table over the same `hashes` list -
`closest()` is the only method that would change.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from skua.logging import get_logger

if TYPE_CHECKING:  # pragma: no cover - typing only
    from skua.db.repo import Repo

HASH_BITS = 64
HASH_MASK = (1 << HASH_BITS) - 1

log = get_logger(__name__)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def similarity(a: int, b: int) -> float:
    return 1.0 - hamming(a, b) / HASH_BITS


def _parse_hex(phash_hex: str) -> int:
    """Parse a hex pHash, masked to `HASH_BITS` - a DB row (or any other value this
    process didn't compute itself) is not guaranteed to be exactly 64 bits wide."""
    return int(phash_hex, 16) & HASH_MASK


class PhashIndex:
    def __init__(self, ids: list[str] | None = None, hashes: list[int] | None = None) -> None:
        self.ids: list[str] = list(ids or [])
        self.hashes: list[int] = list(hashes or [])

    @classmethod
    def load(cls, repo: Repo, character: str, statuses: set[str]) -> PhashIndex:
        index = cls()
        for image_id, phash_hex in repo.phash_candidates(character, statuses):
            try:
                index.add(image_id, phash_hex)
            except (TypeError, ValueError):
                # A malformed corpus row (bad hex, wrong type) must not take the whole
                # index - and therefore the whole pHash check - down with it.
                log.warning(
                    "skipping malformed phash in corpus", image_id=image_id, phash=phash_hex
                )
        return index

    def add(self, image_id: str, phash_hex: str) -> None:
        # Parse before mutating: a malformed hex string must leave `ids`/`hashes` in
        # sync (both-or-neither), or `load()`'s per-row try/except would silently
        # desync the two parallel lists on every skip.
        value = _parse_hex(phash_hex)
        self.ids.append(image_id)
        self.hashes.append(value)

    def closest(self, phash_hex: str) -> tuple[str, float] | None:
        """Best match as (image_id, similarity); ties resolve to the first insertion."""
        if not self.hashes:
            return None
        target = _parse_hex(phash_hex)
        best_index = 0
        best_distance = HASH_BITS + 1
        for position, candidate in enumerate(self.hashes):
            distance = hamming(target, candidate)
            if distance < best_distance:
                best_index, best_distance = position, distance
                if distance == 0:
                    break
        return self.ids[best_index], 1.0 - best_distance / HASH_BITS

    def __len__(self) -> int:
        return len(self.ids)
