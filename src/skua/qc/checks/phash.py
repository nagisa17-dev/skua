"""Perceptual-hash duplicate detection (spec §6, decision 12).

Blocking scope: earlier-`seq` peers of the same batch with the same character, plus the
DB corpus of the same character in {qc_pass, exported, published}.  Comparing only
*downward* in seq is what makes the verdict independent of processing order - the
earlier image always survives, the later one fails.  Cross-character matches are
advisory only: two characters rendered in one style are expected to look alike, and
blocking on that would reject legitimate output.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar

import imagehash

from skua.errors import SkuaError
from skua.logging import get_logger
from skua.qc.base import CheckOutcome, ImageContext, Severity, register_check
from skua.qc.phash_index import HASH_MASK, PhashIndex, similarity

log = get_logger(__name__)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from skua.db.repo import Repo

CORPUS_STATUSES = {"qc_pass", "exported", "published"}
HASH_SIZE = 8
VALID_SCOPES = {"batch", "batch+published_same_character"}


@register_check
class PhashCheck:
    name: ClassVar[str] = "phash"

    def __init__(self) -> None:
        self.max_similarity = 0.90
        self.scope = "batch+published_same_character"
        self._hashes: dict[str, str] = {}
        self._hash_errors: dict[str, str] = {}
        self._corpus: dict[str, PhashIndex] = {}

    def configure(self, cfg: Mapping[str, Any]) -> None:
        self.max_similarity = float(cfg.get("max_similarity", 0.90))
        scope = str(cfg.get("scope", "batch+published_same_character"))
        if scope not in VALID_SCOPES:
            raise SkuaError(
                f"qc.phash.scope: unknown value {scope!r}; expected one of {sorted(VALID_SCOPES)}"
            )
        self.scope = scope

    def prepare(self, contexts: Sequence[ImageContext], repo: Repo) -> None:
        """Hash every image up front and snapshot the DB corpus (main thread only).

        The frozen snapshot is what lets the workers run in any order: nothing a worker
        does can change what another worker compares against.  Contexts are released
        after hashing so the pre-pass does not pin every decoded image in memory - the
        cost is one extra decode per image, paid for determinism.

        A single corrupt/truncated image must not take the rest of the batch down with
        it: hashing is wrapped per-image, a failure is recorded in `_hash_errors`
        instead of raised, and the loop continues to the next image. `run()` turns a
        recorded failure into a non-blocking INFO skip for that one image only.
        """
        self._hashes = {}
        self._hash_errors = {}
        for ctx in contexts:
            try:
                self._hashes[ctx.meta.id] = str(imagehash.phash(ctx.pil, hash_size=HASH_SIZE))
            except Exception as exc:
                self._hash_errors[ctx.meta.id] = f"{type(exc).__name__}: {exc}"
                log.warning(
                    "phash: failed to hash image; skipping this image only",
                    image_id=ctx.meta.id,
                    error=str(exc),
                )
            finally:
                ctx.release()

        self._corpus = {}
        if self.scope != "batch":
            for character in {ctx.meta.character for ctx in contexts}:
                self._corpus[character] = PhashIndex.load(repo, character, set(CORPUS_STATUSES))

    def _phash(self, ctx: ImageContext) -> str | None:
        """Cached hash for `ctx`, computing (and caching) one now if `prepare()`
        didn't already - `None` if it can't be hashed, never raises."""
        cached = self._hashes.get(ctx.meta.id)
        if cached is not None:
            return cached
        if ctx.meta.id in self._hash_errors:
            return None
        try:
            cached = str(imagehash.phash(ctx.pil, hash_size=HASH_SIZE))
        except Exception as exc:
            self._hash_errors[ctx.meta.id] = f"{type(exc).__name__}: {exc}"
            return None
        self._hashes[ctx.meta.id] = cached
        return cached

    def run(self, ctx: ImageContext) -> CheckOutcome:
        own_hex = self._phash(ctx)
        if own_hex is None:
            reason = self._hash_errors.get(ctx.meta.id, "unknown error")
            return CheckOutcome.ok(
                self.name,
                score=None,
                threshold=self.max_similarity,
                detail={"skipped": f"hash failed: {reason}"},
            )
        own = int(own_hex, 16)
        detail: dict[str, Any] = {"phash": own_hex, "scope": self.scope}

        best_id: str | None = None
        best_score = 0.0
        best_source = ""
        cross: dict[str, Any] | None = None

        for peer in sorted(ctx.batch_peers, key=lambda p: p.seq):
            if peer.seq >= ctx.meta.seq or peer.id == ctx.meta.id:
                continue
            peer_hex = self._hashes.get(peer.id) or peer.phash
            if not peer_hex:
                continue
            try:
                # `peer.phash` (the DB-column fallback) isn't hashed by this process,
                # so it gets the same defensive parse `PhashIndex` uses for corpus rows.
                score = similarity(own, int(peer_hex, 16) & HASH_MASK)
            except (TypeError, ValueError):
                log.warning(
                    "phash: malformed peer phash; skipping this comparison",
                    peer_id=peer.id,
                    phash=peer_hex,
                )
                continue
            if peer.character == ctx.meta.character:
                if score > best_score:
                    best_id, best_score, best_source = peer.id, score, "batch"
            elif score >= self.max_similarity and cross is None:
                cross = {
                    "matched_image_id": peer.id,
                    "character": peer.character,
                    "similarity": round(score, 4),
                }

        index = self._corpus.get(ctx.meta.character)
        if index is not None:
            match = index.closest(own_hex)
            if match is not None and match[1] > best_score:
                best_id, best_score, best_source = match[0], match[1], "corpus"

        detail["similarity"] = round(best_score, 4)
        if best_id is not None:
            detail["matched_image_id"] = best_id
            detail["source"] = best_source
        if cross is not None:
            detail["cross_character"] = cross

        if best_id is not None and best_score >= self.max_similarity:
            detail["reason"] = f"duplicate of {best_id} ({best_source}) at {best_score:.3f}"
            return CheckOutcome.failure(
                self.name, score=best_score, threshold=self.max_similarity, detail=detail
            )
        if cross is not None:
            detail["reason"] = "cross-character near-duplicate (advisory)"
            return CheckOutcome.failure(
                self.name,
                severity=Severity.WARN,
                score=best_score,
                threshold=self.max_similarity,
                detail=detail,
            )
        return CheckOutcome.ok(
            self.name, score=best_score, threshold=self.max_similarity, detail=detail
        )
