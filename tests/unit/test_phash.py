from __future__ import annotations

from pathlib import Path

import imagehash
import numpy as np
import pytest
from PIL import Image as PILImage

from skua.db.engine import connect
from skua.db.repo import Repo
from skua.errors import SkuaError
from skua.qc.base import Severity
from skua.qc.checks.phash import PhashCheck
from skua.qc.phash_index import PhashIndex, hamming, similarity
from tests.support.images import make_ctx


def noise(seed: int, size: int = 512) -> PILImage.Image:
    rng = np.random.default_rng(seed)
    return PILImage.fromarray(rng.integers(0, 256, (size, size, 3), dtype=np.uint8))


@pytest.fixture()
def repo(tmp_path: Path) -> Repo:
    return Repo(connect(tmp_path / "skua.db"))


def test_hamming_and_similarity() -> None:
    assert hamming(0b1011, 0b1011) == 0
    assert hamming(0b1011, 0b1001) == 1
    assert similarity(0, 0) == 1.0
    assert similarity(0, (1 << 64) - 1) == 0.0
    assert similarity(0, 0b111111) == pytest.approx(1 - 6 / 64)


def test_index_closest_and_add() -> None:
    index = PhashIndex()
    assert index.closest("0" * 16) is None

    index.add("img-a", "ffffffffffffffff")
    index.add("img-b", "0000000000000000")
    assert len(index) == 2

    match = index.closest("fffffffffffffffe")
    assert match is not None
    image_id, score = match
    assert image_id == "img-a"
    assert score == pytest.approx(1 - 1 / 64)


def test_configure_rejects_an_unknown_scope_as_a_skua_error() -> None:
    check = PhashCheck()
    with pytest.raises(SkuaError, match=r"qc\.phash\.scope"):
        check.configure({"max_similarity": 0.90, "scope": "bacth"})  # typo


def test_index_load_from_empty_corpus(repo: Repo) -> None:
    index = PhashIndex.load(repo, "char01", {"qc_pass", "exported", "published"})
    assert len(index) == 0


def test_identical_image_fails_the_later_seq(tmp_path: Path, repo: Repo) -> None:
    image = noise(1)
    first = make_ctx(image, tmp_path, seq=1, file_key="generated/a/0001.png")
    second = make_ctx(image, tmp_path, seq=2, file_key="generated/a/0002.png")
    contexts = [first, second]
    for ctx in contexts:
        ctx._peers = [c.meta for c in contexts]

    check = PhashCheck()
    check.configure({"max_similarity": 0.90, "scope": "batch+published_same_character"})
    check.prepare(contexts, repo)

    earlier = check.run(first)
    later = check.run(second)

    assert earlier.passed is True
    assert later.passed is False
    assert later.severity is Severity.FAIL
    assert later.score == pytest.approx(1.0)
    assert later.threshold == 0.90
    assert later.detail["matched_image_id"] == first.meta.id
    assert later.detail["source"] == "batch"
    assert later.detail["phash"] == str(imagehash.phash(image, hash_size=8))


def test_distinct_noise_images_pass(tmp_path: Path, repo: Repo) -> None:
    contexts = [
        make_ctx(noise(seed), tmp_path, seq=seq, file_key=f"generated/a/{seq:04d}.png")
        for seq, seed in enumerate([11, 22, 33], start=1)
    ]
    for ctx in contexts:
        ctx._peers = [c.meta for c in contexts]

    check = PhashCheck()
    check.configure({"max_similarity": 0.90, "scope": "batch"})
    check.prepare(contexts, repo)

    outcomes = [check.run(ctx) for ctx in contexts]
    assert all(o.passed for o in outcomes)
    assert outcomes[0].score == 0.0  # nothing to compare against
    assert all(o.detail["phash"] for o in outcomes)


def test_cross_character_duplicate_is_only_a_warning(tmp_path: Path, repo: Repo) -> None:
    image = noise(5)
    first = make_ctx(image, tmp_path, seq=1, character="char01", file_key="generated/a/0001.png")
    second = make_ctx(image, tmp_path, seq=2, character="char02", file_key="generated/a/0002.png")
    contexts = [first, second]
    for ctx in contexts:
        ctx._peers = [c.meta for c in contexts]

    check = PhashCheck()
    check.configure({"max_similarity": 0.90, "scope": "batch"})
    check.prepare(contexts, repo)

    outcome = check.run(second)
    assert outcome.passed is False
    assert outcome.severity is Severity.WARN
    assert outcome.detail["cross_character"]["matched_image_id"] == first.meta.id
    assert outcome.detail["cross_character"]["character"] == "char01"


def test_published_corpus_of_same_character_blocks(tmp_path: Path, repo: Repo) -> None:
    image = noise(9)
    ctx = make_ctx(image, tmp_path, seq=1, file_key="generated/a/0001.png")
    ctx._peers = [ctx.meta]

    class CorpusRepo:
        def phash_candidates(self, character: str, statuses: set[str]) -> list[tuple[str, str]]:
            assert character == "char01"
            assert statuses == {"qc_pass", "exported", "published"}
            return [("published-1", str(imagehash.phash(image, hash_size=8)))]

    check = PhashCheck()
    check.configure({"max_similarity": 0.90, "scope": "batch+published_same_character"})
    check.prepare([ctx], CorpusRepo())  # type: ignore[arg-type]

    outcome = check.run(ctx)
    assert outcome.passed is False
    assert outcome.detail["source"] == "corpus"
    assert outcome.detail["matched_image_id"] == "published-1"


def test_index_load_skips_malformed_hex_and_keeps_the_rest(repo: Repo) -> None:
    class BadRepo:
        def phash_candidates(self, character: str, statuses: set[str]) -> list[tuple[str, str]]:
            return [
                ("good-1", "00ff00ff00ff00ff"),
                ("bad-1", "not-actually-hex!!"),
                ("good-2", "ff00ff00ff00ff00"),
            ]

    index = PhashIndex.load(BadRepo(), "char01", {"qc_pass"})  # type: ignore[arg-type]

    assert len(index) == 2
    assert index.ids == ["good-1", "good-2"]


def test_index_add_masks_oversized_hex_to_64_bits() -> None:
    index = PhashIndex()
    index.add("wide", "1" + "0" * 16)  # 68 bits of hex digits: 2**64 before masking

    assert index.hashes[0] == 0


def test_prepare_survives_a_corrupt_image_in_the_batch(tmp_path: Path, repo: Repo) -> None:
    """A single truncated/undecodable image must not take the whole `prepare()` pass
    down: it gets no hash and its own `run()` degrades to an INFO skip, while its
    batch peers are still hashed and compared normally."""
    good_a = make_ctx(noise(1), tmp_path, seq=1, file_key="generated/a/0001.png")
    good_b = make_ctx(noise(1), tmp_path, seq=2, file_key="generated/a/0002.png")
    corrupt = make_ctx(noise(3), tmp_path, seq=3, file_key="generated/a/0003.png")
    corrupt.path.write_bytes(b"not a real png")  # truncate after make_ctx wrote a valid one

    contexts = [good_a, good_b, corrupt]
    for ctx in contexts:
        ctx._peers = [c.meta for c in contexts]

    check = PhashCheck()
    check.configure({"max_similarity": 0.90, "scope": "batch"})
    check.prepare(contexts, repo)  # must not raise

    corrupt_outcome = check.run(corrupt)
    assert corrupt_outcome.passed is True
    assert corrupt_outcome.severity is Severity.INFO
    assert "hash failed" in corrupt_outcome.detail["skipped"]

    # the other two images (identical noise, so a's *later* peer duplicates it) were
    # still hashed and compared as if the corrupt one wasn't there
    a_outcome = check.run(good_a)
    b_outcome = check.run(good_b)
    assert a_outcome.passed is True
    assert b_outcome.passed is False
    assert b_outcome.detail["matched_image_id"] == good_a.meta.id
