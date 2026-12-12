from __future__ import annotations

import hashlib
import io

import pytest

from skua.errors import StorageError
from skua.storage.base import ObjectStat, Storage, StoredObject
from skua.storage.local import LocalStorage

DATA = b"hello skua" * 100


@pytest.fixture
def storage(tmp_path):
    return LocalStorage(tmp_path / "data")


def test_local_storage_satisfies_the_protocol(storage):
    assert isinstance(storage, Storage)


def test_write_returns_metadata_and_creates_dirs(storage, tmp_path):
    obj = storage.write("generated/2026/08/B/a.png", DATA)
    assert isinstance(obj, StoredObject)
    assert obj.key == "generated/2026/08/B/a.png"
    assert obj.size == len(DATA)
    assert obj.sha256 == hashlib.sha256(DATA).hexdigest()
    assert (tmp_path / "data" / "generated" / "2026" / "08" / "B" / "a.png").read_bytes() == DATA


def test_write_refuses_overwrite_by_default(storage):
    storage.write("a.png", DATA)
    with pytest.raises(StorageError):
        storage.write("a.png", b"other")
    assert storage.read("a.png") == DATA


def test_write_overwrite_is_atomic_and_leaves_no_temp_files(storage, tmp_path):
    storage.write("a.png", DATA)
    storage.write("a.png", b"replaced", overwrite=True)
    assert storage.read("a.png") == b"replaced"
    leftovers = [p.name for p in (tmp_path / "data").rglob("*") if p.name != "a.png"]
    assert leftovers == []


def test_write_stream(storage):
    obj = storage.write_stream("b.png", io.BytesIO(DATA))
    assert obj.size == len(DATA)
    assert storage.read("b.png") == DATA


def test_read_and_open_missing_key_raise(storage):
    with pytest.raises(StorageError):
        storage.read("missing.png")
    with pytest.raises(StorageError):
        storage.open("missing.png")


def test_open_returns_a_readable_binary_handle(storage):
    storage.write("a.png", DATA)
    with storage.open("a.png") as handle:
        assert handle.read(5) == DATA[:5]


def test_exists_and_stat(storage):
    assert storage.exists("a.png") is False
    storage.write("a.png", DATA)
    assert storage.exists("a.png") is True
    stat = storage.stat("a.png")
    assert isinstance(stat, ObjectStat)
    assert stat.size == len(DATA)
    assert stat.mtime > 0
    assert stat.etag
    with pytest.raises(StorageError):
        storage.stat("missing.png")


def test_copy_move_delete(storage):
    storage.write("a.png", DATA)
    storage.copy("a.png", "sub/b.png")
    assert storage.read("sub/b.png") == DATA
    assert storage.exists("a.png")
    storage.move("sub/b.png", "sub/c.png")
    assert not storage.exists("sub/b.png")
    assert storage.read("sub/c.png") == DATA
    storage.delete("sub/c.png")
    assert not storage.exists("sub/c.png")
    with pytest.raises(StorageError):
        storage.delete("sub/c.png")
    with pytest.raises(StorageError):
        storage.move("nope.png", "x.png")


def test_move_over_existing_key_requires_nothing_special(storage):
    storage.write("a.png", DATA)
    storage.write("b.png", b"old")
    storage.move("a.png", "b.png")
    assert storage.read("b.png") == DATA


def test_list_is_sorted_relative_posix_keys(storage):
    for key in ("generated/2026/08/B/b.png", "generated/2026/08/B/a.png", "other/x.png"):
        storage.write(key, DATA)
    assert list(storage.list("generated/")) == [
        "generated/2026/08/B/a.png",
        "generated/2026/08/B/b.png",
    ]
    assert list(storage.list("")) == [
        "generated/2026/08/B/a.png",
        "generated/2026/08/B/b.png",
        "other/x.png",
    ]
    assert list(storage.list("nothing/")) == []


def test_list_sorts_by_key_string_not_path_parts(storage):
    # "ab-x/y.png" sorts before "ab/c.png" as raw strings ('-' < '/'), but a Path-part
    # comparison (or naive path-object sort) would order them the other way around,
    # since "ab" is a directory-part prefix of "ab-x". list() must sort the final
    # relative-POSIX-key strings, not Path objects.
    storage.write("ab/c.png", DATA)
    storage.write("ab-x/y.png", DATA)
    assert list(storage.list("")) == ["ab-x/y.png", "ab/c.png"]


def test_local_path_and_url(storage, tmp_path):
    assert storage.local_path("a/b.png") == tmp_path / "data" / "a" / "b.png"
    assert storage.url("a/b.png") is None


@pytest.mark.parametrize("bad", ["../escape.png", "/abs.png", "a\\b.png", "", "a/../../b.png"])
def test_every_entry_point_validates_keys(storage, bad):
    # NOTE: list()'s prefix argument deliberately accepts "" (list everything, see
    # test_list_is_sorted_relative_posix_keys), so it is exempted here for that one
    # value; every other entry point still treats "" as an invalid key.
    calls = [
        lambda: storage.write(bad, DATA),
        lambda: storage.read(bad),
        lambda: storage.exists(bad),
        lambda: storage.stat(bad),
        lambda: storage.delete(bad),
        lambda: storage.local_path(bad),
        lambda: storage.copy("a.png", bad),
        lambda: storage.move("a.png", bad),
    ]
    if bad != "":
        calls.append(lambda: list(storage.list(bad)))
    for call in calls:
        with pytest.raises(StorageError):
            call()


def test_list_prefix_may_be_a_directory_prefix_without_slash(storage):
    storage.write("generated/a.png", DATA)
    assert list(storage.list("generated")) == ["generated/a.png"]
