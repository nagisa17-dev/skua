"""Storage protocol and value objects."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class StoredObject:
    """Result of a successful write."""

    key: str
    size: int
    sha256: str


@dataclass(frozen=True, slots=True)
class ObjectStat:
    """Metadata for an existing object. `etag` is opaque and backend-specific."""

    size: int
    mtime: float
    etag: str


@runtime_checkable
class Storage(Protocol):
    """Backend-agnostic object store.

    `local_path` is the load-bearing method: OpenCV and RapidOCR both want a
    filesystem path, so remote backends must materialise into a local cache.
    """

    def write(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str | None = None,
        overwrite: bool = False,
    ) -> StoredObject: ...

    def write_stream(
        self,
        key: str,
        fp: BinaryIO,
        *,
        content_type: str | None = None,
        overwrite: bool = False,
    ) -> StoredObject: ...

    def read(self, key: str) -> bytes: ...

    def open(self, key: str) -> BinaryIO: ...

    def exists(self, key: str) -> bool: ...

    def stat(self, key: str) -> ObjectStat: ...

    def copy(self, src: str, dst: str) -> None: ...

    def move(self, src: str, dst: str) -> None: ...

    def delete(self, key: str) -> None: ...

    def list(self, prefix: str) -> Iterator[str]: ...

    def local_path(self, key: str) -> Path: ...

    def url(self, key: str) -> str | None: ...
