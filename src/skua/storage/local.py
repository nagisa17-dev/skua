"""Filesystem backend. Writes are atomic: same-directory temp file, fsync, os.replace."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

from skua.errors import StorageError
from skua.storage.base import ObjectStat, StoredObject
from skua.storage.paths import validate_key

_CHUNK = 1024 * 1024


class LocalStorage:
    """`root/key` mapping with key validation on every entry point."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    # ------------------------------------------------------------------ paths
    def local_path(self, key: str) -> Path:
        return self.root / validate_key(key)

    def url(self, key: str) -> str | None:
        validate_key(key)
        return None

    # ----------------------------------------------------------------- writes
    def write(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str | None = None,
        overwrite: bool = False,
    ) -> StoredObject:
        target = self.local_path(key)
        self._guard_overwrite(target, key, overwrite)
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(data)
        self._atomic_write(target, [data])
        return StoredObject(key=key, size=len(data), sha256=digest.hexdigest())

    def write_stream(
        self,
        key: str,
        fp: BinaryIO,
        *,
        content_type: str | None = None,
        overwrite: bool = False,
    ) -> StoredObject:
        target = self.local_path(key)
        self._guard_overwrite(target, key, overwrite)
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        size = 0
        chunks: list[bytes] = []
        while True:
            chunk = fp.read(_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
            chunks.append(chunk)
        self._atomic_write(target, chunks)
        return StoredObject(key=key, size=size, sha256=digest.hexdigest())

    def _guard_overwrite(self, target: Path, key: str, overwrite: bool) -> None:
        if target.exists() and not overwrite:
            raise StorageError(f"key already exists: {key!r} (pass overwrite=True)")

    def _atomic_write(self, target: Path, chunks: list[bytes]) -> None:
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False
            ) as handle:
                tmp_path = Path(handle.name)
                for chunk in chunks:
                    handle.write(chunk)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, target)
        except BaseException:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            raise

    # ------------------------------------------------------------------ reads
    def read(self, key: str) -> bytes:
        path = self.local_path(key)
        try:
            return path.read_bytes()
        except OSError as exc:
            raise StorageError(f"cannot read {key!r}: {exc}") from exc

    def open(self, key: str) -> BinaryIO:
        path = self.local_path(key)
        try:
            return path.open("rb")
        except OSError as exc:
            raise StorageError(f"cannot open {key!r}: {exc}") from exc

    def exists(self, key: str) -> bool:
        return self.local_path(key).is_file()

    def stat(self, key: str) -> ObjectStat:
        path = self.local_path(key)
        try:
            info = path.stat()
        except OSError as exc:
            raise StorageError(f"cannot stat {key!r}: {exc}") from exc
        return ObjectStat(
            size=info.st_size,
            mtime=info.st_mtime,
            etag=f"{info.st_size}-{int(info.st_mtime_ns)}",
        )

    # --------------------------------------------------------------- mutation
    def copy(self, src: str, dst: str) -> None:
        source = self.local_path(src)
        target = self.local_path(dst)
        if not source.is_file():
            raise StorageError(f"cannot copy missing key {src!r}")
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(source, target)
        except OSError as exc:
            raise StorageError(f"cannot copy {src!r} to {dst!r}: {exc}") from exc

    def move(self, src: str, dst: str) -> None:
        source = self.local_path(src)
        target = self.local_path(dst)
        if not source.is_file():
            raise StorageError(f"cannot move missing key {src!r}")
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(source, target)
        except OSError as exc:
            raise StorageError(f"cannot move {src!r} to {dst!r}: {exc}") from exc

    def delete(self, key: str) -> None:
        path = self.local_path(key)
        try:
            path.unlink()
        except OSError as exc:
            raise StorageError(f"cannot delete {key!r}: {exc}") from exc

    def list(self, prefix: str) -> Iterator[str]:
        if prefix:
            validate_key(prefix.rstrip("/"))
        if not self.root.is_dir():
            return
        keys = [
            path.relative_to(self.root).as_posix()
            for path in self.root.rglob("*")
            if path.is_file()
        ]
        for key in sorted(keys):
            if key.startswith(prefix):
                yield key
