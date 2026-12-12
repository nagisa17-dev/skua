"""Check protocol, outcome record and the per-image decode context.

A check answers one question about one image and reports what it measured; the engine
decides what that costs (see `skua.qc.engine`).  Passing outcomes are `INFO`; a failing
outcome is `FAIL` unless the check itself considers the finding advisory (`WARN`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cached_property
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, runtime_checkable

import cv2
import numpy as np
from PIL import Image as PILImage

from skua.db.models import Image
from skua.storage.base import Storage

if TYPE_CHECKING:  # pragma: no cover - typing only, avoids an import cycle with repo
    from skua.db.repo import Repo


class Severity(StrEnum):
    FAIL = "fail"
    WARN = "warn"
    INFO = "info"


@dataclass(frozen=True)
class CheckOutcome:
    name: str
    passed: bool
    severity: Severity
    score: float | None = None
    threshold: float | None = None
    detail: dict[str, Any] = field(default_factory=dict)
    duration_ms: int | None = None

    @classmethod
    def ok(
        cls,
        name: str,
        *,
        score: float | None = None,
        threshold: float | None = None,
        detail: dict[str, Any] | None = None,
    ) -> CheckOutcome:
        return cls(name, True, Severity.INFO, score, threshold, detail or {})

    @classmethod
    def failure(
        cls,
        name: str,
        *,
        severity: Severity = Severity.FAIL,
        score: float | None = None,
        threshold: float | None = None,
        detail: dict[str, Any] | None = None,
    ) -> CheckOutcome:
        return cls(name, False, severity, score, threshold, detail or {})


class Check(Protocol):
    """One measurement, applied to one image at a time by the engine.

    Concurrency contract (spec §6): the engine builds **one** instance of each check
    (via `build_checks`/`_ordered`) and calls `run()` on it from multiple worker
    threads concurrently — one thread per in-flight image, never more than one
    thread per image at a time. `run()` must therefore be effectively stateless: it
    may read `self` (e.g. config set by `configure()`, called once up front on the
    main thread, before any worker starts) but must not mutate shared state on
    `self` without its own locking. A check that needs a heavyweight, non-thread-safe
    handle (a model session, a native detector) must create it per-call or keep it
    thread-local — never cache a single shared handle on `self` and call into it from
    `run()` unguarded. (Per-check-instance-per-thread pooling, if a check turns out to
    need it, is a Task 16 concern for the face check, not part of this contract.)
    """

    name: ClassVar[str]

    def configure(self, cfg: Mapping[str, Any]) -> None: ...

    def run(self, ctx: ImageContext) -> CheckOutcome: ...


@runtime_checkable
class SupportsPrepare(Protocol):
    """Optional hook, called once on the main thread before any worker starts.

    It is the only place a check is allowed to touch the database: worker threads must
    not share the SQLite connection, and a frozen corpus snapshot is what makes
    order-sensitive checks (pHash) deterministic regardless of completion order.
    """

    def prepare(self, contexts: Sequence[ImageContext], repo: Repo) -> None: ...


class ImageContext:
    """Lazily decoded view of one image; every representation is decoded at most once."""

    _CACHED = ("data", "pil", "bgr", "gray", "batch_peers")

    def __init__(self, meta: Image, storage: Storage, peers: Sequence[Image] = ()) -> None:
        self.meta = meta
        self._storage = storage
        self._peers = list(peers)

    @cached_property
    def path(self) -> Path:
        if self.meta.file_key is None:
            raise ValueError(f"image {self.meta.id} has no file_key")
        return self._storage.local_path(self.meta.file_key)

    @cached_property
    def data(self) -> bytes:
        return self.path.read_bytes()

    @cached_property
    def pil(self) -> PILImage.Image:
        image = PILImage.open(BytesIO(self.data))
        image.load()
        return image

    @cached_property
    def bgr(self) -> np.ndarray:
        decoded = cv2.imdecode(np.frombuffer(self.data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise ValueError(f"OpenCV could not decode image {self.meta.id}")
        return decoded

    @cached_property
    def gray(self) -> np.ndarray:
        return cv2.cvtColor(self.bgr, cv2.COLOR_BGR2GRAY)

    @cached_property
    def batch_peers(self) -> list[Image]:
        return list(self._peers)

    def release(self) -> None:
        """Drop decoded caches so a long batch does not hold every image in memory."""
        pil = self.__dict__.get("pil")
        if pil is not None:
            pil.close()
        for name in self._CACHED:
            self.__dict__.pop(name, None)


CHECK_REGISTRY: dict[str, type[Check]] = {}


def register_check(cls: type[Check]) -> type[Check]:
    """Register a check under its `name`, which must match its config key."""
    CHECK_REGISTRY[cls.name] = cls
    return cls
