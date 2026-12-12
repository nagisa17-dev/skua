"""Exception hierarchy. Every failure the pipeline raises derives from SkuaError."""

from __future__ import annotations


class SkuaError(Exception):
    """Base class for all pipeline errors."""


class IllegalTransition(SkuaError):  # noqa: N818 -- name fixed by interface contract
    """A state transition was refused (guard table or lost optimistic-concurrency race)."""

    def __init__(self, image_id: str, to: str) -> None:
        self.image_id = image_id
        self.to = to
        super().__init__(f"illegal transition for image {image_id!r} -> {to!r}")


class SpecError(SkuaError):
    """A batch spec / prompt template / workflow binding is invalid."""


class ComfyError(SkuaError):
    """ComfyUI transport, protocol or job failure."""


class GenerationCancelled(SkuaError):  # noqa: N818 -- name fixed by interface contract
    """User-initiated cooperative cancellation, raised inside the worker thread.

    Raised by `RealComfyClient.wait()` (comfy/http_client.py) when it notices a
    `cancel_event` has fired at a poll/WS loop boundary -- after already calling
    `self.interrupt()` best-effort, per docs/superpowers/plans/2026-08-28-status-cancel.md
    decision 6. Deliberately a sibling of `ComfyError`, not a subtype of it:
    `run_batch()`'s generic `except Exception` (-> `gen_failed`) must not swallow this --
    a cancelled row settles to `cancelled` via a dedicated handler, never treated as a
    failure to retry."""


class StorageError(SkuaError):
    """Storage key validation or backend I/O failure."""


class ConfigError(SkuaError):
    """Configuration file / env value is invalid."""
