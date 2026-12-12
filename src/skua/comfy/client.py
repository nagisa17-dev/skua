"""The ComfyUI client contract. `RealComfyClient` and any future fake both satisfy it."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class Progress:
    value: int
    max: int
    node: str | None


@dataclass(frozen=True, slots=True)
class OutputRef:
    filename: str
    subfolder: str
    type: str


@dataclass(frozen=True, slots=True)
class HistoryEntry:
    """A completed job as reported by GET /history/{prompt_id}.

    `status` is "success" or "error"; a runtime failure only ever shows up here (and on
    the WebSocket), never in the HTTP status of POST /prompt. `messages` is the raw
    `status.messages` list — `[["execution_start", {...}], ["execution_error", {...}]]` —
    kept so the caller can record why a job failed.
    """

    prompt_id: str
    outputs: list[OutputRef]
    status: str  # "success" | "error"
    messages: list[Any] = field(default_factory=list)


class ComfyClient(Protocol):
    def health(self) -> bool: ...

    def submit(self, workflow: dict[str, Any], client_id: str) -> str: ...

    def wait(
        self,
        prompt_id: str,
        *,
        timeout_s: float,
        on_progress: Callable[[Progress], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> HistoryEntry: ...

    def fetch_output(self, ref: OutputRef) -> bytes: ...

    def interrupt(self) -> None: ...

    def free_memory(self, unload_models: bool = True) -> bool: ...
