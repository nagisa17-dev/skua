"""Real ComfyUI client: httpx for REST, websocket-client for progress, /history for truth.

Completion is *always* confirmed by GET /history, and never assumed to be available at
signal time: the real executor emits `execution_success` before `PromptQueue.task_done`
writes the history entry, so a WS event (`execution_success`, `executing{node: null}` or
`execution_error`) only means "start polling". `/history/{id}` answers with a map — `{}`
means "not yet", never "failed", and never 404. If the socket never opens, drops, or goes
quiet for `stall_timeout_s`, the loop degrades to polling and still finishes.
"""

from __future__ import annotations

import contextlib
import json
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from types import TracebackType
from typing import Any, Self

import httpx
from tenacity import (
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)
from websocket import WebSocket, WebSocketException, WebSocketTimeoutException, create_connection

from skua.comfy.client import HistoryEntry, OutputRef, Progress
from skua.config import ComfyConfig
from skua.errors import ComfyError, GenerationCancelled
from skua.logging import get_logger

log = get_logger(__name__)

# Cap on the prompt_id -> client_id bookkeeping map (see RealComfyClient.__init__): a
# long-running pipeline process submits far more jobs than fit in memory forever, so the
# map is bounded and evicts its oldest entry on insert once full.
_MAX_CLIENT_IDS = 1024

# Transport failures that provably happened before the server could have seen the
# request — safe to retry with a fresh prompt_id. Any other httpx.TransportError (most
# notably ReadTimeout) means the request was sent and the outcome is unknown: retrying
# that could double-submit, so submit() treats it as a terminal, indeterminate failure.
_PRE_SEND_TRANSPORT_ERRORS: tuple[type[Exception], ...] = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
)

# 502/503/504 are the codes a reverse proxy or load balancer in front of ComfyUI emits on
# its *own* behalf (bad gateway / unavailable / gateway timeout) — they say nothing about
# whether the request ever reached ComfyUI's own /prompt handler, so, like ReadTimeout,
# they carry the same double-submit hazard and are never retried.
_GATEWAY_STATUS_CODES = frozenset({502, 503, 504})


class _RetryableStatusError(Exception):
    """Internal marker: a direct-ComfyUI 5xx (not a gateway code) that tenacity should retry.

    A 5xx from ComfyUI's own request handler (typically 500) proves the handler itself
    raised while processing the request it received — it is a definite answer, just a
    failing one, so retrying with a fresh prompt_id is safe.
    """

    def __init__(self, status: int) -> None:
        self.status = status
        super().__init__(f"HTTP {status}")


class _IndeterminateStatusError(Exception):
    """Internal marker: a gateway 5xx (502/503/504) — never retried, see _GATEWAY_STATUS_CODES."""

    def __init__(self, status: int) -> None:
        self.status = status
        super().__init__(f"HTTP {status}")


class RealComfyClient:
    """Sync client. One instance per pipeline run; `max_inflight` is enforced by callers."""

    def __init__(self, base_url: str, cfg: ComfyConfig) -> None:
        self.base_url = base_url.rstrip("/")
        self._cfg = cfg
        self._http = httpx.Client(base_url=self.base_url, timeout=cfg.submit_timeout_s)
        # The server routes WS broadcasts by the `client_id` sent in POST /prompt, not by
        # prompt_id — but `wait()` only receives prompt_id (see ComfyClient Protocol), so we
        # remember the mapping made at submit() time to open the right WS subscription.
        # Bounded (see _MAX_CLIENT_IDS) and never popped by wait() itself — a runner-level
        # retry may call wait() more than once for the same prompt_id.
        self._client_ids: OrderedDict[str, str] = OrderedDict()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()
        self._client_ids.clear()

    # ----------------------------------------------------------------- health
    def health(self) -> bool:
        """True when the server answers /queue. Present on real ComfyUI and the mock."""
        try:
            response = self._http.get("/queue", timeout=self._cfg.submit_timeout_s)
        except httpx.HTTPError:
            return False
        return response.status_code == 200

    # ----------------------------------------------------------------- submit
    def submit(self, workflow: dict[str, Any], client_id: str) -> str:
        """POST /prompt and return the authoritative prompt_id.

        A uuid4 is minted client-side and sent in the body: current ComfyUI master honours
        it, which makes crash-resume possible. Older builds ignore it, so the **response**
        value is what we return. A fresh id is minted for every attempt — the server has no
        dedup, and reusing an id lets a retried job overwrite the earlier one's history.

        Retries are restricted to failures that provably happened *before* the request
        reached the server, or that ComfyUI itself definitely answered:
          * `httpx.ConnectError`/`httpx.ConnectTimeout` — the TCP/TLS handshake never
            completed, so nothing was enqueued.
          * A direct-ComfyUI 5xx response, i.e. any 5xx *other than* 502/503/504 (most
            commonly 500) — ComfyUI's own request handler received the request and raised
            while processing it. That is a definite, if failing, answer: the request was
            never enqueued, so retrying with a fresh prompt_id is safe.
        Everything else is treated as indeterminate and is never retried, because retrying
        could double-submit a prompt that was, in fact, already accepted:
          * 502/503/504 — the codes a reverse proxy or load balancer in front of ComfyUI
            emits on its *own* behalf. They prove nothing about whether the request ever
            reached ComfyUI's `/prompt` handler.
          * Any other transport error — most importantly `httpx.ReadTimeout` — meaning the
            request was sent and we simply never saw the response.
        A 4xx is a validation verdict and is never retried either. In every non-retried
        case `ComfyError` is raised (flagging the gateway/transport cases as indeterminate),
        and once any response has been received the caller must poll /history instead of
        re-POSTing.

        `client_id` MUST be unique per submit() call to get per-job WS progress out of
        `wait()`. The real server keys its WS broadcast routing by `client_id`, and opening
        a second `/ws?clientId=...` connection with the same id evicts the socket already
        registered for it — so reusing a `client_id` across concurrent jobs makes earlier
        waiters silently degrade to /history polling (still correct, just no progress
        callbacks) once a later submit's WS connection steals their socket.
        """
        retrying = Retrying(
            stop=stop_after_attempt(max(1, self._cfg.retries)),
            wait=wait_exponential_jitter(initial=0.2, max=2.0),
            retry=retry_if_exception_type((*_PRE_SEND_TRANSPORT_ERRORS, _RetryableStatusError)),
            reraise=True,
        )
        try:
            for attempt in retrying:
                with attempt:
                    payload = {
                        "prompt": workflow,
                        "client_id": client_id,
                        "prompt_id": str(uuid.uuid4()),
                    }
                    response = self._http.post(
                        "/prompt", json=payload, timeout=self._cfg.submit_timeout_s
                    )
                    if response.status_code in _GATEWAY_STATUS_CODES:
                        raise _IndeterminateStatusError(response.status_code)
                    if response.status_code >= 500:
                        raise _RetryableStatusError(response.status_code)
                    if response.status_code >= 400:
                        raise ComfyError(
                            f"submit rejected: HTTP {response.status_code} {response.text[:300]}"
                        )
                    try:
                        data = response.json()
                    except json.JSONDecodeError as exc:
                        raise ComfyError(f"submit response is not valid JSON: {exc}") from exc
        except _RetryableStatusError as exc:
            raise ComfyError(
                f"submit failed after {self._cfg.retries} attempt(s): HTTP {exc.status}"
            ) from exc
        except _IndeterminateStatusError as exc:
            raise ComfyError(
                f"submit outcome indeterminate: gateway responded HTTP {exc.status}, which"
                " proves nothing about whether ComfyUI's own /prompt handler ever saw the"
                " request; not retried, reconcile via attempts/max_attempts rather than"
                " re-submitting"
            ) from exc
        except _PRE_SEND_TRANSPORT_ERRORS as exc:
            raise ComfyError(f"submit failed: could not reach server: {exc}") from exc
        except httpx.TransportError as exc:
            raise ComfyError(
                "submit outcome indeterminate: a transport error occurred after the request"
                f" may have reached the server ({exc}); the prompt may already be enqueued —"
                " not retried, reconcile via attempts/max_attempts rather than re-submitting"
            ) from exc

        prompt_id = data.get("prompt_id")
        if not isinstance(prompt_id, str) or not prompt_id:
            raise ComfyError(f"submit response has no prompt_id: {data!r}")
        self._client_ids[prompt_id] = client_id
        if len(self._client_ids) > _MAX_CLIENT_IDS:
            self._client_ids.popitem(last=False)  # evict the oldest entry
        log.debug("submitted", prompt_id=prompt_id, client_id=client_id)
        return prompt_id

    # ------------------------------------------------------------------- wait
    def wait(
        self,
        prompt_id: str,
        *,
        timeout_s: float,
        on_progress: Callable[[Progress], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> HistoryEntry:
        """See also `cancel_event`: checked at the top of every loop iteration below --
        i.e. every bounded poll/WS-recv boundary, never just once at entry -- so a hung
        job (no progress, no completion) still exits within roughly one `poll_interval_s`
        instead of riding out the full `timeout_s` (docs/superpowers/plans/
        2026-08-28-status-cancel.md decision 5). When it fires, `self.interrupt()` is
        called best-effort (decision 6: the worker thread already knows the in-flight
        job, no new endpoint needed) and `GenerationCancelled` is raised -- a sibling of
        `ComfyError`, so callers must not treat it as a job failure.
        """
        deadline = time.monotonic() + timeout_s
        entry = self._history(
            prompt_id, timeout_s=self._clamp(self._cfg.submit_timeout_s, timeout_s)
        )
        if entry is not None:
            return entry  # already finished before we started watching

        remaining = deadline - time.monotonic()
        socket = self._open_ws(
            prompt_id, connect_timeout_s=self._clamp(self._cfg.poll_interval_s, remaining)
        )
        last_message = time.monotonic()
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    self.interrupt()
                    raise GenerationCancelled(f"cancelled while waiting for prompt {prompt_id}")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                if socket is None:
                    # No socket: plain polling.
                    time.sleep(self._clamp(self._cfg.poll_interval_s, remaining))
                    remaining = deadline - time.monotonic()
                    entry = self._history(
                        prompt_id, timeout_s=self._clamp(self._cfg.submit_timeout_s, remaining)
                    )
                    if entry is not None:
                        return entry
                    continue

                socket.settimeout(self._clamp(self._cfg.poll_interval_s, remaining))
                raw = self._recv(socket)
                if raw is _CLOSED:
                    log.warning("ws closed, falling back to polling", prompt_id=prompt_id)
                    socket = None
                    continue
                if raw is None:
                    # Idle tick: poll anyway, then check whether the socket has gone quiet.
                    remaining = deadline - time.monotonic()
                    entry = self._history(
                        prompt_id, timeout_s=self._clamp(self._cfg.submit_timeout_s, remaining)
                    )
                    if entry is not None:
                        return entry
                    if time.monotonic() - last_message > self._cfg.stall_timeout_s:
                        log.warning("ws stalled, falling back to polling", prompt_id=prompt_id)
                        self._close_ws(socket)
                        socket = None
                    continue

                last_message = time.monotonic()
                if self._handle_message(raw, prompt_id, on_progress):
                    # Completion SIGNAL only. The server writes history in task_done,
                    # strictly after emitting the event, so poll until it shows up.
                    return self._poll_history(prompt_id, deadline)
        finally:
            if socket is not None:
                self._close_ws(socket)
        raise ComfyError(f"timeout after {timeout_s}s waiting for prompt {prompt_id}")

    @staticmethod
    def _clamp(base: float, remaining: float) -> float:
        """Never wait past `remaining`, and never hand httpx/the socket a non-positive value.

        Used for every blocking call inside `wait()`'s loop (poll sleeps, `_history()`
        requests, the WS recv timeout) so none of them can overrun the caller's `timeout_s`
        by more than one already-clamped interval.
        """
        return max(0.001, min(base, remaining))

    def _poll_history(self, prompt_id: str, deadline: float) -> HistoryEntry:
        """Poll /history until the prompt_id appears in the returned map."""
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            entry = self._history(
                prompt_id, timeout_s=self._clamp(self._cfg.submit_timeout_s, remaining)
            )
            if entry is not None:
                return entry
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(self._clamp(self._cfg.poll_interval_s, remaining))
        raise ComfyError(
            f"timeout: completion was signalled for prompt {prompt_id}"
            " but /history never returned it"
        )

    def _open_ws(
        self, prompt_id: str, *, connect_timeout_s: float | None = None
    ) -> WebSocket | None:
        # Broadcasts are keyed by the client_id sent at submit() time, not by prompt_id.
        ws_client_id = self._client_ids.get(prompt_id)
        if ws_client_id is None:
            log.warning(
                "no client_id recorded for prompt, progress will degrade to polling",
                prompt_id=prompt_id,
            )
            ws_client_id = prompt_id
        timeout = connect_timeout_s if connect_timeout_s is not None else self._cfg.poll_interval_s
        url = self.base_url.replace("https://", "wss://").replace("http://", "ws://")
        try:
            socket = create_connection(f"{url}/ws?clientId={ws_client_id}", timeout=timeout)
        except (WebSocketException, OSError) as exc:
            log.warning("ws connect failed, polling only", error=str(exc))
            return None
        socket.settimeout(timeout)
        return socket  # type: ignore[no-any-return]  # websocket-client ships no stubs

    def _close_ws(self, socket: WebSocket) -> None:
        with contextlib.suppress(WebSocketException, OSError):  # pragma: no cover - best effort
            socket.close()

    def _recv(self, socket: WebSocket) -> Any:
        """One frame, `None` on idle timeout, `_CLOSED` when the socket is gone.

        A clean close handshake surfaces to websocket-client as `recv()` returning a falsy
        value (`""` or `b""`), not an exception — treat that the same as `_CLOSED` so we
        fall back to polling instead of treating an empty frame as a live message.
        """
        try:
            raw = socket.recv()
        except WebSocketTimeoutException:
            return None
        except (WebSocketException, OSError, ValueError):
            return _CLOSED
        if not raw:
            return _CLOSED
        return raw

    def _handle_message(
        self,
        raw: Any,
        prompt_id: str,
        on_progress: Callable[[Progress], None] | None,
    ) -> bool:
        """Return True when the message is a completion signal.

        The three signals, per the verified event table: `execution_success` (current),
        `executing{node: null}` (legacy) and `execution_error`. `executed` is *not* one —
        it fires per output node while the job is still finishing.
        """
        if isinstance(raw, bytes | bytearray):
            return False  # binary preview frames (PREVIEW_IMAGE), not our concern
        try:
            message = json.loads(raw)
        except (TypeError, ValueError):
            return False
        if not isinstance(message, dict):
            return False
        kind = message.get("type")
        data = message.get("data") or {}
        if data.get("prompt_id") not in (None, prompt_id):
            return False
        if kind == "progress" and on_progress is not None:
            on_progress(
                Progress(
                    value=int(data.get("value", 0)),
                    max=int(data.get("max", 0)),
                    node=data.get("node"),
                )
            )
            return False
        if kind in {"execution_success", "execution_error", "execution_interrupted"}:
            return True
        return kind == "executing" and data.get("node") is None

    # ---------------------------------------------------------------- history
    def _history(self, prompt_id: str, *, timeout_s: float | None = None) -> HistoryEntry | None:
        """One /history poll. `None` means "not there yet", never "failed".

        The endpoint answers HTTP 200 with a map keyed by prompt_id — `{}` while the job is
        queued, running, or finished-but-not-yet-recorded. There is no 404 to branch on.
        `timeout_s` lets `wait()` clamp this call to its remaining deadline; it defaults to
        `submit_timeout_s` for standalone callers.

        Once the id *does* appear in the map, its `status` block is required to be well
        formed — the verified protocol guarantees history is only ever written by
        `task_done` after the job has a definite outcome, so a record present without a
        readable `status_str` (or with a malformed `outputs` shape) means the server or the
        wire format disagrees with our assumptions, not that the job merely "succeeded" by
        default. That is raised as `ComfyError`, never silently coerced to `"success"`.
        """
        try:
            response = self._http.get(
                f"/history/{prompt_id}",
                timeout=timeout_s if timeout_s is not None else self._cfg.submit_timeout_s,
            )
        except httpx.HTTPError as exc:
            log.warning("history poll failed", prompt_id=prompt_id, error=str(exc))
            return None
        if response.status_code != 200:
            return None
        try:
            payload = response.json()
        except ValueError:
            return None
        record = payload.get(prompt_id) if isinstance(payload, dict) else None
        if not isinstance(record, dict):
            return None

        status_block = record.get("status")
        if not isinstance(status_block, dict) or "status_str" not in status_block:
            raise ComfyError(
                f"malformed history entry for prompt {prompt_id}: missing/invalid `status`"
                f" block ({status_block!r})"
            )
        status_str = str(status_block["status_str"])
        messages = list(status_block.get("messages") or [])

        outputs_block = record.get("outputs")
        if outputs_block is not None and not isinstance(outputs_block, dict):
            raise ComfyError(
                f"malformed history entry for prompt {prompt_id}: `outputs` is not a mapping"
                f" ({outputs_block!r})"
            )
        outputs: list[OutputRef] = []
        for node_output in (outputs_block or {}).values():
            if node_output is None:
                continue
            if not isinstance(node_output, dict):
                raise ComfyError(
                    f"malformed history entry for prompt {prompt_id}: a node's output entry"
                    f" is not a mapping ({node_output!r})"
                )
            for image in node_output.get("images", []):
                if not isinstance(image, dict) or "filename" not in image:
                    raise ComfyError(
                        f"malformed history entry for prompt {prompt_id}: image ref missing"
                        f" `filename` ({image!r})"
                    )
                outputs.append(
                    OutputRef(
                        filename=str(image["filename"]),
                        subfolder=str(image.get("subfolder", "")),
                        type=str(image.get("type", "output")),
                    )
                )
        if status_str != "success":
            log.warning("job reported failure", prompt_id=prompt_id, messages=messages)
        return HistoryEntry(
            prompt_id=prompt_id, outputs=outputs, status=status_str, messages=messages
        )

    # ----------------------------------------------------------------- output
    def fetch_output(self, ref: OutputRef) -> bytes:
        try:
            response = self._http.get(
                "/view",
                params={
                    "filename": ref.filename,
                    "subfolder": ref.subfolder,
                    "type": ref.type,
                },
                timeout=self._cfg.job_timeout_s,
            )
        except httpx.HTTPError as exc:
            raise ComfyError(f"fetch_output failed for {ref.filename}: {exc}") from exc
        if response.status_code != 200:
            raise ComfyError(f"fetch_output failed for {ref.filename}: HTTP {response.status_code}")
        return response.content

    def interrupt(self) -> None:
        """Best effort — a server without /interrupt must not break the pipeline."""
        try:
            self._http.post("/interrupt", timeout=self._cfg.submit_timeout_s)
        except httpx.HTTPError as exc:  # pragma: no cover - network dependent
            log.warning("interrupt failed", error=str(exc))

    # ------------------------------------------------------------ free_memory
    def free_memory(self, unload_models: bool = True) -> bool:
        """POST /free — best effort, never raises.

        ComfyUI never evicts a checkpoint it has loaded on its own; every distinct model a
        long-running process cycles through stays resident until something explicitly asks
        it to let go (see CLAUDE.md: cycling 5 SDXL models over days saturated 30GB of
        swap). This is the callers' hook for "asks it to let go" — a caller unsure whether
        the server has ever seen /free (older builds, a misconfigured proxy) must be able
        to call this unconditionally without risking the run itself, so any failure is
        swallowed and logged rather than propagated. Returns True only on a 2xx response.
        """
        try:
            response = self._http.post(
                "/free",
                json={"unload_models": unload_models, "free_memory": True},
                timeout=self._cfg.submit_timeout_s,
            )
        except httpx.HTTPError as exc:  # pragma: no cover - network dependent
            log.warning("free_memory failed", error=str(exc))
            return False
        if 200 <= response.status_code < 300:
            return True
        log.warning("free_memory failed", status=response.status_code)
        return False

    # ----------------------------------------------------------- object_info
    def enum_options(self, node_class: str, input_name: str) -> list[str] | None:
        """One input's enum list from GET /object_info/{node_class} — best effort.

        `None` means "could not find out": the server is unreachable, the node class is not
        installed, the input does not exist, or the payload is not shaped the way current
        ComfyUI shapes it. Callers use this for *diagnostics* (is this detector file
        actually installed?), so a None must degrade into "warn and disable the optional
        feature", never into a failed boot — a false negative costs an optional toggle, a
        raised exception costs the whole playground.

        Payload shape: {node_class: {"input": {"required": {input_name: [[...enum...], {}]}}}}
        """
        try:
            response = self._http.get(
                f"/object_info/{node_class}", timeout=self._cfg.submit_timeout_s
            )
        except httpx.HTTPError as exc:
            log.warning("object_info failed", node_class=node_class, error=str(exc))
            return None
        if response.status_code != 200:
            return None
        try:
            payload = response.json()
        except json.JSONDecodeError:
            return None
        if not isinstance(payload, dict):
            return None
        node = payload.get(node_class)
        if not isinstance(node, dict):
            return None
        groups = node.get("input")
        if not isinstance(groups, dict):
            return None
        for group in ("required", "optional"):
            spec = groups.get(group)
            if not isinstance(spec, dict) or input_name not in spec:
                continue
            entry = spec[input_name]
            if isinstance(entry, list) and entry and isinstance(entry[0], list):
                return [str(option) for option in entry[0]]
        return None


class _Closed:
    """Sentinel type for a dead socket."""


_CLOSED = _Closed()
