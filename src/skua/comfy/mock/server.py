"""FastAPI mock of the ComfyUI HTTP + WebSocket contract.

Endpoints mirror the real server: POST /prompt, GET /queue, GET /history/{id}, GET /view,
POST /interrupt, POST /free, WS /ws. Fault injection is env-driven and read per request, so
tests can flip knobs on a running server via monkeypatch.setenv. GET /_mock/free_calls is
not part of the real contract — it exists purely so a test talking to this server over a
real socket (see tests/conftest.py's `mock_server` fixture) can still observe internal
state it has no other handle on.

Semantics deliberately copied from ComfyUI master (see codex-comfyui-contract.md):
  * /history/{id} is a MAP, `{}` while unknown, HTTP 200 either way;
  * the history entry is written HISTORY_DELAY_S *after* `execution_success` is emitted,
    because the real executor emits that event before PromptQueue.task_done stores the
    result — clients must poll-until-present, and this mock proves they do;
  * a late WS connect receives only the current `status` frame, never a replay;
  * /view errors have empty bodies (404 missing, 403 subfolder escape, 400 bad type);
  * POST /prompt has no server-side dedup: by default, a caller-supplied `prompt_id` that
    was already used simply overwrites the earlier job's state and history, exactly like
    the real server (docs/reference/comfyui-api-contract.md:174) — this is why a client
    must mint a fresh id per submit attempt. Set `MOCK_STRICT_DEDUP` truthy to opt into a
    non-default, non-contract-faithful mode that instead rejects a reused id with HTTP 400
    (`error.type == "duplicate_prompt_id"`), for tests that want to catch a client bug that
    reuses ids without silently corrupting an earlier job's history.
  * `MOCK_HANG` truthy makes every submitted job block forever at the sampler node —
    no more WS progress/completion frames, and /history/{id} stays `{}` — until POST
    /interrupt arrives, at which point the job settles to a terminal `interrupted`
    status and its history entry is published (after the same `HISTORY_DELAY_S` gap as a
    normal completion). Exists for docs/superpowers/plans/2026-08-28-status-cancel.md's
    runner-level cancellation test: a real in-flight `wait()` needs a job that
    provably never finishes on its own, so the only way the test thread's `run_batch`
    call can return is via its own `cancel_event` checkpoints, not a lucky race with the
    mock's own render time. GET /_mock/interrupt_calls exposes the call count, the same
    test-only-introspection pattern as /_mock/free_calls.
"""

from __future__ import annotations

import asyncio
import os
import random
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from skua.comfy.mock.render import render_png

_SAVE_CLASS = "SaveImage"
_SAMPLER_CLASS = "KSampler"
_VIEW_TYPES = frozenset({"output", "input", "temp"})

# A deliberately tiny slice of the real /object_info surface: only what the playground's
# detail preflight reads. Enough to test the client's parsing and the warn-and-disable path
# without pretending to model every node ComfyUI ships.
_OBJECT_INFO: dict[str, dict] = {
    "UltralyticsDetectorProvider": {
        "input": {
            "required": {"model_name": [["bbox/face_yolov8m.pt", "bbox/hand_yolov8s.pt"], {}]}
        }
    }
}

#: Gap between `execution_success` and the history entry becoming visible.
HISTORY_DELAY_S = 0.1


def _rate(name: str) -> float:
    try:
        return float(os.environ.get(name, "0"))
    except ValueError:
        return 0.0


def _hit(name: str) -> bool:
    rate = _rate(name)
    if rate <= 0:
        return False
    if rate >= 1:
        return True
    return random.random() < rate


def _latency_s() -> float:
    try:
        return max(0.0, float(os.environ.get("MOCK_LATENCY_MS", "200"))) / 1000.0
    except ValueError:
        return 0.2


_TRUTHY = frozenset({"1", "true", "yes"})


def _truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUTHY


def _scalar_int(value: Any, default: int) -> int:
    """Best-effort int coercion for a node input that is supposed to be a scalar.

    A malformed graph can point a field like `seed` at a link (`[node_id, index]`) instead
    of a literal — that passes `_validate_graph` (which only checks link *shape*, not which
    fields are allowed to be links). Coercing that to int would raise and 500 the request;
    falling back to the default instead degrades gracefully, matching how the rest of the
    mock treats malformed-but-structurally-valid graphs.
    """
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int | float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return default
    return default


class _GraphInvalidError(Exception):
    """Validation failure, rendered as the real server's HTTP 400 body."""

    def __init__(
        self,
        error_type: str,
        message: str,
        details: str,
        node_errors: dict | None = None,
    ) -> None:
        self.error_type = error_type
        self.message = message
        self.details = details
        self.node_errors = node_errors or {}
        super().__init__(details)

    def as_response(self) -> JSONResponse:
        return JSONResponse(
            {
                "error": {
                    "type": self.error_type,
                    "message": self.message,
                    "details": self.details,
                    "extra_info": {},
                },
                "node_errors": self.node_errors,
            },
            status_code=400,
        )


@dataclass
class _Job:
    prompt_id: str
    client_id: str
    number: int
    graph: dict
    node_order: list[str]
    sampler_node: str
    save_node: str
    seed: int
    steps: int
    width: int
    height: int
    status: str = "pending"
    filename: str = ""
    error: str | None = None
    messages: list = field(default_factory=list)
    interrupted: asyncio.Event = field(default_factory=asyncio.Event)


@dataclass
class _State:
    jobs: dict[str, _Job] = field(default_factory=dict)
    history: dict[str, dict] = field(default_factory=dict)
    images: dict[tuple[str, str, str], bytes] = field(default_factory=dict)
    running: list[str] = field(default_factory=list)
    pending: list[str] = field(default_factory=list)
    listeners: dict[str, list[asyncio.Queue]] = field(default_factory=lambda: defaultdict(list))
    counter: int = 0
    first_seed: int | None = None
    free_calls: int = 0
    interrupt_calls: int = 0


def _node_error(node_id: str, error_type: str, message: str) -> dict:
    return {
        node_id: {
            "errors": [
                {"type": error_type, "message": message, "details": message, "extra_info": {}}
            ],
            "dependent_outputs": [],
        }
    }


def _validate_graph(graph: Any) -> tuple[str, str]:
    """Return (sampler_node_id, save_node_id) or raise _GraphInvalidError."""
    if not isinstance(graph, dict) or not graph:
        raise _GraphInvalidError(
            "prompt_no_outputs", "Prompt has no outputs", "prompt must be a non-empty object"
        )
    sampler_node = ""
    save_node = ""
    for node_id, node in graph.items():
        if not isinstance(node, dict):
            raise _GraphInvalidError(
                "invalid_prompt",
                "Cannot execute because a node is invalid",
                f"node {node_id} is not an object",
                _node_error(node_id, "invalid_prompt", "bad node"),
            )
        class_type = node.get("class_type")
        inputs = node.get("inputs")
        if not isinstance(class_type, str) or not class_type:
            raise _GraphInvalidError(
                "invalid_prompt",
                "Cannot execute because a node is missing class_type",
                f"node {node_id} has no class_type",
                _node_error(node_id, "invalid_prompt", "missing class_type"),
            )
        if not isinstance(inputs, dict):
            raise _GraphInvalidError(
                "prompt_outputs_failed_validation",
                "Prompt outputs failed validation",
                f"node {node_id} has no inputs object",
                _node_error(node_id, "required_input_missing", "missing inputs"),
            )
        for key, value in inputs.items():
            if not isinstance(value, list):
                continue
            # Real validator: links are exactly [node_id, output_index].
            if len(value) != 2 or not isinstance(value[1], int):
                raise _GraphInvalidError(
                    "prompt_outputs_failed_validation",
                    "Prompt outputs failed validation",
                    f"node {node_id}.{key} is not a [node_id, output_index] link",
                    _node_error(node_id, "bad_linked_input", f"{key} malformed link"),
                )
            if str(value[0]) not in graph:
                raise _GraphInvalidError(
                    "prompt_outputs_failed_validation",
                    "Prompt outputs failed validation",
                    f"node {node_id}.{key} links to unknown node {value[0]}",
                    _node_error(node_id, "bad_linked_input", f"{key} points at {value[0]}"),
                )
        if class_type == _SAMPLER_CLASS:
            sampler_node = node_id
        if class_type == _SAVE_CLASS:
            save_node = node_id
    if not sampler_node:
        raise _GraphInvalidError(
            "prompt_outputs_failed_validation",
            "Prompt outputs failed validation",
            f"graph has no {_SAMPLER_CLASS} node",
        )
    if not save_node:
        raise _GraphInvalidError(
            "prompt_no_outputs", "Prompt has no outputs", f"graph has no {_SAVE_CLASS} node"
        )
    return sampler_node, save_node


def _topo_order(graph: dict) -> list[str]:
    """Dependency-first node order, so `executing` frames arrive in a plausible order."""
    order: list[str] = []
    seen: set[str] = set()

    def visit(node_id: str) -> None:
        if node_id in seen:
            return
        seen.add(node_id)
        for value in graph[node_id]["inputs"].values():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[1], int):
                dependency = str(value[0])
                if dependency in graph:
                    visit(dependency)
        order.append(node_id)

    for node_id in graph:
        visit(node_id)
    return order


def _job_from_graph(graph: dict, prompt_id: str, client_id: str, number: int) -> _Job:
    sampler_node, save_node = _validate_graph(graph)
    sampler_inputs = graph[sampler_node]["inputs"]
    latent_ref = sampler_inputs.get("latent_image")
    width, height = 1024, 1024
    if isinstance(latent_ref, list) and str(latent_ref[0]) in graph:
        latent_inputs = graph[str(latent_ref[0])]["inputs"]
        width = _scalar_int(latent_inputs.get("width", width), width)
        height = _scalar_int(latent_inputs.get("height", height), height)
    return _Job(
        prompt_id=prompt_id,
        client_id=client_id,
        number=number,
        graph=graph,
        node_order=_topo_order(graph),
        sampler_node=sampler_node,
        save_node=save_node,
        seed=_scalar_int(sampler_inputs.get("seed", 0), 0),
        steps=max(1, _scalar_int(sampler_inputs.get("steps", 1), 1)),
        width=width,
        height=height,
    )


async def _broadcast(state: _State, client_id: str, message: dict) -> None:
    """Targeted event — only the submitting clientId sees it (like the real server)."""
    for queue in list(state.listeners.get(client_id, [])):
        queue.put_nowait(message)
    await asyncio.sleep(0)


async def _broadcast_all(state: _State, message: dict) -> None:
    """`status` is the one event every connected client receives."""
    for queues in list(state.listeners.values()):
        for queue in list(queues):
            queue.put_nowait(message)
    await asyncio.sleep(0)


def _status_message(state: _State, sid: str | None = None) -> dict:
    data: dict[str, Any] = {
        "status": {"exec_info": {"queue_remaining": len(state.pending) + len(state.running)}}
    }
    if sid is not None:
        data["sid"] = sid
    return {"type": "status", "data": data}


def _history_item(job: _Job) -> dict:
    outputs: dict[str, Any] = {}
    if job.status == "success":
        outputs = {
            job.save_node: {
                "images": [{"filename": job.filename, "subfolder": "", "type": "output"}]
            }
        }
    return {
        "prompt": [
            job.number,
            job.prompt_id,
            job.graph,
            {"client_id": job.client_id, "create_time": 0},
            [job.save_node],
        ],
        "outputs": outputs,
        "status": {
            "status_str": job.status,
            "completed": job.status == "success",
            "messages": job.messages,
        },
        "meta": {},
    }


async def _run_job(state: _State, job: _Job) -> None:
    """Run the job, guaranteeing a history entry even on a bug in the mock itself.

    `_execute_job` is the happy/injected-failure path from the brief. This wrapper is a
    last-resort guard: if anything in there raises unexpectedly (e.g. a fault-injection
    knob or a malformed graph field reaching somewhere it shouldn't), a poller must still
    see a terminal history entry instead of waiting forever.
    """
    try:
        await _execute_job(state, job)
    except Exception as exc:  # deliberately broad: this is the final poller-unsticking backstop
        job.status = "error"
        job.error = f"mock: unexpected {type(exc).__name__}: {exc}"
        error_data = {
            "prompt_id": job.prompt_id,
            "node_id": "",
            "node_type": "",
            "executed": [],
            "exception_message": job.error,
            "exception_type": type(exc).__name__,
            "traceback": ["mock/server.py: unexpected exception in _run_job"],
            "current_inputs": {},
            "current_outputs": {},
        }
        job.messages.append(["execution_error", error_data])
        if job.prompt_id in state.pending:
            state.pending.remove(job.prompt_id)
        if job.prompt_id in state.running:
            state.running.remove(job.prompt_id)
        state.history[job.prompt_id] = _history_item(job)
        await _broadcast_all(state, _status_message(state))


async def _execute_job(state: _State, job: _Job) -> None:
    """Emit the verified WS sequence, then publish history only after a delay."""
    state.pending.remove(job.prompt_id)
    state.running.append(job.prompt_id)
    step_delay = _latency_s() / job.steps

    await _broadcast_all(state, _status_message(state))
    job.messages.append(["execution_start", {"prompt_id": job.prompt_id, "timestamp": 0}])
    await _broadcast(
        state, job.client_id, {"type": "execution_start", "data": {"prompt_id": job.prompt_id}}
    )
    await _broadcast(
        state,
        job.client_id,
        {"type": "execution_cached", "data": {"nodes": [], "prompt_id": job.prompt_id}},
    )

    should_fail = _hit("MOCK_FAIL_RATE")
    should_hang = _truthy("MOCK_HANG")
    executed_nodes: list[str] = []
    for node_id in job.node_order:
        await _broadcast(
            state,
            job.client_id,
            {
                "type": "executing",
                "data": {
                    "node": node_id,
                    "display_node": node_id,
                    "prompt_id": job.prompt_id,
                },
            },
        )
        if node_id == job.sampler_node:
            if should_hang:
                # No further WS frames (no progress, no completion) and no history
                # entry until POST /interrupt wakes this up — forces a client to fall
                # back on its own cancellation checkpoints rather than a signal from
                # here, matching the module docstring's `MOCK_HANG` contract.
                await job.interrupted.wait()
                job.status = "interrupted"
                job.error = "mock: interrupted via POST /interrupt"
                job.messages.append(
                    ["execution_interrupted", {"prompt_id": job.prompt_id, "node_id": node_id}]
                )
                break
            for step in range(1, job.steps + 1):
                await asyncio.sleep(step_delay)
                await _broadcast(
                    state,
                    job.client_id,
                    {
                        "type": "progress",
                        "data": {
                            "value": step,
                            "max": job.steps,
                            "prompt_id": job.prompt_id,
                            "node": node_id,
                        },
                    },
                )
            if should_fail:
                job.status = "error"
                job.error = "mock: MOCK_FAIL_RATE"
                error_data = {
                    "prompt_id": job.prompt_id,
                    "node_id": node_id,
                    "node_type": job.graph[node_id]["class_type"],
                    "executed": executed_nodes,
                    "exception_message": job.error,
                    "exception_type": "MockFailure",
                    "traceback": ["mock/server.py: injected failure"],
                    "current_inputs": {},
                    "current_outputs": {},
                }
                job.messages.append(["execution_error", error_data])
                await _broadcast(
                    state, job.client_id, {"type": "execution_error", "data": error_data}
                )
                break
        if node_id == job.save_node:
            dup_of = state.first_seed if _hit("MOCK_DUP_RATE") else None
            png = await asyncio.to_thread(
                render_png,
                job.seed,
                job.width,
                job.height,
                blurry=_hit("MOCK_BLURRY_RATE"),
                no_face=_hit("MOCK_NO_FACE_RATE"),
                dup_of_seed=dup_of,
            )
            job.filename = f"ComfyUI_{job.number:05d}_.png"
            state.images[("output", "", job.filename)] = png
            await _broadcast(
                state,
                job.client_id,
                {
                    "type": "executed",
                    "data": {
                        "node": node_id,
                        "display_node": node_id,
                        "prompt_id": job.prompt_id,
                        "output": {
                            "images": [
                                {"filename": job.filename, "subfolder": "", "type": "output"}
                            ]
                        },
                    },
                },
            )
        executed_nodes.append(node_id)
    else:
        job.status = "success"
        job.messages.append(["execution_success", {"prompt_id": job.prompt_id, "timestamp": 1}])
        await _broadcast(
            state,
            job.client_id,
            {"type": "execution_success", "data": {"prompt_id": job.prompt_id}},
        )
        # Legacy-compat frame, after execution_success. Its exact position in the sequence
        # is version-sensitive on real ComfyUI servers (see codex-comfyui-contract.md); it
        # is kept here, fixed at this position, purely so clients can be tested against it.
        await _broadcast(
            state,
            job.client_id,
            {"type": "executing", "data": {"node": None, "prompt_id": job.prompt_id}},
        )

    state.running.remove(job.prompt_id)
    # The real server writes history in PromptQueue.task_done, strictly later than the
    # execution_success event. Reproduce that gap so clients cannot cheat.
    await asyncio.sleep(HISTORY_DELAY_S)
    state.history[job.prompt_id] = _history_item(job)
    await _broadcast_all(state, _status_message(state))


def create_mock_app() -> FastAPI:
    """Build a fresh mock app (fresh state) — one per test fixture, one per CLI run."""
    app = FastAPI(title="skua mock ComfyUI")
    state = _State()
    app.state.mock = state

    @app.post("/prompt")
    async def post_prompt(request: Request) -> Response:
        if _hit("MOCK_5XX_RATE"):
            return JSONResponse(
                {"error": {"type": "mock_5xx", "message": "MOCK_5XX_RATE"}}, status_code=500
            )
        try:
            body = await request.json()
        except Exception:
            body = None
        if not isinstance(body, dict):
            return _GraphInvalidError(
                "no_prompt", "No prompt provided", "request body is not valid JSON"
            ).as_response()
        graph = body.get("prompt")
        if graph is None:
            return _GraphInvalidError(
                "no_prompt", "No prompt provided", "No prompt provided"
            ).as_response()
        client_id = str(body.get("client_id") or "anonymous")
        # Current master honours a caller-supplied prompt_id; otherwise uuid4.
        prompt_id = str(body.get("prompt_id") or uuid.uuid4())
        if _truthy("MOCK_STRICT_DEDUP") and prompt_id in state.jobs:
            # Opt-in only (see module docstring): the real server has no dedup and a
            # repeated id simply overwrites, which is the default below. This knob exists
            # so a client bug that reuses ids can be caught in a test without changing the
            # mock's contract-faithful default behaviour.
            return _GraphInvalidError(
                "duplicate_prompt_id",
                "prompt_id already in use",
                f"prompt_id {prompt_id} was already submitted",
            ).as_response()
        state.counter += 1
        try:
            job = _job_from_graph(graph, prompt_id, client_id, state.counter)
        except _GraphInvalidError as exc:
            return exc.as_response()
        if state.first_seed is None:
            state.first_seed = job.seed
        # No dedup by default: a repeated prompt_id simply overwrites, exactly like the
        # real server (docs/reference/comfyui-api-contract.md), which is why a client must
        # mint a fresh id per submit attempt (RealComfyClient.submit() always does).
        state.jobs[prompt_id] = job
        state.history.pop(prompt_id, None)
        state.pending.append(prompt_id)
        asyncio.create_task(_run_job(state, job))  # noqa: RUF006 - fire and forget, mock only
        return JSONResponse({"prompt_id": prompt_id, "number": job.number, "node_errors": {}})

    @app.get("/queue")
    async def get_queue() -> dict:
        return {
            "queue_running": [[state.jobs[p].number, p] for p in state.running],
            "queue_pending": [[state.jobs[p].number, p] for p in state.pending],
        }

    @app.get("/object_info/{node_class}")
    async def get_object_info(node_class: str) -> Response:
        node = _OBJECT_INFO.get(node_class)
        if node is None:
            return JSONResponse({}, status_code=404)
        return JSONResponse({node_class: node})

    @app.get("/history/{prompt_id}")
    async def get_history(prompt_id: str) -> dict:
        """Map shape, HTTP 200 always, `{}` until task_done has written the entry."""
        item = state.history.get(prompt_id)
        return {} if item is None else {prompt_id: item}

    @app.get("/view")
    async def get_view(
        filename: str = Query(""),
        subfolder: str = Query(""),
        type: str = Query("output"),
    ) -> Response:
        # Error bodies are empty, exactly like the real FileResponse-based handler.
        if type not in _VIEW_TYPES:
            return Response(status_code=400)
        if not filename:
            # No filename to resolve is just another "missing file" (contract §3: 404).
            return Response(status_code=404)
        if ".." in subfolder or subfolder.startswith("/"):
            return Response(status_code=403)
        png = state.images.get((type, subfolder, filename))
        if png is None:
            return Response(status_code=404)
        return Response(content=png, media_type="image/png")

    @app.post("/interrupt")
    async def post_interrupt() -> Response:
        """Global interrupt, like the real server: wakes every currently-`running` job's
        `interrupted` event (only relevant to a `MOCK_HANG` job, which is the only kind
        that ever waits on it) and records the call for `GET /_mock/interrupt_calls`."""
        state.interrupt_calls += 1
        for prompt_id in list(state.running):
            job = state.jobs.get(prompt_id)
            if job is not None:
                job.interrupted.set()
        return Response(status_code=200)

    @app.post("/free")
    async def post_free() -> Response:
        """No-op like /interrupt — the mock has no checkpoint cache to actually free.
        Recorded in state so tests (which only see this server through a real socket, not
        the app object) can assert a client called it, via GET /_mock/free_calls."""
        state.free_calls += 1
        return Response(status_code=200)

    @app.get("/_mock/free_calls")
    async def get_free_calls() -> dict:
        """Test-only introspection: number of POST /free calls seen so far."""
        return {"count": state.free_calls}

    @app.get("/_mock/interrupt_calls")
    async def get_interrupt_calls() -> dict:
        """Test-only introspection: number of POST /interrupt calls seen so far."""
        return {"count": state.interrupt_calls}

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket, clientId: str = "") -> None:  # noqa: N803
        await websocket.accept()
        if _truthy("MOCK_DROP_WS"):
            # A clean close handshake (websocket.close()) is a graceful close as far as
            # websocket-client is concerned — recv() just returns "". Returning here without
            # closing makes uvicorn abort the connection at the transport level instead, which
            # is what actually makes the client's recv() raise, matching "closes immediately".
            return
        queue: asyncio.Queue = asyncio.Queue()
        state.listeners[clientId].append(queue)
        # A late connect gets the current status and nothing else — no replay.
        await websocket.send_json(_status_message(state, sid=clientId))
        try:
            while True:
                recv_task = asyncio.create_task(websocket.receive_text())
                send_task = asyncio.create_task(queue.get())
                done, pending = await asyncio.wait(
                    {recv_task, send_task}, return_when=asyncio.FIRST_COMPLETED
                )
                for task in pending:
                    task.cancel()
                if recv_task in done:
                    recv_task.result()  # raises WebSocketDisconnect when the peer goes away
                    continue
                await websocket.send_json(send_task.result())
        except (WebSocketDisconnect, RuntimeError, asyncio.CancelledError):
            return
        finally:
            listeners = state.listeners.get(clientId, [])
            if queue in listeners:
                listeners.remove(queue)

    return app
