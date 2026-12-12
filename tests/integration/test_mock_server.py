from __future__ import annotations

import io
import json

import httpx
import pytest
from PIL import Image
from websocket import create_connection

from skua.comfy.workflow import LoraSpec, RenderParams, load_template

PARAMS = RenderParams(
    prompt="char01, 1girl, solo",
    negative_prompt="lowres",
    seed=1234571,
    steps=4,
    cfg=6.0,
    sampler="dpmpp_2m",
    scheduler="karras",
    width=256,
    height=256,
    model="juggernautXL_v9.safetensors",
    filename_prefix="batch/0007",
    loras=[LoraSpec("char01_lora.safetensors", 0.8)],
)


@pytest.fixture
def graph():
    return load_template("sdxl_txt2img").render(PARAMS)


def _submit(base_url: str, graph: dict, client_id: str = "test-client", **body: object) -> str:
    payload = {"prompt": graph, "client_id": client_id, **body}
    response = httpx.post(f"{base_url}/prompt", json=payload, timeout=10)
    response.raise_for_status()
    return str(response.json()["prompt_id"])


def _await_history(base_url: str, prompt_id: str, timeout: float = 20.0) -> dict:
    """Poll until the id appears in the history MAP — it is never there immediately."""
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        data = httpx.get(f"{base_url}/history/{prompt_id}", timeout=10).json()
        assert isinstance(data, dict)
        if prompt_id in data:
            return dict(data[prompt_id])
        assert data == {}, "history must be {} until the entry is written"
        time.sleep(0.05)
    raise AssertionError(f"history never completed for {prompt_id}")


def test_submit_history_view_roundtrip(mock_server, mock_knobs, graph):
    mock_knobs(MOCK_LATENCY_MS=50)
    prompt_id = _submit(mock_server, graph)
    assert prompt_id

    entry = _await_history(mock_server, prompt_id)
    assert entry["status"]["status_str"] == "success"
    assert entry["status"]["completed"] is True
    assert isinstance(entry["prompt"], list)
    images = entry["outputs"]["9"]["images"]
    assert len(images) == 1
    assert set(images[0]) == {"filename", "subfolder", "type"}
    assert images[0]["type"] == "output"

    view = httpx.get(f"{mock_server}/view", params=images[0], timeout=10)
    assert view.status_code == 200
    assert view.headers["content-type"] == "image/png"
    assert view.content[:8] == b"\x89PNG\r\n\x1a\n"
    assert Image.open(io.BytesIO(view.content)).size == (256, 256)


def test_prompt_response_shape_and_caller_supplied_prompt_id(mock_server, mock_knobs, graph):
    mock_knobs(MOCK_LATENCY_MS=10)
    response = httpx.post(
        f"{mock_server}/prompt",
        json={"prompt": graph, "client_id": "c", "prompt_id": "caller-chosen-id"},
        timeout=10,
    )
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"prompt_id", "number", "node_errors"}
    assert body["prompt_id"] == "caller-chosen-id"  # master honours the caller's id
    assert isinstance(body["number"], int)
    assert body["node_errors"] == {}
    assert _await_history(mock_server, "caller-chosen-id")["status"]["status_str"] == "success"


def test_duplicate_caller_supplied_prompt_id_overwrites_by_default(mock_server, mock_knobs, graph):
    """Contract-faithful default: no server-side dedup, a reused id simply overwrites
    (docs/reference/comfyui-api-contract.md:174) — this is why a real client must mint a
    fresh id per submit attempt, not something the mock enforces on its behalf."""
    mock_knobs(MOCK_LATENCY_MS=10)
    first = httpx.post(
        f"{mock_server}/prompt",
        json={"prompt": graph, "client_id": "c", "prompt_id": "dup-id"},
        timeout=10,
    )
    assert first.status_code == 200

    dup = httpx.post(
        f"{mock_server}/prompt",
        json={"prompt": graph, "client_id": "c", "prompt_id": "dup-id"},
        timeout=10,
    )
    assert dup.status_code == 200
    assert dup.json()["prompt_id"] == "dup-id"

    entry = _await_history(mock_server, "dup-id")
    assert entry["status"]["status_str"] == "success"


def test_strict_dedup_knob_rejects_a_reused_prompt_id(mock_server, mock_knobs, monkeypatch, graph):
    """Opt-in only: MOCK_STRICT_DEDUP=1 makes a reused id a loud 400 instead of an
    overwrite, for tests that want to catch a client bug that reuses ids."""
    mock_knobs(MOCK_LATENCY_MS=10)
    monkeypatch.setenv("MOCK_STRICT_DEDUP", "1")

    first = httpx.post(
        f"{mock_server}/prompt",
        json={"prompt": graph, "client_id": "c", "prompt_id": "strict-dup-id"},
        timeout=10,
    )
    assert first.status_code == 200

    dup = httpx.post(
        f"{mock_server}/prompt",
        json={"prompt": graph, "client_id": "c", "prompt_id": "strict-dup-id"},
        timeout=10,
    )
    assert dup.status_code == 400
    body = dup.json()
    assert set(body["error"]) == {"type", "message", "details", "extra_info"}
    assert body["error"]["type"] == "duplicate_prompt_id"
    assert isinstance(body["node_errors"], dict)

    # The first job's history is untouched by the rejected duplicate.
    entry = _await_history(mock_server, "strict-dup-id")
    assert entry["status"]["status_str"] == "success"


def test_prompt_id_is_generated_when_absent(mock_server, mock_knobs, graph):
    mock_knobs(MOCK_LATENCY_MS=10)
    first = _submit(mock_server, graph)
    second = _submit(mock_server, graph)
    assert first != second
    assert len(first) == 36  # uuid4


def test_history_appears_only_after_execution_success(mock_server, mock_knobs, graph):
    """The real server emits execution_success before task_done writes history."""
    import time

    mock_knobs(MOCK_LATENCY_MS=200)
    base = mock_server.replace("http://", "ws://")
    ws = create_connection(f"{base}/ws?clientId=delayed", timeout=20)
    try:
        prompt_id = _submit(mock_server, graph, client_id="delayed")
        for _ in range(60):
            message = json.loads(ws.recv())
            if message["type"] == "execution_success":
                break
        else:  # pragma: no cover - would mean the mock never finished
            raise AssertionError("no execution_success received")

        # At signal time the history entry does not exist yet.
        assert httpx.get(f"{mock_server}/history/{prompt_id}", timeout=10).json() == {}

        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            data = httpx.get(f"{mock_server}/history/{prompt_id}", timeout=10).json()
            if prompt_id in data:
                return
            time.sleep(0.02)
        raise AssertionError("history never appeared after execution_success")
    finally:
        ws.close()


def test_view_bytes_are_deterministic_for_the_same_seed(mock_server, mock_knobs, graph):
    mock_knobs(MOCK_LATENCY_MS=10)
    payloads = []
    for _ in range(2):
        prompt_id = _submit(mock_server, graph)
        entry = _await_history(mock_server, prompt_id)
        ref = entry["outputs"]["9"]["images"][0]
        payloads.append(httpx.get(f"{mock_server}/view", params=ref, timeout=10).content)
    assert payloads[0] == payloads[1]


def test_queue_endpoint_shape(mock_server, mock_knobs):
    data = httpx.get(f"{mock_server}/queue", timeout=10).json()
    assert set(data) == {"queue_running", "queue_pending"}
    assert isinstance(data["queue_running"], list)


def test_free_endpoint_is_a_no_op_that_counts_calls(mock_server):
    """POST /free mirrors /interrupt: 200, no body semantics -- but the mock records the
    call count so a real-socket client test (RealComfyClient.free_memory has no other way
    to observe the mock's internal state) can assert on it."""
    before = httpx.get(f"{mock_server}/_mock/free_calls", timeout=10).json()
    assert before == {"count": 0}

    response = httpx.post(
        f"{mock_server}/free", json={"unload_models": True, "free_memory": True}, timeout=10
    )
    assert response.status_code == 200

    after = httpx.get(f"{mock_server}/_mock/free_calls", timeout=10).json()
    assert after == {"count": 1}


def test_history_of_unknown_prompt_is_an_empty_map_with_status_200(mock_server):
    response = httpx.get(f"{mock_server}/history/nope", timeout=10)
    assert response.status_code == 200  # never 404
    assert response.json() == {}  # map shape, empty


def test_view_errors_have_empty_bodies(mock_server):
    missing = httpx.get(
        f"{mock_server}/view",
        params={"filename": "nope.png", "subfolder": "", "type": "output"},
        timeout=10,
    )
    assert missing.status_code == 404
    assert missing.content == b""

    blank_filename = httpx.get(
        f"{mock_server}/view",
        params={"filename": "", "subfolder": "", "type": "output"},
        timeout=10,
    )
    assert blank_filename.status_code == 404  # contract §3: missing file -> 404, not 400
    assert blank_filename.content == b""

    escape = httpx.get(
        f"{mock_server}/view",
        params={"filename": "a.png", "subfolder": "../..", "type": "output"},
        timeout=10,
    )
    assert escape.status_code == 403
    assert escape.content == b""

    bad_type = httpx.get(
        f"{mock_server}/view",
        params={"filename": "a.png", "subfolder": "", "type": "nonsense"},
        timeout=10,
    )
    assert bad_type.status_code == 400
    assert bad_type.content == b""


@pytest.mark.parametrize(
    "bad_graph",
    [
        {},
        {"1": {"inputs": {}}},
        {"1": {"class_type": "KSampler"}},
        {"1": {"class_type": "KSampler", "inputs": {"model": ["99", 0]}}},
        {"1": {"class_type": "KSampler", "inputs": {"model": ["1", 0, 3]}}},
        {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {}}},
    ],
)
def test_prompt_rejects_malformed_graphs(mock_server, bad_graph):
    response = httpx.post(
        f"{mock_server}/prompt", json={"prompt": bad_graph, "client_id": "c"}, timeout=10
    )
    assert response.status_code == 400
    body = response.json()
    assert set(body["error"]) == {"type", "message", "details", "extra_info"}
    assert isinstance(body["error"]["type"], str) and body["error"]["type"]
    assert body["error"]["extra_info"] == {}
    assert isinstance(body["node_errors"], dict)


def test_missing_prompt_field_is_a_no_prompt_error(mock_server):
    response = httpx.post(f"{mock_server}/prompt", json={"client_id": "c"}, timeout=10)
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "no_prompt"


def test_malformed_json_body_is_a_no_prompt_error_not_500(mock_server):
    response = httpx.post(
        f"{mock_server}/prompt",
        content=b"not json {",
        headers={"content-type": "application/json"},
        timeout=10,
    )
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "no_prompt"


def test_seed_as_a_link_falls_back_to_a_default_instead_of_500(mock_server, mock_knobs, graph):
    """A malformed-but-structurally-valid graph (seed pointed at a link) must not 500."""
    mock_knobs(MOCK_LATENCY_MS=10)
    graph["3"]["inputs"]["seed"] = ["4", 0]
    prompt_id = _submit(mock_server, graph)
    entry = _await_history(mock_server, prompt_id)
    assert entry["status"]["status_str"] == "success"


def test_unexpected_exception_in_job_still_publishes_error_history(
    mock_server, mock_knobs, graph, monkeypatch
):
    """A bug deep in job execution must never leave a poller waiting forever."""
    import skua.comfy.mock.server as server_mod

    def _boom(*args: object, **kwargs: object) -> bytes:
        raise RuntimeError("boom")

    monkeypatch.setattr(server_mod, "render_png", _boom)
    mock_knobs(MOCK_LATENCY_MS=10)
    prompt_id = _submit(mock_server, graph)
    entry = _await_history(mock_server, prompt_id)
    assert entry["status"]["status_str"] == "error"
    assert entry["status"]["completed"] is False
    assert entry["status"]["messages"][-1][0] == "execution_error"


def test_5xx_rate_makes_every_submit_fail(mock_server, mock_knobs, graph):
    mock_knobs(MOCK_5XX_RATE=1.0)
    for _ in range(3):
        response = httpx.post(
            f"{mock_server}/prompt", json={"prompt": graph, "client_id": "c"}, timeout=10
        )
        assert response.status_code == 500


def test_fail_rate_produces_an_error_history_entry(mock_server, mock_knobs, graph):
    mock_knobs(MOCK_FAIL_RATE=1.0, MOCK_LATENCY_MS=10)
    prompt_id = _submit(mock_server, graph)
    entry = _await_history(mock_server, prompt_id)
    assert entry["status"]["status_str"] == "error"
    assert entry["status"]["completed"] is False
    assert entry["outputs"] == {}
    assert entry["status"]["messages"][-1][0] == "execution_error"


def test_websocket_message_sequence(mock_server, mock_knobs, graph):
    """Verified real order: status, execution_start, execution_cached, executing,
    progress*, executed, execution_success, executing{node: null}, status."""
    mock_knobs(MOCK_LATENCY_MS=800)
    base = mock_server.replace("http://", "ws://")
    ws = create_connection(f"{base}/ws?clientId=seq-client", timeout=20)
    try:
        assert json.loads(ws.recv())["type"] == "status"  # targeted frame on connect
        prompt_id = _submit(mock_server, graph, client_id="seq-client")
        types: list[str] = []
        messages: list[dict] = []
        for _ in range(60):
            message = json.loads(ws.recv())
            messages.append(message)
            types.append(message["type"])
            if (
                message["type"] == "executing"
                and message["data"].get("node") is None
                and "execution_success" in types
            ):
                break
        assert types[0] == "status"
        assert types[1] == "execution_start"
        assert types[2] == "execution_cached"
        assert types[3] == "executing"
        assert types.count("progress") == PARAMS.steps
        assert types.index("progress") < types.index("executed")
        assert types.index("executed") < types.index("execution_success")
        assert types[-1] == "executing"  # legacy null-node frame, after success

        cached = messages[2]["data"]
        assert cached["nodes"] == []
        assert cached["prompt_id"] == prompt_id
        progress = next(m for m in messages if m["type"] == "progress")["data"]
        assert set(progress) >= {"value", "max", "prompt_id", "node"}
        assert progress["max"] == PARAMS.steps
        executed = next(m for m in messages if m["type"] == "executed")["data"]
        assert executed["node"] == "9"
        assert executed["output"]["images"][0]["type"] == "output"
        assert next(m for m in messages if m["type"] == "execution_success")["data"] == {
            "prompt_id": prompt_id
        }
        assert messages[-1]["data"]["node"] is None
    finally:
        ws.close()


def test_websocket_error_event_carries_node_context(mock_server, mock_knobs, graph):
    mock_knobs(MOCK_FAIL_RATE=1.0, MOCK_LATENCY_MS=100)
    base = mock_server.replace("http://", "ws://")
    ws = create_connection(f"{base}/ws?clientId=err-client", timeout=20)
    try:
        ws.recv()  # connect status
        prompt_id = _submit(mock_server, graph, client_id="err-client")
        for _ in range(60):
            message = json.loads(ws.recv())
            if message["type"] == "execution_error":
                data = message["data"]
                assert data["prompt_id"] == prompt_id
                assert set(data) >= {
                    "prompt_id",
                    "node_id",
                    "node_type",
                    "executed",
                    "exception_message",
                    "exception_type",
                    "traceback",
                }
                return
        raise AssertionError("no execution_error received")
    finally:
        ws.close()


def test_late_websocket_connect_gets_status_only_no_replay(mock_server, mock_knobs, graph):
    """No replay is what makes the client's polling fallback load-bearing."""
    mock_knobs(MOCK_LATENCY_MS=50)
    prompt_id = _submit(mock_server, graph, client_id="late-client")
    _await_history(mock_server, prompt_id)

    base = mock_server.replace("http://", "ws://")
    ws = create_connection(f"{base}/ws?clientId=late-client", timeout=10)
    try:
        first = json.loads(ws.recv())
        assert first["type"] == "status"
        assert "exec_info" in first["data"]["status"]
        ws.settimeout(0.5)
        with pytest.raises(Exception):  # noqa: B017 - either a timeout or a closed-socket error
            ws.recv()  # nothing else: no execution_start/progress/executed replay
    finally:
        ws.close()


def test_drop_ws_closes_the_socket_immediately(mock_server, mock_knobs):
    mock_knobs(MOCK_DROP_WS=1)
    base = mock_server.replace("http://", "ws://")
    ws = create_connection(f"{base}/ws?clientId=dropped", timeout=10)
    with pytest.raises(Exception):  # noqa: B017 - library raises a generic connection-closed error
        ws.recv()
    ws.close()


def test_blurry_and_no_face_knobs_change_the_output(mock_server, mock_knobs, graph):
    mock_knobs(MOCK_LATENCY_MS=10)
    sharp_id = _submit(mock_server, graph)
    sharp_ref = _await_history(mock_server, sharp_id)["outputs"]["9"]["images"][0]
    sharp = httpx.get(f"{mock_server}/view", params=sharp_ref, timeout=10).content

    mock_knobs(MOCK_BLURRY_RATE=1.0)
    blurry_id = _submit(mock_server, graph)
    blurry_ref = _await_history(mock_server, blurry_id)["outputs"]["9"]["images"][0]
    blurry = httpx.get(f"{mock_server}/view", params=blurry_ref, timeout=10).content
    assert blurry != sharp


def test_a_detail_template_graph_passes_mock_validation(mock_server):
    """The detail graph has three KSampler-shaped nodes and two extra image hops; the
    mock's validator only checks link *shape*, but a malformed link would fail here
    before it ever costs a real ComfyUI round trip."""
    from skua.comfy.detailer import DetailerStageParams
    from skua.comfy.workflow import LoraSpec, RenderParams, load_template

    params = RenderParams(
        prompt="a girl",
        negative_prompt="lowres",
        seed=1,
        steps=28,
        cfg=6.0,
        sampler="dpmpp_2m",
        scheduler="karras",
        width=1024,
        height=1024,
        model="sd_xl_base_1.0.safetensors",
        filename_prefix="skua/0000",
        loras=[LoraSpec(name="char01_lora.safetensors", strength=0.0)],
        detail={
            key: DetailerStageParams(
                detector=f"bbox/{key}.pt",
                denoise=0.5,
                guide_size=512.0,
                wildcard="",
                bbox_threshold=0.5,
                drop_size=10,
            )
            for key in ("hand", "face")
        },
    )
    graph = load_template("sdxl_txt2img_detail").render(params)
    response = httpx.post(
        f"{mock_server}/prompt", json={"prompt": graph, "client_id": "t"}, timeout=10
    )
    assert response.status_code == 200, response.text
    assert response.json()["prompt_id"]


@pytest.fixture
def comfy_config():
    """No `ComfyConfig` fixture exists anywhere in the suite yet (checked before adding this
    one) -- other files construct one inline (e.g. test_http_client.py's module-level
    `FAST`). This file has no prior `RealComfyClient` usage to match, so a small local
    fixture is added rather than following a nonexistent precedent; deviation from the
    brief's "reuse the file's existing fixture name" instruction, recorded per this task's
    "test wins" rule."""
    from skua.config import ComfyConfig

    return ComfyConfig(
        submit_timeout_s=5.0, job_timeout_s=10.0, stall_timeout_s=2.0, poll_interval_s=0.05
    )


def test_enum_options_reads_object_info(mock_server, comfy_config):
    from skua.comfy.http_client import RealComfyClient

    with RealComfyClient(mock_server, comfy_config) as client:
        options = client.enum_options("UltralyticsDetectorProvider", "model_name")
    assert options == ["bbox/face_yolov8m.pt", "bbox/hand_yolov8s.pt"]


def test_enum_options_returns_none_for_an_unknown_node_class(mock_server, comfy_config):
    from skua.comfy.http_client import RealComfyClient

    with RealComfyClient(mock_server, comfy_config) as client:
        assert client.enum_options("NoSuchNode", "model_name") is None


def test_enum_options_returns_none_when_the_server_is_unreachable(comfy_config):
    from skua.comfy.http_client import RealComfyClient

    with RealComfyClient("http://127.0.0.1:1", comfy_config) as client:
        assert client.enum_options("UltralyticsDetectorProvider", "model_name") is None
