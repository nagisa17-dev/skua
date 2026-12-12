from __future__ import annotations

import time

import httpx
import pytest

from skua.comfy.client import HistoryEntry, OutputRef, Progress
from skua.comfy.http_client import RealComfyClient
from skua.comfy.workflow import LoraSpec, RenderParams, load_template
from skua.config import ComfyConfig
from skua.errors import ComfyError

PARAMS = RenderParams(
    prompt="char01, 1girl, solo",
    negative_prompt="lowres",
    seed=424242,
    steps=4,
    cfg=6.0,
    sampler="dpmpp_2m",
    scheduler="karras",
    width=256,
    height=256,
    model="juggernautXL_v9.safetensors",
    filename_prefix="batch/0001",
    loras=[LoraSpec("char01_lora.safetensors", 0.8)],
)

FAST = ComfyConfig(
    submit_timeout_s=10.0,
    job_timeout_s=30.0,
    stall_timeout_s=3.0,
    poll_interval_s=0.1,
    retries=3,
)


@pytest.fixture
def graph():
    return load_template("sdxl_txt2img").render(PARAMS)


@pytest.fixture
def client(mock_server):
    with RealComfyClient(mock_server, FAST) as comfy:
        yield comfy


def test_health_true_against_mock(client):
    assert client.health() is True


def test_health_false_when_unreachable():
    with RealComfyClient("http://127.0.0.1:1", FAST) as comfy:
        assert comfy.health() is False


def test_happy_path_returns_png_bytes(client, mock_knobs, graph):
    """Also proves poll-until-present: the mock writes history only after the signal."""
    mock_knobs(MOCK_LATENCY_MS=300)
    prompt_id = client.submit(graph, "client-happy")
    assert isinstance(prompt_id, str) and prompt_id

    seen: list[Progress] = []
    entry = client.wait(prompt_id, timeout_s=30, on_progress=seen.append)
    assert isinstance(entry, HistoryEntry)
    assert entry.prompt_id == prompt_id
    assert entry.status == "success"
    assert len(entry.outputs) == 1
    assert isinstance(entry.outputs[0], OutputRef)
    assert entry.outputs[0].type == "output"
    assert [name for name, _payload in entry.messages] == [
        "execution_start",
        "execution_success",
    ]

    payload = client.fetch_output(entry.outputs[0])
    assert payload[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(payload) > 1000
    assert seen, "expected WS progress callbacks"
    assert seen[-1].value == seen[-1].max == PARAMS.steps


def test_submit_sends_a_client_generated_id_and_trusts_the_response(client, mock_knobs, graph):
    """The mock echoes the caller's id, so the returned id must be usable as-is."""
    mock_knobs(MOCK_LATENCY_MS=10)
    first = client.submit(graph, "client-ids")
    second = client.submit(graph, "client-ids")
    assert first != second
    assert len(first) == 36 and len(second) == 36  # uuid4, minted client-side
    assert client.wait(first, timeout_s=30).status == "success"
    assert client.wait(second, timeout_s=30).status == "success"


def test_wait_returns_immediately_for_an_already_finished_job(client, mock_knobs, graph):
    mock_knobs(MOCK_LATENCY_MS=10)
    prompt_id = client.submit(graph, "client-fast")
    time.sleep(1.0)
    started = time.monotonic()
    entry = client.wait(prompt_id, timeout_s=30)
    assert entry.status == "success"
    assert time.monotonic() - started < 3.0


def test_drop_ws_still_completes_via_polling(client, mock_knobs, graph):
    mock_knobs(MOCK_DROP_WS=1, MOCK_LATENCY_MS=300)
    prompt_id = client.submit(graph, "client-nows")
    seen: list[Progress] = []
    entry = client.wait(prompt_id, timeout_s=30, on_progress=seen.append)
    assert entry.status == "success"
    assert entry.outputs
    assert client.fetch_output(entry.outputs[0])[:8] == b"\x89PNG\r\n\x1a\n"
    assert seen == []  # no WS, so no progress — completion came from /history


def test_job_error_is_reported_as_an_error_entry(client, mock_knobs, graph):
    """Runtime failure arrives long after HTTP 200 — via WS then history status_str."""
    mock_knobs(MOCK_FAIL_RATE=1.0, MOCK_LATENCY_MS=50)
    prompt_id = client.submit(graph, "client-fail")
    entry = client.wait(prompt_id, timeout_s=30)
    assert entry.status == "error"
    assert entry.outputs == []
    assert entry.messages[-1][0] == "execution_error"
    assert "MOCK_FAIL_RATE" in entry.messages[-1][1]["exception_message"]


def test_submit_retries_5xx_then_raises_comfy_error(client, mock_knobs, graph):
    mock_knobs(MOCK_5XX_RATE=1.0)
    started = time.monotonic()
    with pytest.raises(ComfyError) as exc:
        client.submit(graph, "client-5xx")
    assert "500" in str(exc.value)
    assert time.monotonic() - started > 0.2, "expected backoff between retries"


def test_submit_does_not_retry_a_400(client, graph):
    with pytest.raises(ComfyError) as exc:
        client.submit({"1": {"class_type": "Nope", "inputs": {}}}, "client-400")
    assert "400" in str(exc.value)


def test_submit_transport_error_raises_comfy_error(graph):
    with RealComfyClient("http://127.0.0.1:1", FAST) as comfy, pytest.raises(ComfyError):
        comfy.submit(graph, "client-dead")


def test_wait_times_out(client, mock_knobs, graph):
    mock_knobs(MOCK_LATENCY_MS=10_000)
    prompt_id = client.submit(graph, "client-slow")
    with pytest.raises(ComfyError) as exc:
        client.wait(prompt_id, timeout_s=1.0)
    assert "timeout" in str(exc.value).lower()


def test_fetch_output_missing_file_raises(client):
    """The real server answers a missing file with an empty-body 404 — no JSON to parse."""
    with pytest.raises(ComfyError) as exc:
        client.fetch_output(OutputRef(filename="ghost.png", subfolder="", type="output"))
    assert "404" in str(exc.value)


def test_interrupt_is_tolerant(client):
    client.interrupt()  # 200 with an empty body; a server without the route must not break us


def test_free_memory_true_on_2xx(client):
    assert client.free_memory() is True


def test_free_memory_false_when_unreachable():
    with RealComfyClient("http://127.0.0.1:1", FAST) as comfy:
        assert comfy.free_memory() is False  # never raises, even with no server at all


def test_free_memory_false_and_non_raising_on_5xx(client, monkeypatch):
    """A server-side error must degrade to False, not bubble up as an exception -- this is
    a best-effort call, never allowed to break the caller's actual generation."""

    class _FakeResponse:
        status_code = 500

    monkeypatch.setattr(client._http, "post", lambda *args, **kwargs: _FakeResponse())
    assert client.free_memory() is False


def test_free_memory_false_and_non_raising_on_transport_error(client, monkeypatch):
    def _boom(*args: object, **kwargs: object) -> None:
        raise httpx.ReadTimeout("boom")

    monkeypatch.setattr(client._http, "post", _boom)
    assert client.free_memory() is False
