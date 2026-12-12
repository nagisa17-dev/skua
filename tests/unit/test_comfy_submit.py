from __future__ import annotations

import json
import time

import httpx
import pytest
import respx

from skua.comfy.http_client import RealComfyClient
from skua.config import ComfyConfig
from skua.errors import ComfyError

CFG = ComfyConfig(retries=3, submit_timeout_s=5.0, poll_interval_s=0.05, stall_timeout_s=1.0)
GRAPH = {"1": {"class_type": "KSampler", "inputs": {"seed": 1}}}
# A closed local port: respx intercepts the HTTP calls, and the client's WebSocket attempt
# fails instantly with ECONNREFUSED (no DNS wait), exercising the polling-only path.
URL = "http://127.0.0.1:9"


@respx.mock
def test_submit_mints_a_fresh_prompt_id_for_every_attempt():
    """A duplicate caller id would overwrite the previous attempt's history entry."""
    seen: list[str] = []

    def responder(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body["prompt_id"])
        if len(seen) < 3:
            # 500: a direct-ComfyUI 5xx (not a gateway code) — provably retryable.
            return httpx.Response(500, json={})
        return httpx.Response(
            200, json={"prompt_id": "server-authoritative", "number": 7, "node_errors": {}}
        )

    respx.post(f"{URL}/prompt").mock(side_effect=responder)
    with RealComfyClient(URL, CFG) as client:
        assert client.submit(GRAPH, "cid") == "server-authoritative"
    assert len(seen) == 3
    assert len(set(seen)) == 3
    assert all(len(value) == 36 for value in seen)


@respx.mock
def test_submit_body_carries_prompt_client_id_and_prompt_id():
    captured: dict = {}

    def responder(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(
            200, json={"prompt_id": captured["prompt_id"], "number": 0, "node_errors": {}}
        )

    respx.post(f"{URL}/prompt").mock(side_effect=responder)
    with RealComfyClient(URL, CFG) as client:
        prompt_id = client.submit(GRAPH, "my-client")
    assert set(captured) == {"prompt", "client_id", "prompt_id"}
    assert captured["prompt"] == GRAPH
    assert captured["client_id"] == "my-client"
    assert captured["prompt_id"] == prompt_id


@respx.mock
def test_submit_never_retries_a_400():
    route = respx.post(f"{URL}/prompt").mock(
        return_value=httpx.Response(
            400,
            json={
                "error": {
                    "type": "prompt_outputs_failed_validation",
                    "message": "Prompt outputs failed validation",
                    "details": "",
                    "extra_info": {},
                },
                "node_errors": {},
            },
        )
    )
    with RealComfyClient(URL, CFG) as client, pytest.raises(ComfyError) as exc:
        client.submit(GRAPH, "cid")
    assert route.call_count == 1
    assert "400" in str(exc.value)


@respx.mock
def test_submit_exhausts_retries_on_persistent_direct_5xx():
    """A direct-ComfyUI 5xx (500, not a gateway code) is retried until retries run out."""
    route = respx.post(f"{URL}/prompt").mock(return_value=httpx.Response(500, json={}))
    with RealComfyClient(URL, CFG) as client, pytest.raises(ComfyError) as exc:
        client.submit(GRAPH, "cid")
    assert route.call_count == CFG.retries
    assert "500" in str(exc.value)


@pytest.mark.parametrize("status", [502, 503, 504])
@respx.mock
def test_submit_gateway_5xx_is_indeterminate_and_not_retried(status):
    """502/503/504 come from a proxy, not ComfyUI itself — same hazard as ReadTimeout."""
    route = respx.post(f"{URL}/prompt").mock(return_value=httpx.Response(status, json={}))
    with RealComfyClient(URL, CFG) as client, pytest.raises(ComfyError) as exc:
        client.submit(GRAPH, "cid")
    assert route.call_count == 1
    assert str(status) in str(exc.value)
    assert "indeterminate" in str(exc.value).lower()


@respx.mock
def test_wait_polls_until_the_id_appears_in_the_history_map():
    """No WS available: the loop must keep polling while /history returns {}."""
    calls = {"n": 0}

    def responder(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(200, json={})  # map shape, not yet present
        return httpx.Response(
            200,
            json={
                "pid": {
                    "prompt": [0, "pid", {}, {}, ["9"]],
                    "outputs": {
                        "9": {"images": [{"filename": "a.png", "subfolder": "", "type": "output"}]}
                    },
                    "status": {"status_str": "success", "completed": True, "messages": []},
                }
            },
        )

    respx.get(f"{URL}/history/pid").mock(side_effect=responder)
    with RealComfyClient(URL, CFG) as client:
        entry = client.wait("pid", timeout_s=10)
    assert calls["n"] >= 3
    assert entry.status == "success"
    assert entry.outputs[0].filename == "a.png"


@respx.mock
def test_wait_raises_when_history_never_appears():
    respx.get(f"{URL}/history/pid").mock(return_value=httpx.Response(200, json={}))
    with RealComfyClient(URL, CFG) as client, pytest.raises(ComfyError) as exc:
        client.wait("pid", timeout_s=0.5)
    assert "timeout" in str(exc.value).lower()


@respx.mock
def test_client_ids_map_is_bounded_and_cleared_on_close():
    """The prompt_id -> client_id bookkeeping map must not grow without bound."""
    counter = {"n": 0}

    def responder(request: httpx.Request) -> httpx.Response:
        counter["n"] += 1
        return httpx.Response(
            200,
            json={"prompt_id": f"pid-{counter['n']}", "number": counter["n"], "node_errors": {}},
        )

    respx.post(f"{URL}/prompt").mock(side_effect=responder)
    client = RealComfyClient(URL, CFG)
    try:
        for _ in range(1025):
            client.submit(GRAPH, "cid")
        assert len(client._client_ids) <= 1024
    finally:
        client.close()
    assert len(client._client_ids) == 0


@respx.mock
def test_submit_wraps_non_json_200_body_as_comfy_error():
    respx.post(f"{URL}/prompt").mock(
        return_value=httpx.Response(
            200, content=b"not json", headers={"content-type": "text/plain"}
        )
    )
    with RealComfyClient(URL, CFG) as client, pytest.raises(ComfyError) as exc:
        client.submit(GRAPH, "cid")
    assert "not valid JSON" in str(exc.value)


@respx.mock
def test_submit_read_timeout_is_not_retried_and_marked_indeterminate():
    """A ReadTimeout happens after the request was sent — retrying could double-submit."""
    route = respx.post(f"{URL}/prompt").mock(side_effect=httpx.ReadTimeout("timed out"))
    with RealComfyClient(URL, CFG) as client, pytest.raises(ComfyError) as exc:
        client.submit(GRAPH, "cid")
    assert route.call_count == 1
    assert "indeterminate" in str(exc.value).lower()
    assert "enqueued" in str(exc.value).lower()


@respx.mock
def test_submit_retries_connect_error_then_succeeds():
    """A ConnectError happens before the server could have seen anything — safe to retry."""
    calls = {"n": 0}

    def responder(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            raise httpx.ConnectError("connection refused", request=request)
        return httpx.Response(200, json={"prompt_id": "recovered", "number": 1, "node_errors": {}})

    respx.post(f"{URL}/prompt").mock(side_effect=responder)
    with RealComfyClient(URL, CFG) as client:
        assert client.submit(GRAPH, "cid") == "recovered"
    assert calls["n"] == 3


# poll_interval_s/submit_timeout_s deliberately much larger than any timeout_s used below,
# so an unclamped implementation would visibly overrun the deadline.
SLOW_POLL_CFG = ComfyConfig(
    retries=1, submit_timeout_s=5.0, poll_interval_s=5.0, stall_timeout_s=5.0
)


@respx.mock
def test_wait_clamps_poll_and_history_timeouts_to_the_deadline():
    respx.get(f"{URL}/history/pid").mock(return_value=httpx.Response(200, json={}))
    started = time.monotonic()
    with RealComfyClient(URL, SLOW_POLL_CFG) as client, pytest.raises(ComfyError) as exc:
        client.wait("pid", timeout_s=0.1)
    elapsed = time.monotonic() - started
    assert "timeout" in str(exc.value).lower()
    # Without clamping, a single poll sleep alone would already be poll_interval_s (5s).
    assert elapsed < 2.0


@respx.mock
def test_history_entry_with_no_status_raises_comfy_error():
    respx.get(f"{URL}/history/pid").mock(
        return_value=httpx.Response(200, json={"pid": {"outputs": {}}})
    )
    with RealComfyClient(URL, CFG) as client, pytest.raises(ComfyError) as exc:
        client.wait("pid", timeout_s=1.0)
    assert "status" in str(exc.value).lower()
