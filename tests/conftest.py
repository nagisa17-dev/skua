from __future__ import annotations

import json
import socket
import sqlite3
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from skua.db.engine import connect
from skua.db.repo import Repo
from skua.util import new_id

# Outage 2026-08-28: a full pytest run leaked ~80 real generation jobs into the live
# ComfyUI server at 127.0.0.1:8188, jamming its queue. Root cause: the repo's own
# ./skua.toml -- a real, checked-in file, read via `Config`'s "project config" layer
# whenever a test's cwd is the repo root -- pins `[comfy] base_url =
# "http://127.0.0.1:8188"`, a real, running server on this dev box. Several tests
# built their `Config` via a bare `load_config()` without ever overriding
# `comfy.base_url`, so with cwd still at the repo root they silently inherited that
# live address instead of a mock.
#
# An env var (`SKUA__COMFY__BASE_URL`) was the first guard tried here, but env
# outranks every TOML layer including an explicit `--config` file (see
# skua/config.py's `_layers`: user < project < config_file < env < overrides) -- it
# clobbered integration tests that legitimately pass `config_file=` pointing at a
# `mock_server`-backed skua.toml (tests/integration/test_run_batch.py and friends),
# rerouting *their* deliberate mock URL to the guard address too and turning every
# generated image into a `gen_failed` row. Those tests never `chdir`, so their cwd
# is also the repo root, and a layer-position check based on `Path.cwd()` alone can't
# tell "the repo's own skua.toml" apart from "this test's explicit config_file" --
# both would look identical from that angle.
#
# The seam that actually distinguishes them is *which file on disk* is being read:
# only the checked-in repo skua.toml should ever be neutralized. So the guard
# monkeypatches `skua.config._read_toml` (called for every TOML layer -- user config,
# project config, and an explicit `--config` file alike) and rewrites `[comfy]
# base_url` to an unroutable address only when the path being read resolves to this
# exact repo's own skua.toml. Every other TOML file -- a test's `config_file=`, or a
# project-layer skua.toml a test writes into its own `tmp_path` after `chdir`-ing
# there (tests/integration/test_dataset_build.py's `project` fixture, etc.) -- passes
# through unchanged, so those tests' real (mock) `comfy.base_url` still wins exactly
# as the documented layer priority says it should.
#
# M3 (consolidated fix wave, 2026-08-28): the same repo skua.toml also pins
# `[paths] db_path = "./data/skua.db"` -- the real, populated production database
# (`data/skua.db`, several MB, live rows). A bare `load_config()` at the repo root
# that goes on to `connect()` that path would open and potentially mutate production
# data, the same class of mistake as the live-ComfyUI leak above. Neutralize it the
# same way, in the same guarded read, so it can never resolve to the real file.
UNROUTABLE_COMFY_BASE_URL = "http://127.0.0.1:9"
UNROUTABLE_DB_PATH = "/skua-outage-guard-nonexistent/skua.db"
_REPO_SKUA_TOML = (Path(__file__).resolve().parent.parent / "skua.toml").resolve()


@pytest.fixture(autouse=True)
def _no_live_comfy(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """No test may ever touch the live ComfyUI server or the real production DB --
    see the outage note above.

    A test that legitimately needs the real server (there are none today; the real-
    server verification flow is CLI-driven, not pytest) can opt out with
    `@pytest.mark.live_comfy`.
    """
    if request.node.get_closest_marker("live_comfy") is not None:
        return

    from skua import config as config_mod

    real_read_toml = config_mod._read_toml

    def _guarded_read_toml(path: Path) -> dict[str, Any]:
        data = real_read_toml(path)
        if Path(path).resolve() != _REPO_SKUA_TOML:
            return data
        data = dict(data)
        comfy = dict(data.get("comfy", {}))
        comfy["base_url"] = UNROUTABLE_COMFY_BASE_URL
        data["comfy"] = comfy
        # db_path 만이 아니라 data_root/로그 파일까지 — 체크인된 설정이 가리키는 실데이터
        # 트리 전체가 같은 부류의 위험이다(잔여 리뷰 지적).
        paths = dict(data.get("paths", {}))
        paths["db_path"] = UNROUTABLE_DB_PATH
        paths["data_root"] = "/skua-outage-guard-nonexistent/data"
        data["paths"] = paths
        # 로그 파일은 런타임 부트스트랩이 실제로 여는 경로라 존재 불가 경로면 정상
        # 테스트까지 죽는다 — 쓰기 가능한 tmp 로 돌린다(실트리만 안 건드리면 된다).
        logging_ = dict(data.get("logging", {}))
        if "file" in logging_:
            logging_["file"] = str(Path(tempfile.gettempdir()) / "skua-test-guard.log")
            data["logging"] = logging_
        return data

    monkeypatch.setattr(config_mod, "_read_toml", _guarded_read_toml)


# C1 (consolidated fix wave, 2026-08-28): the `_read_toml` patch above only
# neutralizes the checked-in repo skua.toml file. But the live ComfyUI address is
# ALSO the pydantic code default (`ComfyConfig.base_url` in src/skua/config.py), so
# any path that builds a `Config` without going through that file at all -- pytest
# run from a cwd other than repo root, a test that chdirs away, the
# `~/.config/skua/config.toml` user layer, or an exported `SKUA__COMFY__BASE_URL`
# env var pointing back at the real server -- bypasses the file-level guard entirely
# and can still open a real socket to 127.0.0.1:8188. Fix at the actual egress seam
# instead of another config layer: patch `socket.socket.connect` itself so a test
# process can never complete a TCP handshake with the live ComfyUI port, regardless
# of how it got there. `socket.create_connection` (used by `http.client`, and so by
# `httpx`/`httpcore`/`requests`/`websockets` under the hood) routes through
# `sock.connect(...)`, so this one seam catches all of them.
_LIVE_COMFY_PORTS = {8188}
_real_socket_connect = socket.socket.connect
_real_socket_connect_ex = socket.socket.connect_ex


@pytest.fixture(autouse=True)
def _no_live_comfy_socket(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Socket-level backstop for `_no_live_comfy` above -- see its C1 note.

    Same opt-out: `@pytest.mark.live_comfy`.
    """
    if request.node.get_closest_marker("live_comfy") is not None:
        return

    def _guarded_connect(self: socket.socket, address: Any) -> Any:
        if isinstance(address, tuple) and len(address) >= 2 and address[1] in _LIVE_COMFY_PORTS:
            raise AssertionError(f"test tried to connect to the live ComfyUI server: {address!r}")
        return _real_socket_connect(self, address)

    def _guarded_connect_ex(self: socket.socket, address: Any) -> Any:
        # connect 와 대칭 — 현 의존성 중 connect_ex 사용처는 없지만 씨앗을 남기지 않는다.
        if isinstance(address, tuple) and len(address) >= 2 and address[1] in _LIVE_COMFY_PORTS:
            raise AssertionError(f"test tried to connect_ex the live ComfyUI server: {address!r}")
        return _real_socket_connect_ex(self, address)

    monkeypatch.setattr(socket.socket, "connect", _guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _guarded_connect_ex)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    """A real file DB — never :memory:, so WAL and PRAGMAs behave for real."""
    return tmp_path / "db" / "skua.db"


@pytest.fixture
def conn(db_path: Path) -> Iterator[sqlite3.Connection]:
    connection = connect(db_path)
    try:
        yield connection
    finally:
        connection.close()


@pytest.fixture
def repo(conn: sqlite3.Connection) -> Repo:
    return Repo(conn)


@pytest.fixture
def batch(repo: Repo):
    return repo.create_batch(
        name="char01-studio-01",
        spec_path="specs/demo.yaml",
        spec_json='{"name": "char01-studio-01"}',
        spec_hash="a" * 64,
        workflow_template="sdxl_txt2img",
        planned_count=0,
    )


@pytest.fixture
def make_image(repo: Repo, conn: sqlite3.Connection, batch):
    """Insert a planned image, then force it into an arbitrary starting status."""
    counter = {"seq": 0}

    def _make(status: str = "planned", **overrides: Any) -> str:
        counter["seq"] += 1
        image_id = overrides.pop("id", new_id())
        row: dict[str, Any] = {
            "id": image_id,
            "batch_id": batch.id,
            "seq": counter["seq"],
            "character": "char01",
            "style": "photorealistic",
            "content_grade": "general",
            "model": "juggernautXL_v9.safetensors",
            "lora_json": "[]",
            "prompt": "char01, 1girl, solo",
            "negative_prompt": "lowres",
            "vars_json": "{}",
            "seed": 1234567 + counter["seq"],
            "cfg": 6.0,
            "steps": 28,
            "sampler": "dpmpp_2m",
            "scheduler": "karras",
            "width": 1024,
            "height": 1536,
        }
        row.update(overrides)
        repo.insert_planned_images([row])
        if status != "planned":
            conn.execute("UPDATE images SET status = ? WHERE id = ?", (status, image_id))
        return str(image_id)

    return _make


GOLDEN_DIR = Path(__file__).parent / "golden"


def pytest_addoption(parser):
    parser.addoption(
        "--update-golden",
        action="store_true",
        default=False,
        help="Rewrite golden files instead of comparing against them.",
    )


@pytest.fixture
def golden(request):
    """Compare an object against tests/golden/<relpath> as canonical JSON."""

    def _assert(relpath: str, obj: object) -> None:
        path = GOLDEN_DIR / relpath
        text = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        if request.config.getoption("--update-golden"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            return
        if not path.exists():
            pytest.fail(f"missing golden file {path}; run: uv run pytest --update-golden")
        expected = path.read_text(encoding="utf-8")
        assert text == expected, f"golden drift in {relpath}; run with --update-golden to accept"

    return _assert


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture
def mock_server() -> Iterator[str]:
    """Mock ComfyUI on a real socket — WS needs a real server, ASGITransport won't do."""
    import uvicorn

    from skua.comfy.mock.server import create_mock_app

    port = _free_port()
    config = uvicorn.Config(
        create_mock_app(), host="127.0.0.1", port=port, log_level="warning", lifespan="on"
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if time.monotonic() > deadline:  # pragma: no cover - CI safety net
            raise RuntimeError("mock server failed to start")
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


@pytest.fixture
def mock_comfy_url(mock_server: str) -> str:
    """Alias for `mock_server` — the name Task 13's integration tests expect."""
    return mock_server


@pytest.fixture
def mock_knobs(monkeypatch):
    """Reset every MOCK_* knob, and give the test a setter."""
    knobs = (
        "MOCK_FAIL_RATE",
        "MOCK_LATENCY_MS",
        "MOCK_DROP_WS",
        "MOCK_BLURRY_RATE",
        "MOCK_DUP_RATE",
        "MOCK_NO_FACE_RATE",
        "MOCK_5XX_RATE",
        "MOCK_HANG",
    )
    for name in knobs:
        monkeypatch.delenv(name, raising=False)

    def _set(**values: object) -> None:
        for name, value in values.items():
            monkeypatch.setenv(name, str(value))

    return _set


# Fix wave (2026-09-04 generation-queue final review, Important-1): leaked
# `playground-queue-worker` drain threads (src/skua/playground/app.py's
# `_ensure_worker`) corrupting later, unrelated tests.
#
# `tests/unit/test_playground_queue.py` and `test_playground_queue_cancel_recover.py`
# monkeypatch `playground_app_module.run_batch` at MODULE scope (each `app_client`
# fixture builds a fresh app/`TestClient`, but the monkeypatched attribute lives on
# the shared `skua.playground.app` module object), and the drain worker they spin up
# is a bare daemon `threading.Thread` with nothing joining it -- `app_client`'s own
# teardown just calls `client.close()`. If a test ends while its worker is still
# blocked inside a `_Gate`-gated fake `run_batch`'s `wait(timeout=5)` (e.g. an
# assertion failed before the test called `gate.release()` for every batch it
# submitted), that thread outlives the test function. Because `run_batch` is looked
# up as a plain module global at call time -- not captured once at function-def time
# -- a worker that wakes up later (its own 5s timeout, or a subsequent leg/queued
# entry in *its* app's queue) can end up calling a completely different, later test's
# freshly monkeypatched fake `run_batch`, appending to that test's `order` list or
# tripping its `active`/`entered` counters with a batch_id/repo/storage that test
# never submitted. Reviewer-verified this reaches even test files that never import
# `app_client` at all (test_playground_detail.py, test_playground_excluded.py) --
# thread leakage is a process-wide hazard, not one confined to the leaking file.
#
# `test_playground_queue.py`/`test_playground_queue_cancel_recover.py` each carry
# their own autouse teardown (`_release_leaked_gates_after_test`) that proactively
# unblocks every `_Gate` they created, which should make leaks from those two files
# rare. This fixture is the process-wide backstop for whatever still slips through
# (a leak from a mechanism other than `_Gate`, or a bug in that teardown itself): it
# polls for the thread going away for up to 10s, and if one is still alive past that,
# fails loudly with the leaking test's own node id attached -- silent cross-test
# pollution is strictly worse than a loud, attributable failure in the test that
# actually leaked the thread.
_LEAKED_QUEUE_WORKER_THREAD_NAME = "playground-queue-worker"
_LEAKED_QUEUE_WORKER_POLL_TIMEOUT_S = 10.0
_LEAKED_QUEUE_WORKER_POLL_INTERVAL_S = 0.05


@pytest.fixture(autouse=True)
def _no_leaked_playground_queue_workers(request: pytest.FixtureRequest) -> Iterator[None]:
    yield
    deadline = time.monotonic() + _LEAKED_QUEUE_WORKER_POLL_TIMEOUT_S
    while True:
        leaked = [
            t
            for t in threading.enumerate()
            if t.name == _LEAKED_QUEUE_WORKER_THREAD_NAME and t.is_alive()
        ]
        if not leaked:
            return
        if time.monotonic() > deadline:
            raise AssertionError(
                f"{request.node.nodeid} leaked {len(leaked)} "
                f"{_LEAKED_QUEUE_WORKER_THREAD_NAME!r} thread(s) still alive "
                f"{_LEAKED_QUEUE_WORKER_POLL_TIMEOUT_S:.0f}s after the test ended -- "
                "see _no_leaked_playground_queue_workers in tests/conftest.py"
            )
        time.sleep(_LEAKED_QUEUE_WORKER_POLL_INTERVAL_S)
