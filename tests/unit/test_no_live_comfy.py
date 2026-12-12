"""Outage 2026-08-28: a full pytest run leaked ~80 real generation jobs into the live
ComfyUI server at 127.0.0.1:8188 and jammed its queue. The repo's own `./skua.toml`
pins `[comfy] base_url = "http://127.0.0.1:8188"` (a real, running server on this dev
box), and several tests built their `Config` via a bare `load_config()` -- with cwd
still at the repo root -- without ever overriding `comfy.base_url`, so they silently
inherited that live address.

Consolidated fix wave (same date): the first guard (`tests/conftest.py`'s
`_no_live_comfy`, patching `skua.config._read_toml`) only neutralizes that one file.
It does nothing for a test run from a different cwd, a test that chdirs away, the
`~/.config/skua/config.toml` user layer, or an `SKUA__COMFY__BASE_URL` env var --
all of which bypass the file read entirely and fall back to `ComfyConfig.base_url`'s
own pydantic default, which is *also* `"http://127.0.0.1:8188"`
(src/skua/config.py). So the load-bearing property isn't really about `Config` at
all -- it's that no test process can ever complete a socket connect to the live
ComfyUI port. `tests/conftest.py`'s `_no_live_comfy_socket` autouse fixture pins that
down at the actual egress seam (`socket.socket.connect`), regardless of how a test
got there or what its cwd is. That's what this file now pins.
"""

from __future__ import annotations

import socket
from pathlib import Path

import pytest

from skua.config import load_config

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def test_a_raw_socket_connect_to_the_live_comfy_port_is_blocked():
    """The actual property the whole guard exists for: regardless of *how* a test
    ends up trying to reach 127.0.0.1:8188 (a `Config` default, an env var, a chdir'd
    project config, anything), the attempt itself must never complete. This talks to
    the raw socket directly, with no `Config` involved at all, so it can't be fooled
    by anything at the config-layer -- only the `socket.socket.connect` patch in
    `tests/conftest.py`'s `_no_live_comfy_socket` can make this pass."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(AssertionError, match="live ComfyUI server"):
            sock.connect(("127.0.0.1", 8188))
    finally:
        sock.close()


def test_an_http_call_to_the_live_comfy_port_is_blocked():
    """Same property, exercised through the real client stack (httpx -> httpcore ->
    socket.create_connection -> socket.connect) instead of a raw socket, since that's
    the actual path every real request in this codebase takes."""
    import httpx

    with pytest.raises(AssertionError, match="live ComfyUI server"):
        httpx.get("http://127.0.0.1:8188/queue", timeout=5)


def test_default_comfy_base_url_is_not_the_live_server(monkeypatch: pytest.MonkeyPatch):
    """A bare `load_config()` run from the repo root (where the checked-in
    `skua.toml` is on the project-config layer) must not resolve to the live
    server's address. Explicitly `chdir`s to the repo root so this assertion holds
    regardless of the invoking process's actual cwd -- the property under test is
    "the guard neutralizes the repo's own skua.toml", not "pytest happened to be
    launched from the repo root"."""
    monkeypatch.chdir(_REPO_ROOT)
    cfg = load_config()
    assert cfg.comfy.base_url != "http://127.0.0.1:8188"


def test_default_comfy_base_url_is_the_unroutable_guard_address(monkeypatch: pytest.MonkeyPatch):
    """Pins the exact guard address, not just "not 8188" -- so a future change to the
    guard's chosen address is a visible, deliberate diff here."""
    monkeypatch.chdir(_REPO_ROOT)
    cfg = load_config()
    assert cfg.comfy.base_url == "http://127.0.0.1:9"


def test_deleting_the_socket_guard_would_fail_this_regardless_of_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The delete-the-guard experiment: this test's own assertion doesn't depend on
    cwd at all (unlike the `load_config()`-based tests above, which need the repo's
    skua.toml on the project-config layer to have anything to neutralize) -- it talks
    to the raw socket directly. So it fails the same way whether pytest is invoked
    from the repo root or from anywhere else, which is the whole point of moving the
    guard to the socket seam instead of the config layer."""
    monkeypatch.chdir(tmp_path)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(AssertionError, match="live ComfyUI server"):
            sock.connect(("127.0.0.1", 8188))
    finally:
        sock.close()
