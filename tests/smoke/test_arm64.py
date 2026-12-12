from __future__ import annotations

import platform

import pytest


@pytest.mark.smoke
def test_running_on_arm64():
    machine = platform.machine()
    assert machine in ("arm64", "aarch64"), (
        f"expected arm64/aarch64 (Apple Silicon native), got {machine!r} — "
        "check for accidental Rosetta (x86_64) translation"
    )
