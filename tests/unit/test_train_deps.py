from __future__ import annotations

import subprocess
import sys

import pytest

from skua.errors import SkuaError
from skua.train import _deps

ML_PACKAGES = (
    "torch",
    "torchvision",
    "transformers",
    "accelerate",
    "peft",
    "diffusers",
    "onnxruntime",
)

_ISOLATION_SCRIPT = f"""
import sys

ML_PACKAGES = {ML_PACKAGES!r}

import skua.train
import skua.train.captions
import skua.train.cli
import skua.train.curate
import skua.train.embed
import skua.train.evaluate
import skua.train.export_dataset
import skua.train.import_dataset
import skua.train.tagger
import skua.train.trainer

leaked = sorted({{name.split(".")[0] for name in sys.modules if name.startswith(ML_PACKAGES)}})
if leaked:
    print("LEAKED:" + ",".join(leaked))
    raise SystemExit(1)
"""


def test_missing_modules_reports_absent_packages(monkeypatch):
    monkeypatch.setattr(_deps, "TRAIN_MODULES", ("definitely_not_installed_xyz", "sys"))
    assert _deps.missing_train_modules() == ["definitely_not_installed_xyz"]


def test_require_raises_with_install_hint(monkeypatch):
    monkeypatch.setattr(_deps, "TRAIN_MODULES", ("definitely_not_installed_xyz",))
    with pytest.raises(SkuaError) as excinfo:
        _deps.require_train_extra("dataset curation")
    message = str(excinfo.value)
    assert "dataset curation" in message
    assert "definitely_not_installed_xyz" in message
    assert "uv sync --extra train" in message


def test_require_is_a_noop_when_everything_resolves(monkeypatch):
    monkeypatch.setattr(_deps, "TRAIN_MODULES", ("sys", "json"))
    _deps.require_train_extra("anything")  # must not raise


def test_importing_train_package_does_not_pull_in_ml_stack():
    """The [train] extra isolation contract: importing skua.train (and every module in
    it) must never import torch & friends, so the core CLI keeps working without the
    extra. ML imports are function-local by design.

    Runs in a fresh subprocess rather than checking `sys.modules` in-process: this test
    used to run its own before/after `sys.modules` snapshot in the current process, which
    made it order-dependent within a single pytest session - a real-CLIP smoke test
    elsewhere (`test_train_embed.py`, `-m slow`, only actually exercised when the [train]
    extra is installed) imports `transformers` for real, and if that test happens to run
    first in the same session, the in-process check either false-passes (already-imported
    modules make the "was already imported" pre-check trip on the wrong thing) or
    false-fails. A subprocess starts with a clean `sys.modules` every time, independent of
    collection/run order."""
    result = subprocess.run(
        [sys.executable, "-c", _ISOLATION_SCRIPT],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, (
        f"skua.train leaked ML imports in a clean subprocess "
        f"(stdout={result.stdout!r}, stderr={result.stderr!r})"
    )
