from __future__ import annotations

import re

from typer.testing import CliRunner

from skua.cli import app
from skua.errors import (
    ComfyError,
    ConfigError,
    IllegalTransition,
    SkuaError,
    SpecError,
    StorageError,
)
from skua.util import new_id, utc_now_iso

runner = CliRunner()


def test_root_help_lists_all_sub_apps():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    out = result.stdout
    for name in ("config", "qc", "dev", "comfy", "admin", "storage"):
        assert name in out


def test_sub_apps_are_invokable_groups():
    for name in ("config", "qc", "dev", "comfy", "admin", "storage"):
        result = runner.invoke(app, [name, "--help"])
        assert result.exit_code == 0, f"{name}: {result.stdout}"


def test_error_hierarchy():
    for exc in (SpecError, ComfyError, StorageError, ConfigError, IllegalTransition):
        assert issubclass(exc, SkuaError)
    err = IllegalTransition("01ABC", "exported")
    assert err.image_id == "01ABC"
    assert err.to == "exported"
    assert "01ABC" in str(err)


def test_utc_now_iso_is_sortable_zulu():
    stamp = utc_now_iso()
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z", stamp)
    assert utc_now_iso() >= stamp


def test_new_id_is_ulid_shaped_and_unique():
    a, b = new_id(), new_id()
    assert len(a) == 26 and a.isalnum() and a.upper() == a
    assert a != b
