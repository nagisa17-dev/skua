from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from skua import config as config_mod
from skua.cli import app
from skua.config import Config, effective_sources, load_config
from skua.errors import ConfigError

runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    """No repo skua.toml, no user config, no SKUA__ env leaking into tests."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config_mod, "USER_CONFIG_PATH", tmp_path / "user" / "config.toml")
    for key in list(__import__("os").environ):
        if key.startswith("SKUA__"):
            monkeypatch.delenv(key, raising=False)
    return tmp_path


def test_defaults_when_nothing_present():
    cfg = load_config()
    assert cfg.comfy.base_url == "http://127.0.0.1:8188"
    assert cfg.paths.db_path == Path("./data/skua.db")
    assert cfg.qc.order == ["resolution", "filesize", "sharpness", "face", "phash", "ocr"]
    assert cfg.qc.sharpness.min_laplacian_var == 100.0
    assert cfg.qc.ocr.enabled is False
    assert cfg.generate.max_attempts == 2
    # qc.face ships on: the detector (OpenCV's YuNet, pure CPU ONNX inference) has no
    # native-process-abort risk, unlike the MediaPipe backend it replaced - see
    # README "The face check" / `face_worker.py --selftest`.
    assert cfg.qc.face.enabled is True
    assert cfg.qc.resolution.aspect_tolerance == 0.02
    assert cfg.playground.models == [
        "sd_xl_base_1.0.safetensors",
        "animagine-xl-4.0.safetensors",
        "NoobAI-XL-v1.1.safetensors",
    ]


def test_dead_config_keys_are_rejected(isolated_config):
    """`comfy.max_inflight` and `qc.face.backend` were unenforced promises - deleted
    outright rather than left as silently-ignored knobs."""
    (isolated_config / "skua.toml").write_text("[comfy]\nmax_inflight = 2\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config()

    (isolated_config / "skua.toml").write_text(
        '[qc.face]\nbackend = "mediapipe"\n', encoding="utf-8"
    )
    with pytest.raises(ConfigError):
        load_config()


def test_priority_chain_default_lt_user_lt_project_lt_file_lt_env_lt_overrides(
    isolated_config, monkeypatch
):
    tmp = isolated_config
    (tmp / "user").mkdir()
    (tmp / "user" / "config.toml").write_text(
        '[comfy]\nbase_url = "http://user:1"\nretries = 9\n[qc]\nworkers = 1\n', encoding="utf-8"
    )
    (tmp / "skua.toml").write_text(
        '[comfy]\nbase_url = "http://project:2"\n[qc]\nworkers = 2\n', encoding="utf-8"
    )
    (tmp / "extra.toml").write_text('[comfy]\nbase_url = "http://file:3"\n', encoding="utf-8")

    cfg = load_config(config_file=tmp / "extra.toml")
    assert cfg.comfy.base_url == "http://file:3"
    assert cfg.qc.workers == 2  # project beats user
    assert cfg.comfy.retries == 9  # only user set it

    monkeypatch.setenv("SKUA__COMFY__BASE_URL", "http://env:4")
    cfg = load_config(config_file=tmp / "extra.toml")
    assert cfg.comfy.base_url == "http://env:4"

    cfg = load_config(
        config_file=tmp / "extra.toml", overrides={"comfy": {"base_url": "http://cli:5"}}
    )
    assert cfg.comfy.base_url == "http://cli:5"
    assert cfg.qc.workers == 2  # override is a deep merge, not a replace


def test_env_coercion_for_scalars_and_json_lists(monkeypatch):
    monkeypatch.setenv("SKUA__COMFY__RETRIES", "7")
    monkeypatch.setenv("SKUA__QC__SHORT_CIRCUIT", "false")
    monkeypatch.setenv("SKUA__QC__SHARPNESS__MIN_LAPLACIAN_VAR", "42.5")
    monkeypatch.setenv("SKUA__QC__ORDER", '["resolution", "filesize"]')
    cfg = load_config()
    assert cfg.comfy.retries == 7
    assert cfg.qc.short_circuit is False
    assert cfg.qc.sharpness.min_laplacian_var == 42.5
    assert cfg.qc.order == ["resolution", "filesize"]


def test_unknown_key_raises_config_error(isolated_config):
    (isolated_config / "skua.toml").write_text("[comfy]\nnope = 1\n", encoding="utf-8")
    with pytest.raises(ConfigError) as exc:
        load_config()
    assert "comfy.nope" in str(exc.value) or "nope" in str(exc.value)


def test_bad_value_raises_config_error(isolated_config):
    (isolated_config / "skua.toml").write_text('[comfy]\nretries = "many"\n', encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config()


def test_qc_merged_with_is_a_deep_merge():
    cfg = load_config()
    merged = cfg.qc.merged_with(
        {"sharpness": {"min_laplacian_var": 80.0}, "ocr": {"enabled": True}}
    )
    assert merged.sharpness.min_laplacian_var == 80.0
    assert merged.sharpness.normalize_long_edge == 1024  # sibling preserved
    assert merged.ocr.enabled is True
    assert merged.resolution.min_width == 1024  # untouched sub-model preserved
    assert cfg.qc.sharpness.min_laplacian_var == 100.0  # original not mutated


def test_qc_merged_with_rejects_unknown_key():
    cfg = load_config()
    with pytest.raises(ConfigError):
        cfg.qc.merged_with({"sharpness": {"bogus": 1}})


def test_detectors_config_rejects_a_missing_stage_key(isolated_config):
    """A `[playground.detail.detectors]` table naming only `hand` used to be accepted
    silently, leaving `face` unconfigured -- `detail_params` then drops the `face` stage
    entirely instead of writing OFF bindings, so the template's hardcoded ARMED SEGS
    defaults stayed live even when the user meant to turn `face` off. Missing keys must be
    rejected the same way unknown keys already are."""
    (isolated_config / "skua.toml").write_text(
        '[playground.detail.detectors]\nhand = "bbox/hand_yolov8s.pt"\n', encoding="utf-8"
    )
    with pytest.raises(ConfigError) as exc:
        load_config()
    assert "face" in str(exc.value)


def test_detectors_config_with_every_stage_present_stays_valid(isolated_config):
    (isolated_config / "skua.toml").write_text(
        '[playground.detail.detectors]\nhand = "bbox/hand_yolov8s.pt"\n'
        'face = "bbox/face_yolov8m.pt"\n',
        encoding="utf-8",
    )
    cfg = load_config()
    assert cfg.playground.detail.detectors == {
        "hand": "bbox/hand_yolov8s.pt",
        "face": "bbox/face_yolov8m.pt",
    }


def test_effective_sources_labels_each_leaf(isolated_config, monkeypatch):
    (isolated_config / "skua.toml").write_text("[comfy]\nretries = 5\n", encoding="utf-8")
    monkeypatch.setenv("SKUA__COMFY__BASE_URL", "http://env:4")
    sources = effective_sources(overrides={"qc": {"workers": 8}})
    assert sources["comfy.retries"] == "./skua.toml"
    assert sources["comfy.base_url"] == "env"
    assert sources["qc.workers"] == "cli"
    assert sources["review.port"] == "default"


def test_config_show_prints_json(isolated_config):
    result = runner.invoke(app, ["config", "show"])
    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["comfy"]["base_url"] == "http://127.0.0.1:8188"


def test_config_show_effective_prints_sources(isolated_config):
    result = runner.invoke(app, ["config", "show", "--effective"])
    assert result.exit_code == 0, result.stdout
    assert "comfy.base_url" in result.stdout
    assert "default" in result.stdout


def test_config_is_frozen():
    cfg = load_config()
    with pytest.raises(Exception):  # noqa: B017
        cfg.comfy.base_url = "nope"  # type: ignore[misc]
    assert isinstance(cfg, Config)


def test_logging_json_alias_populates_the_json_logs_field():
    cfg = load_config(overrides={"logging": {"json": True}})
    assert cfg.logging.json_logs is True


def test_cli_invocation_emits_no_pydantic_field_shadow_warning():
    """`LoggingConfig` used to have a field literally named `json`, which pydantic
    warns about at class-definition time (it shadows `BaseModel.json()`) - once per
    process, at import, so the warning must be checked in a fresh interpreter rather
    than via `pytest.warns` after `skua.config` is already imported/cached."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from typer.testing import CliRunner\n"
            "from skua.cli import app\n"
            "r = CliRunner().invoke(app, ['version'])\n"
            "raise SystemExit(0 if r.exit_code == 0 else 1)\n",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "UserWarning" not in result.stderr
    assert "shadows an attribute" not in result.stderr
