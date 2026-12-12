from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from skua.config import load_config
from skua.playground import artist_styles
from skua.playground.artist_styles import (
    SHIPPED_ARTIST_STYLES_PATH,
    find_style,
    load_registry,
    user_artist_styles_path,
)

_SHIPPED_IDS = ["ink_lines", "soft_light", "geometric_demo", "watercolor_demo"]


class _LogSpy:
    """Records `log.warning(event, **kwargs)` calls without touching structlog's own
    (unconfigured-in-tests, stdout-writing) output. Mirrors the `_LogSpy` in
    tests/unit/test_train_trainer.py -- there is no existing caplog-style integration for
    structlog in this test suite, so each module that wants to assert on a warning gets its
    own small spy, monkeypatched over that module's `log`.
    """

    def __init__(self) -> None:
        self.warnings: list[tuple[str, dict[str, object]]] = []

    def warning(self, event: str, **kwargs: object) -> None:
        self.warnings.append((event, kwargs))

    def info(self, event: str, **kwargs: object) -> None:
        pass


@pytest.fixture
def log_spy(monkeypatch):
    spy = _LogSpy()
    monkeypatch.setattr(artist_styles, "log", spy)
    return spy


@pytest.fixture
def cfg(tmp_path: Path):
    loras_dir = tmp_path / "loras"
    loras_dir.mkdir()
    return load_config(
        overrides={
            "paths": {"data_root": str(tmp_path / "data"), "db_path": str(tmp_path / "skua.db")},
            "train": {"comfy_loras_dir": str(loras_dir)},
        }
    )


def _loras_dir(cfg) -> Path:
    return Path(cfg.train.comfy_loras_dir)


# ------------------------------------------------------------------ shipped data file


def test_shipped_file_has_exactly_the_four_specified_entries():
    raw = yaml.safe_load(SHIPPED_ARTIST_STYLES_PATH.read_text(encoding="utf-8"))
    artists = raw["artists"]
    assert [a["id"] for a in artists] == _SHIPPED_IDS

    ink_lines = next(a for a in artists if a["id"] == "ink_lines")
    assert ink_lines["label"] == "Ink Lines"
    assert ink_lines["prompt_tag"] == "ink_lines"
    assert "lora_name" not in ink_lines

    soft_light = next(a for a in artists if a["id"] == "soft_light")
    assert soft_light["label"] == "Soft Light"
    assert soft_light["prompt_tag"] == "soft_light"
    assert "lora_name" not in soft_light

    az = next(a for a in artists if a["id"] == "geometric_demo")
    assert az["label"] == "Geometric Demo"
    assert az["prompt_tag"] == "skua_sty_geometric_demo"
    assert az["lora_name"] == "style_geometric_demo.safetensors"
    assert az["default_strength"] == 0.8

    alcott = next(a for a in artists if a["id"] == "watercolor_demo")
    assert alcott["label"] == "Watercolor Demo"
    assert alcott["prompt_tag"] == "skua_sty_watercolor_demo"
    assert alcott["lora_name"] == "style_watercolor_demo.safetensors"
    assert alcott["default_strength"] == 0.8


# ------------------------------------------------------------------ load_registry


def test_load_registry_returns_shipped_ids_in_order(cfg):
    registry = load_registry(cfg)
    assert [s.id for s in registry] == _SHIPPED_IDS


def test_native_entries_have_no_lora(cfg):
    registry = load_registry(cfg)
    by_id = {s.id: s for s in registry}
    assert by_id["ink_lines"].lora_name is None
    assert by_id["ink_lines"].default_strength is None
    assert by_id["soft_light"].lora_name is None
    assert by_id["soft_light"].default_strength is None


def test_trained_entry_keeps_its_lora_when_the_file_exists(cfg):
    (_loras_dir(cfg) / "style_geometric_demo.safetensors").write_bytes(b"")
    (_loras_dir(cfg) / "style_watercolor_demo.safetensors").write_bytes(b"")
    registry = load_registry(cfg)
    by_id = {s.id: s for s in registry}
    assert by_id["geometric_demo"].lora_name == "style_geometric_demo.safetensors"
    assert by_id["geometric_demo"].default_strength == 0.8
    assert by_id["watercolor_demo"].lora_name == "style_watercolor_demo.safetensors"


def test_trained_entry_degrades_to_prompt_tag_only_when_file_missing(cfg, log_spy):
    # cfg's loras dir is empty, so both trained entries degrade.
    registry = load_registry(cfg)
    by_id = {s.id: s for s in registry}
    az = by_id["geometric_demo"]
    assert az.lora_name is None
    assert az.default_strength is None
    # prompt_tag/label/id survive the degrade -- only the LoRA-selection half is dropped.
    assert az.prompt_tag == "skua_sty_geometric_demo"
    assert az.label == "Geometric Demo"
    assert any("degrading to prompt-tag-only" in event for event, _kw in log_spy.warnings)
    az_warning = next(kw for event, kw in log_spy.warnings if kw.get("id") == "geometric_demo")
    assert az_warning["lora_name"] == "style_geometric_demo.safetensors"


def test_find_style_returns_none_for_unknown_id(cfg):
    assert find_style(cfg, "does-not-exist") is None


def test_find_style_returns_the_matching_entry(cfg):
    style = find_style(cfg, "ink_lines")
    assert style is not None
    assert style.prompt_tag == "ink_lines"


# ------------------------------------------------------------------ user override layer


def test_user_file_appends_a_new_artist(cfg):
    path = user_artist_styles_path(cfg)
    path.write_text(
        yaml.safe_dump(
            {
                "artists": [
                    {"id": "my_favourite", "label": "my favourite painter", "prompt_tag": "mfp"}
                ]
            }
        ),
        encoding="utf-8",
    )
    registry = load_registry(cfg)
    assert [s.id for s in registry] == [*_SHIPPED_IDS, "my_favourite"]
    mine = next(s for s in registry if s.id == "my_favourite")
    assert mine.prompt_tag == "mfp"
    assert mine.lora_name is None


def test_user_file_cannot_silently_override_a_shipped_id(cfg, log_spy):
    path = user_artist_styles_path(cfg)
    path.write_text(
        yaml.safe_dump(
            {"artists": [{"id": "ink_lines", "label": "hijacked", "prompt_tag": "hijacked_tag"}]}
        ),
        encoding="utf-8",
    )
    registry = load_registry(cfg)
    by_id = {s.id: s for s in registry}
    assert by_id["ink_lines"].label == "Ink Lines"
    assert by_id["ink_lines"].prompt_tag == "ink_lines"
    assert any("collides with a shipped id" in event for event, _kw in log_spy.warnings)


def test_malformed_user_entry_is_skipped_with_warning(cfg, log_spy):
    path = user_artist_styles_path(cfg)
    path.write_text(
        yaml.safe_dump({"artists": [{"id": "no_prompt_tag", "label": "broken"}]}),
        encoding="utf-8",
    )
    registry = load_registry(cfg)
    assert [s.id for s in registry] == _SHIPPED_IDS
    assert any("missing id/label/prompt_tag" in event for event, _kw in log_spy.warnings)


def test_out_of_range_default_strength_is_skipped(cfg, log_spy):
    path = user_artist_styles_path(cfg)
    path.write_text(
        yaml.safe_dump(
            {
                "artists": [
                    {
                        "id": "too_strong",
                        "label": "too strong",
                        "prompt_tag": "too_strong_tag",
                        "lora_name": "does_not_matter.safetensors",
                        "default_strength": 1.5,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    registry = load_registry(cfg)
    assert "too_strong" not in {s.id for s in registry}
    assert any("out-of-range default_strength" in event for event, _kw in log_spy.warnings)


def test_malformed_user_yaml_is_ignored(cfg):
    path = user_artist_styles_path(cfg)
    path.write_text("artists: [unclosed\n", encoding="utf-8")
    registry = load_registry(cfg)
    assert [s.id for s in registry] == _SHIPPED_IDS


def test_missing_user_file_is_a_no_op(cfg):
    assert not user_artist_styles_path(cfg).exists()
    assert [s.id for s in load_registry(cfg)] == _SHIPPED_IDS
