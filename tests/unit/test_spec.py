from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from skua.errors import SpecError
from skua.generate.spec import canonical_json, load_spec, parse_spec, spec_hash

REPO_ROOT = Path(__file__).resolve().parents[2]


def base_spec() -> dict[str, Any]:
    return {
        "version": 1,
        "name": "char01-studio-01",
        "workflow": "sdxl_txt2img",
        "model": "juggernautXL_v9.safetensors",
        "content_grade": "general",
        "loras": [{"name": "char01_lora.safetensors", "strength": 0.80}],
        "prompt_template": "{character}, 1girl, solo, {hair}, {outfit}",
        "negative_prompt": "lowres, blurry",
        "variables": {
            "character": ["char01, blue eyes"],
            "hair": ["long black hair", "ponytail"],
            "outfit": ["white casual dress", "denim jacket"],
        },
        "params": {
            "steps": 28,
            "cfg": 6.0,
            "sampler": "dpmpp_2m",
            "scheduler": "karras",
            "width": 1024,
            "height": 1536,
        },
        "expand": "matrix",
        "count": None,
        "seeds": {"policy": "incrementing", "base": 1234567, "per_variant": 1},
    }


def test_demo_spec_parses() -> None:
    spec = load_spec(REPO_ROOT / "specs" / "demo.yaml")
    assert spec.name == "mock-demo"
    assert spec.workflow == "sdxl_txt2img"
    assert spec.expand == "matrix"
    assert spec.seeds.policy == "incrementing"
    assert spec.seeds.per_variant == 1
    assert spec.params.width == 512
    assert spec.loras[0].name == "mock-lora.safetensors"
    assert spec.loras[0].strength == pytest.approx(0.80)
    assert spec.variables["lighting"] == ["morning light", "light at dusk"]


def test_params_axes_and_scalars_split_by_type() -> None:
    data = base_spec()
    data["params"]["steps"] = [24, 28]
    spec = parse_spec(data)
    assert spec.params.axes() == [("steps", [24, 28])]
    assert spec.params.scalars() == {
        "cfg": 6.0,
        "sampler": "dpmpp_2m",
        "scheduler": "karras",
        "width": 1024,
        "height": 1536,
    }


def test_list_params_use_yaml_key_order_for_axes() -> None:
    # the axis order `comfy render-workflow --index N` exposes is YAML file order
    data = base_spec()
    data["params"] = {
        "cfg": [5.0, 6.0],
        "sampler": "dpmpp_2m",
        "steps": [24, 28],
        "scheduler": "karras",
        "width": 1024,
        "height": 1536,
    }
    spec = parse_spec(data)
    assert spec.params.axes() == [("cfg", [5.0, 6.0]), ("steps", [24, 28])]
    assert spec.params.axis_order() == ["cfg", "sampler", "steps", "scheduler", "width", "height"]


def test_spec_hash_ignores_params_key_order() -> None:
    a = base_spec()
    b = base_spec()
    b["params"] = dict(reversed(list(b["params"].items())))
    assert spec_hash(parse_spec(a)) == spec_hash(parse_spec(b))
    assert "declared_order" not in canonical_json(parse_spec(a))


def test_bad_expand_rejected() -> None:
    data = base_spec()
    data["expand"] = "cartesian"
    with pytest.raises(SpecError, match="expand"):
        parse_spec(data)


def test_random_requires_count() -> None:
    data = base_spec()
    data["expand"] = "random"
    with pytest.raises(SpecError, match="count is required"):
        parse_spec(data)
    data["count"] = 5
    assert parse_spec(data).count == 5


def test_count_must_be_positive() -> None:
    data = base_spec()
    data["count"] = 0
    with pytest.raises(SpecError, match="count must be >= 1"):
        parse_spec(data)


def test_zip_requires_equal_lengths_or_broadcast() -> None:
    data = base_spec()
    data["expand"] = "zip"
    data["variables"]["outfit"] = ["a", "b", "c"]
    with pytest.raises(SpecError, match="equal list lengths"):
        parse_spec(data)

    ok = base_spec()
    ok["expand"] = "zip"
    ok["variables"]["character"] = ["char01, blue eyes"]  # length 1 broadcasts
    assert parse_spec(ok).expand == "zip"


def test_bad_seed_policy_rejected() -> None:
    data = base_spec()
    data["seeds"]["policy"] = "shuffled"
    with pytest.raises(SpecError, match=r"seeds\.policy"):
        parse_spec(data)


def test_lora_entries_must_have_name_and_strength() -> None:
    data = base_spec()
    data["loras"] = [{"strength": 0.5}]
    with pytest.raises(SpecError, match=r"loras\.0\.name"):
        parse_spec(data)

    data["loras"] = ["char01_lora.safetensors"]
    with pytest.raises(SpecError, match=r"loras\.0"):
        parse_spec(data)


def test_variables_must_declare_character_and_cover_template() -> None:
    data = base_spec()
    del data["variables"]["character"]
    data["prompt_template"] = "{hair}, {outfit}"
    with pytest.raises(SpecError, match="must include 'character'"):
        parse_spec(data)

    data = base_spec()
    data["prompt_template"] = "{character}, {lighting}"
    with pytest.raises(SpecError, match="undeclared variables"):
        parse_spec(data)

    data = base_spec()
    data["variables"]["hair"] = []
    with pytest.raises(SpecError, match="at least one value"):
        parse_spec(data)


def test_spec_hash_is_stable_across_key_order_and_whitespace(tmp_path: Path) -> None:
    a = parse_spec(base_spec())
    reordered = dict(reversed(list(base_spec().items())))
    b = parse_spec(reordered)
    assert spec_hash(a) == spec_hash(b)

    yaml_a = tmp_path / "a.yaml"
    yaml_b = tmp_path / "b.yaml"
    yaml_a.write_text(
        "name: t\nmodel: m.safetensors\nprompt_template: '{character}'\n"
        "variables: {character: [c1]}\n",
        encoding="utf-8",
    )
    yaml_b.write_text(
        "\n\nmodel:    m.safetensors\n\nvariables:\n  character:\n    - c1\n"
        "prompt_template: '{character}'\nname: t\n",
        encoding="utf-8",
    )
    assert spec_hash(load_spec(yaml_a)) == spec_hash(load_spec(yaml_b))
    assert len(spec_hash(load_spec(yaml_a))) == 64


def test_spec_hash_changes_with_name() -> None:
    a = parse_spec(base_spec())
    renamed = a.model_copy(update={"name": "char01-studio-01#2"})
    assert spec_hash(a) != spec_hash(renamed)
    assert '"name":"char01-studio-01#2"' in canonical_json(renamed)


def test_load_spec_rejects_non_mapping_and_bad_yaml(tmp_path: Path) -> None:
    bad = tmp_path / "list.yaml"
    bad.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(SpecError, match="must be a mapping"):
        load_spec(bad)

    broken = tmp_path / "broken.yaml"
    broken.write_text("name: [unclosed\n", encoding="utf-8")
    with pytest.raises(SpecError, match="invalid YAML"):
        load_spec(broken)
