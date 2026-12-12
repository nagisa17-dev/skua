from __future__ import annotations

import json
import shutil

import pytest
import yaml

from skua.comfy.workflow import (
    TEMPLATES_DIR,
    LoraSpec,
    RenderParams,
    load_template,
    render_prompt,
)
from skua.errors import SpecError

BASIC = RenderParams(
    prompt="char01, blue eyes, 1girl, solo, long black hair, white casual dress",
    negative_prompt="lowres, bad anatomy, bad hands, extra fingers, blurry, watermark",
    seed=1234571,
    steps=28,
    cfg=6.0,
    sampler="dpmpp_2m",
    scheduler="karras",
    width=1024,
    height=1536,
    model="juggernautXL_v9.safetensors",
    filename_prefix="01J8XQ7Z9K2M3N4P5Q6R7S8T9V/0007",
    loras=[LoraSpec(name="char01_lora.safetensors", strength=0.80)],
)


@pytest.fixture
def template():
    return load_template("sdxl_txt2img")


def test_template_files_exist_and_parse():
    assert (TEMPLATES_DIR / "sdxl_txt2img.json").is_file()
    assert (TEMPLATES_DIR / "sdxl_txt2img.bind.yaml").is_file()


def test_template_is_valid_api_format(template):
    for node_id, node in template.graph.items():
        assert node_id.isdigit(), node_id
        assert isinstance(node["class_type"], str)
        assert isinstance(node["inputs"], dict)
    classes = {node["class_type"] for node in template.graph.values()}
    assert classes == {
        "KSampler",
        "CheckpointLoaderSimple",
        "EmptyLatentImage",
        "CLIPTextEncode",
        "VAEDecode",
        "SaveImage",
        "LoraLoader",
    }


def test_every_link_points_at_an_existing_node(template):
    for node in template.graph.values():
        for value in node["inputs"].values():
            if isinstance(value, list):
                # ComfyUI's validator requires links to be exactly [node_id, output_index]
                assert len(value) == 2, value
                assert isinstance(value[0], str) and isinstance(value[1], int), value
                assert value[0] in template.graph, value


def test_node_input_sets_match_the_verified_contract(template):
    """Input names come from ComfyUI master; a typo here is a silent HTTP 400 later."""
    expected = {
        "KSampler": {
            "seed",
            "steps",
            "cfg",
            "sampler_name",
            "scheduler",
            "denoise",
            "model",
            "positive",
            "negative",
            "latent_image",
        },
        "CheckpointLoaderSimple": {"ckpt_name"},
        "LoraLoader": {"model", "clip", "lora_name", "strength_model", "strength_clip"},
        "CLIPTextEncode": {"text", "clip"},
        "EmptyLatentImage": {"width", "height", "batch_size"},
        "VAEDecode": {"samples", "vae"},
        "SaveImage": {"filename_prefix", "images"},
    }
    for node in template.graph.values():
        assert set(node["inputs"]) == expected[node["class_type"]], node["class_type"]


def test_verified_wiring_and_output_indices(template):
    """CheckpointLoaderSimple: 0=MODEL 1=CLIP 2=VAE. LoraLoader: 0=MODEL 1=CLIP."""
    by_class = {node["class_type"]: node_id for node_id, node in template.graph.items()}
    ckpt, lora = by_class["CheckpointLoaderSimple"], by_class["LoraLoader"]
    sampler, decode = by_class["KSampler"], by_class["VAEDecode"]
    graph = template.graph
    assert graph[lora]["inputs"]["model"] == [ckpt, 0]
    assert graph[lora]["inputs"]["clip"] == [ckpt, 1]
    assert graph[sampler]["inputs"]["model"] == [lora, 0]
    assert graph[decode]["inputs"]["samples"] == [sampler, 0]
    assert graph[decode]["inputs"]["vae"] == [ckpt, 2]
    assert graph[by_class["SaveImage"]]["inputs"]["images"] == [decode, 0]
    for node in graph.values():
        if node["class_type"] == "CLIPTextEncode":
            assert node["inputs"]["clip"] == [lora, 1]


def test_denoise_is_present_and_unchanged_by_render(template):
    assert template.graph["3"]["inputs"]["denoise"] == 1.0
    assert template.render(BASIC)["3"]["inputs"]["denoise"] == 1.0


def test_every_binding_path_resolves(template):
    for name, path in template.bindings.items():
        cursor = template.graph
        for part in path:
            assert part in cursor, f"binding {name} broken at {part}"
            cursor = cursor[part]
    for slot in template.lora_slots:
        for path in slot.values():
            cursor = template.graph
            for part in path:
                assert part in cursor
                cursor = cursor[part]


def test_render_does_not_mutate_the_template(template):
    before = json.dumps(template.graph, sort_keys=True)
    template.render(BASIC)
    assert json.dumps(template.graph, sort_keys=True) == before


def test_render_applies_every_bound_value(template):
    graph = template.render(BASIC)
    assert graph["6"]["inputs"]["text"] == BASIC.prompt
    assert graph["7"]["inputs"]["text"] == BASIC.negative_prompt
    assert graph["3"]["inputs"]["seed"] == 1234571
    assert graph["3"]["inputs"]["steps"] == 28
    assert graph["3"]["inputs"]["cfg"] == 6.0
    assert graph["3"]["inputs"]["sampler_name"] == "dpmpp_2m"
    assert graph["3"]["inputs"]["scheduler"] == "karras"
    assert graph["5"]["inputs"]["width"] == 1024
    assert graph["5"]["inputs"]["height"] == 1536
    assert graph["4"]["inputs"]["ckpt_name"] == "juggernautXL_v9.safetensors"
    assert graph["9"]["inputs"]["filename_prefix"] == BASIC.filename_prefix


def test_render_preserves_scalar_types(template):
    graph = template.render(BASIC)
    assert isinstance(graph["3"]["inputs"]["seed"], int)
    assert not isinstance(graph["3"]["inputs"]["seed"], bool)
    assert isinstance(graph["3"]["inputs"]["cfg"], float)
    assert isinstance(graph["3"]["inputs"]["steps"], int)
    assert isinstance(graph["5"]["inputs"]["width"], int)


def test_render_coerces_int_into_a_float_slot(template):
    graph = template.render(RenderParams(**{**BASIC.__dict__, "cfg": 7}))
    assert graph["3"]["inputs"]["cfg"] == 7.0
    assert isinstance(graph["3"]["inputs"]["cfg"], float)


def test_render_rejects_a_type_mismatch(template):
    with pytest.raises(SpecError):
        template.render(RenderParams(**{**BASIC.__dict__, "steps": 28.5}))  # type: ignore[arg-type]


def test_render_fills_the_first_lora_slot(template):
    graph = template.render(BASIC)
    assert graph["10"]["inputs"]["lora_name"] == "char01_lora.safetensors"
    assert graph["10"]["inputs"]["strength_model"] == 0.80
    assert graph["10"]["inputs"]["strength_clip"] == 0.80


def test_render_zeroes_unused_lora_slots(template):
    graph = template.render(RenderParams(**{**BASIC.__dict__, "loras": []}))
    assert graph["10"]["inputs"]["strength_model"] == 0.0
    assert graph["10"]["inputs"]["strength_clip"] == 0.0
    assert graph["10"]["inputs"]["lora_name"] == template.graph["10"]["inputs"]["lora_name"]


def test_render_rejects_more_loras_than_slots(template):
    too_many = [LoraSpec("a.safetensors", 0.5), LoraSpec("b.safetensors", 0.5)]
    with pytest.raises(SpecError):
        template.render(RenderParams(**{**BASIC.__dict__, "loras": too_many}))


def test_render_leaves_scheduler_default_when_none(template):
    graph = template.render(RenderParams(**{**BASIC.__dict__, "scheduler": None}))
    assert graph["3"]["inputs"]["scheduler"] == template.graph["3"]["inputs"]["scheduler"]


def test_load_template_unknown_name_raises():
    with pytest.raises(SpecError):
        load_template("does_not_exist")


def test_render_rejects_none_for_a_non_scheduler_field(template):
    """Only `scheduler` may be None; any other None is a caller bug, not a valid render."""
    with pytest.raises(SpecError):
        template.render(RenderParams(**{**BASIC.__dict__, "prompt": None}))  # type: ignore[arg-type]


def test_load_template_rejects_unknown_binding_key(tmp_path):
    shutil.copy(TEMPLATES_DIR / "sdxl_txt2img.json", tmp_path / "sdxl_txt2img.json")
    sidecar = yaml.safe_load((TEMPLATES_DIR / "sdxl_txt2img.bind.yaml").read_text(encoding="utf-8"))
    sidecar["bindings"]["extra_typo"] = ["3", "inputs", "seed"]
    (tmp_path / "sdxl_txt2img.bind.yaml").write_text(yaml.safe_dump(sidecar), encoding="utf-8")
    with pytest.raises(SpecError):
        load_template("sdxl_txt2img", templates_dir=tmp_path)


def test_load_template_rejects_invalid_bind_yaml_syntax(tmp_path):
    shutil.copy(TEMPLATES_DIR / "sdxl_txt2img.json", tmp_path / "sdxl_txt2img.json")
    (tmp_path / "sdxl_txt2img.bind.yaml").write_text("bindings: [unclosed\n", encoding="utf-8")
    with pytest.raises(SpecError):
        load_template("sdxl_txt2img", templates_dir=tmp_path)


def test_load_template_rejects_a_top_level_list_sidecar(tmp_path):
    shutil.copy(TEMPLATES_DIR / "sdxl_txt2img.json", tmp_path / "sdxl_txt2img.json")
    (tmp_path / "sdxl_txt2img.bind.yaml").write_text("- not\n- a\n- mapping\n", encoding="utf-8")
    with pytest.raises(SpecError):
        load_template("sdxl_txt2img", templates_dir=tmp_path)


def test_load_template_rejects_a_binding_path_of_length_one(tmp_path):
    shutil.copy(TEMPLATES_DIR / "sdxl_txt2img.json", tmp_path / "sdxl_txt2img.json")
    sidecar = yaml.safe_load((TEMPLATES_DIR / "sdxl_txt2img.bind.yaml").read_text(encoding="utf-8"))
    sidecar["bindings"]["seed"] = ["3"]  # too short: no field to set on the node
    (tmp_path / "sdxl_txt2img.bind.yaml").write_text(yaml.safe_dump(sidecar), encoding="utf-8")
    with pytest.raises(SpecError):
        load_template("sdxl_txt2img", templates_dir=tmp_path)


def test_render_prompt_substitutes_every_variable():
    text = render_prompt(
        "{character}, 1girl, {hair}, {outfit}, {setting}, {pose}, {lighting}, {style}",
        {
            "character": "char01, blue eyes",
            "hair": "long black hair",
            "outfit": "white casual dress",
            "setting": "studio background",
            "pose": "standing, looking at camera",
            "lighting": "soft daylight",
            "style": "photorealistic",
        },
    )
    assert text.startswith("char01, blue eyes, 1girl, long black hair")
    assert text.endswith("photorealistic")


def test_render_prompt_missing_variable_raises_spec_error():
    with pytest.raises(SpecError) as exc:
        render_prompt("{character} in {setting}", {"character": "char01"})
    assert "setting" in str(exc.value)


def test_render_prompt_reports_all_missing_variables():
    with pytest.raises(SpecError) as exc:
        render_prompt("{a} {b} {c}", {"b": "x"})
    message = str(exc.value)
    assert "a" in message and "c" in message


def test_render_prompt_ignores_extra_variables_and_keeps_literal_braces():
    assert render_prompt("{a} literal {{brace}}", {"a": "x", "unused": "y"}) == "x literal {brace}"


def test_render_prompt_rejects_positional_fields():
    with pytest.raises(SpecError):
        render_prompt("{} of {}", {"a": "x"})


def test_render_prompt_rejects_attribute_access():
    with pytest.raises(SpecError):
        render_prompt("{a.b}", {"a": "x"})


def test_render_prompt_rejects_invalid_format_spec_for_the_value():
    with pytest.raises(SpecError):
        render_prompt("{a:d}", {"a": "not-an-int"})


def test_golden_render_matches(template, golden):
    golden("workflows/sdxl_txt2img__basic.json", template.render(BASIC))


def test_optional_binding_may_be_absent_from_a_sidecar(template):
    """sdxl_txt2img binds neither optional key; loading it must still succeed."""
    assert "rescale_multiplier" not in template.bindings
    assert "style_prompt" not in template.bindings


def test_load_template_accepts_a_declared_optional_binding(tmp_path):
    graph = json.loads((TEMPLATES_DIR / "sdxl_txt2img.json").read_text(encoding="utf-8"))
    graph["11"] = {
        "inputs": {"multiplier": 0.7, "model": ["10", 0]},
        "class_type": "RescaleCFG",
        "_meta": {"title": "RescaleCFG"},
    }
    (tmp_path / "t.json").write_text(json.dumps(graph), encoding="utf-8")
    sidecar = yaml.safe_load((TEMPLATES_DIR / "sdxl_txt2img.bind.yaml").read_text(encoding="utf-8"))
    sidecar["bindings"]["rescale_multiplier"] = ["11", "inputs", "multiplier"]
    (tmp_path / "t.bind.yaml").write_text(yaml.safe_dump(sidecar), encoding="utf-8")

    loaded = load_template("t", templates_dir=tmp_path)
    assert loaded.bindings["rescale_multiplier"] == ["11", "inputs", "multiplier"]
    rendered = loaded.render(RenderParams(**{**BASIC.__dict__, "rescale_multiplier": 0.55}))
    assert rendered["11"]["inputs"]["multiplier"] == 0.55


def test_optional_binding_none_keeps_the_template_default(tmp_path):
    graph = json.loads((TEMPLATES_DIR / "sdxl_txt2img.json").read_text(encoding="utf-8"))
    graph["11"] = {
        "inputs": {"multiplier": 0.7, "model": ["10", 0]},
        "class_type": "RescaleCFG",
        "_meta": {"title": "RescaleCFG"},
    }
    (tmp_path / "t.json").write_text(json.dumps(graph), encoding="utf-8")
    sidecar = yaml.safe_load((TEMPLATES_DIR / "sdxl_txt2img.bind.yaml").read_text(encoding="utf-8"))
    sidecar["bindings"]["rescale_multiplier"] = ["11", "inputs", "multiplier"]
    (tmp_path / "t.bind.yaml").write_text(yaml.safe_dump(sidecar), encoding="utf-8")

    loaded = load_template("t", templates_dir=tmp_path)
    rendered = loaded.render(BASIC)  # rescale_multiplier defaults to None
    assert rendered["11"]["inputs"]["multiplier"] == 0.7


def test_load_template_still_rejects_a_genuinely_unknown_binding(tmp_path):
    """The optional allowance must not turn into 'anything goes'."""
    shutil.copy(TEMPLATES_DIR / "sdxl_txt2img.json", tmp_path / "sdxl_txt2img.json")
    sidecar = yaml.safe_load((TEMPLATES_DIR / "sdxl_txt2img.bind.yaml").read_text(encoding="utf-8"))
    sidecar["bindings"]["rescale_multiplyer"] = ["3", "inputs", "cfg"]  # typo
    (tmp_path / "sdxl_txt2img.bind.yaml").write_text(yaml.safe_dump(sidecar), encoding="utf-8")
    with pytest.raises(SpecError):
        load_template("sdxl_txt2img", templates_dir=tmp_path)


def test_load_template_rejects_unknown_top_level_sidecar_key(tmp_path):
    """A typo'd top-level section (e.g. `mirorrs:`) must be rejected loudly, not silently
    ignored -- silently ignoring it leaves `template.mirrors == {}` with no error at all."""
    shutil.copy(TEMPLATES_DIR / "sdxl_txt2img.json", tmp_path / "sdxl_txt2img.json")
    sidecar = yaml.safe_load((TEMPLATES_DIR / "sdxl_txt2img.bind.yaml").read_text(encoding="utf-8"))
    sidecar["mirorrs"] = sidecar.pop("mirrors", {})  # exact-typo repro
    (tmp_path / "sdxl_txt2img.bind.yaml").write_text(yaml.safe_dump(sidecar), encoding="utf-8")
    with pytest.raises(SpecError) as exc:
        load_template("sdxl_txt2img", templates_dir=tmp_path)
    message = str(exc.value)
    assert "mirorrs" in message
    assert "sdxl_txt2img" in message or str(tmp_path) in message


def test_load_template_rejects_multiple_unknown_top_level_sidecar_keys(tmp_path):
    shutil.copy(TEMPLATES_DIR / "sdxl_txt2img.json", tmp_path / "sdxl_txt2img.json")
    sidecar = yaml.safe_load((TEMPLATES_DIR / "sdxl_txt2img.bind.yaml").read_text(encoding="utf-8"))
    sidecar["extra_section_one"] = {}
    sidecar["extra_section_two"] = {}
    (tmp_path / "sdxl_txt2img.bind.yaml").write_text(yaml.safe_dump(sidecar), encoding="utf-8")
    with pytest.raises(SpecError) as exc:
        load_template("sdxl_txt2img", templates_dir=tmp_path)
    message = str(exc.value)
    assert "extra_section_one" in message
    assert "extra_section_two" in message


def test_no_binding_key_shares_a_path_with_another_primary_or_mirror():
    """Ordering-invariance (`render` applies bound values in `dict` insertion order) only
    holds because no two binding keys ever write the same path: if they did, whichever key
    happened to iterate last would silently win and the result would depend on dict order.
    Currently true for every shipped template -- this guards it staying true as templates are
    added, rather than documenting it only in a comment."""
    for bind_path in sorted(TEMPLATES_DIR.glob("*.bind.yaml")):
        name = bind_path.name.removesuffix(".bind.yaml")
        template = load_template(name)
        primary_paths = [tuple(path) for path in template.bindings.values()]
        assert len(primary_paths) == len(set(primary_paths)), name
        mirror_paths = [tuple(path) for paths in template.mirrors.values() for path in paths]
        assert set(primary_paths).isdisjoint(mirror_paths), name
