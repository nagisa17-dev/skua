from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from skua.comfy.workflow import LoraSpec, RenderParams, load_template
from skua.config import PlaygroundConfig, PlaygroundPreset, load_config
from skua.db.engine import connect
from skua.errors import SpecError
from skua.generate.matrix import expand
from skua.playground.app import create_app
from skua.playground.artists import (
    delete_combo,
    format_weighted,
    load_combos,
    render_artists,
    save_combo,
)
from skua.playground.spec_builder import PromptBlocks, build_batch_spec, three_split_workflow
from skua.storage.local import LocalStorage

_SD = "sd_xl_base_1.0.safetensors"
_VPRED = "noobaiXLVpred-v1.0.safetensors"

_EPS_PRESET = PlaygroundPreset(id="eps", label="eps", model=_SD)
_VPRED_PRESET = PlaygroundPreset(
    id="vp",
    label="v",
    model=_VPRED,
    workflow="sdxl_vpred_txt2img",
    prediction="v",
    cfg=4.0,
    sampler="euler",
    scheduler="normal",
    rescale_multiplier=0.7,
)


def _pg():
    return PlaygroundConfig(models=[_SD, _VPRED], lora_name="char01_lora.safetensors")


def _by_class(graph):
    return {node["class_type"]: nid for nid, node in graph.items()}


BASIC = RenderParams(
    prompt="a girl",
    negative_prompt="lowres",
    seed=1,
    steps=28,
    cfg=6.0,
    sampler="dpmpp_2m",
    scheduler="karras",
    width=1024,
    height=1024,
    model=_SD,
    filename_prefix="skua/0001",
    loras=[LoraSpec(name="char01_lora.safetensors", strength=0.7)],
)


@pytest.mark.parametrize("name", ["sdxl_txt2img_3split", "sdxl_vpred_txt2img_3split"])
def test_3split_template_routes_the_main_prompt_as_conditioning_to(name):
    """BREAK semantics: the artist block is APPENDED, so it is conditioning_from."""
    graph = load_template(name).graph
    ids = _by_class(graph)
    concat, ksampler = ids["ConditioningConcat"], ids["KSampler"]
    main_text_node = graph[concat]["inputs"]["conditioning_to"][0]
    style_text_node = graph[concat]["inputs"]["conditioning_from"][0]
    assert main_text_node != style_text_node
    assert graph[ksampler]["inputs"]["positive"] == [concat, 0]
    # The negative path must NOT go through the concat.
    assert graph[ksampler]["inputs"]["negative"][0] != concat


@pytest.mark.parametrize("name", ["sdxl_txt2img_3split", "sdxl_vpred_txt2img_3split"])
def test_3split_template_binds_prompt_and_style_prompt_to_different_nodes(name):
    template = load_template(name)
    assert "style_prompt" in template.bindings
    assert template.bindings["prompt"][0] != template.bindings["style_prompt"][0]
    rendered = template.render(
        RenderParams(**{**BASIC.__dict__, "style_prompt": "by some painter"})
    )
    ids = _by_class(rendered)
    concat = rendered[ids["ConditioningConcat"]]
    style_node = concat["inputs"]["conditioning_from"][0]
    assert rendered[style_node]["inputs"]["text"] == "by some painter"
    main_node = concat["inputs"]["conditioning_to"][0]
    assert rendered[main_node]["inputs"]["text"] == "a girl"


@pytest.mark.parametrize("name", ["sdxl_txt2img_3split", "sdxl_vpred_txt2img_3split"])
def test_3split_templates_keep_every_clip_encode_on_the_lora_clip(name):
    graph = load_template(name).graph
    lora = _by_class(graph)["LoraLoader"]
    encodes = [n for n in graph.values() if n["class_type"] == "CLIPTextEncode"]
    assert len(encodes) == 3  # positive, negative, style
    assert all(n["inputs"]["clip"] == [lora, 1] for n in encodes)


def test_vpred_3split_still_chains_model_sampling_and_rescale():
    graph = load_template("sdxl_vpred_txt2img_3split").graph
    ids = _by_class(graph)
    assert graph[ids["ModelSamplingDiscrete"]]["inputs"]["model"] == [ids["LoraLoader"], 0]
    assert graph[ids["RescaleCFG"]]["inputs"]["model"] == [ids["ModelSamplingDiscrete"], 0]
    assert graph[ids["KSampler"]]["inputs"]["model"] == [ids["RescaleCFG"], 0]
    assert "rescale_multiplier" in load_template("sdxl_vpred_txt2img_3split").bindings


def test_three_split_workflow_name_derivation():
    assert three_split_workflow("sdxl_txt2img") == "sdxl_txt2img_3split"
    assert three_split_workflow("sdxl_vpred_txt2img") == "sdxl_vpred_txt2img_3split"


# ------------------------------------------------------------------ 3-split spec building


def test_blocks_with_a_style_block_select_the_3split_template():
    spec = build_batch_spec(
        prompt="",
        negative=None,
        style="none",
        model=_SD,
        lora_strength=0,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg(),
        preset=_EPS_PRESET,
        blocks=PromptBlocks(quality="masterpiece", content="a girl", style="(by painter:1.2)"),
    )
    assert spec.workflow == "sdxl_txt2img_3split"
    assert spec.render_extra.style_prompt == "(by painter:1.2)"


def test_blocks_with_a_style_block_on_a_vpred_preset_select_the_vpred_3split_template():
    spec = build_batch_spec(
        prompt="",
        negative=None,
        style="none",
        model=_VPRED,
        lora_strength=0,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg(),
        preset=_VPRED_PRESET,
        blocks=PromptBlocks(quality="masterpiece", content="a girl", style="(by painter:1.2)"),
    )
    assert spec.workflow == "sdxl_vpred_txt2img_3split"
    assert spec.render_extra.rescale_multiplier == 0.7
    assert spec.render_extra.style_prompt == "(by painter:1.2)"


def test_a_style_block_on_a_preset_whose_3split_template_is_missing_fails_at_build_time():
    """A preset whose workflow has no matching `_3split` template pair is a
    config-authoring mistake -- it must surface as a SpecError (-> 422) right here, naming
    the preset and the missing template, not fail mid-batch during rendering."""
    ghost_preset = PlaygroundPreset(
        id="ghost", label="ghost", model=_SD, workflow="no_such_workflow"
    )
    with pytest.raises(SpecError, match="ghost"):
        build_batch_spec(
            prompt="",
            negative=None,
            style="none",
            model=_SD,
            lora_strength=0,
            seed=1,
            count=1,
            size="1024x1024",
            config=_pg(),
            preset=ghost_preset,
            blocks=PromptBlocks(quality="", content="a girl", style="by painter"),
        )


def test_blocks_without_a_style_block_keep_the_plain_template():
    """No [C] means no concat needed; do not pay for a node we would feed an empty string."""
    spec = build_batch_spec(
        prompt="",
        negative=None,
        style="none",
        model=_SD,
        lora_strength=0,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg(),
        preset=_EPS_PRESET,
        blocks=PromptBlocks(quality="masterpiece", content="a girl", style="   "),
    )
    assert spec.workflow == "sdxl_txt2img"
    assert spec.render_extra.style_prompt is None


def test_the_quality_block_is_a_variable_not_template_text():
    """A literal brace in [A] must not reach string.Formatter."""
    spec = build_batch_spec(
        prompt="",
        negative=None,
        style="none",
        model=_SD,
        lora_strength=0,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg(),
        preset=_EPS_PRESET,
        blocks=PromptBlocks(quality="{weird} quality", content="a girl", style=""),
    )
    planned = expand(spec)
    assert len(planned) == 1
    assert planned[0].prompt == "{weird} quality, a girl"


def test_a_brace_in_the_content_block_still_passes_through():
    spec = build_batch_spec(
        prompt="",
        negative=None,
        style="none",
        model=_SD,
        lora_strength=0,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg(),
        preset=_EPS_PRESET,
        blocks=PromptBlocks(quality="", content="a {weird} girl", style=""),
    )
    assert expand(spec)[0].prompt == "a {weird} girl"


def test_an_empty_quality_block_falls_back_to_the_preset_tags():
    preset = PlaygroundPreset(
        id="p", label="P", model=_SD, quality_tags="masterpiece, best quality"
    )
    spec = build_batch_spec(
        prompt="",
        negative=None,
        style="none",
        model=_SD,
        lora_strength=0,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg(),
        preset=preset,
        blocks=PromptBlocks(quality="", content="a girl", style=""),
    )
    assert expand(spec)[0].prompt == "masterpiece, best quality, a girl"


def test_blocks_with_an_empty_content_block_is_rejected():
    with pytest.raises(SpecError):
        build_batch_spec(
            prompt="",
            negative=None,
            style="none",
            model=_SD,
            lora_strength=0,
            seed=1,
            count=1,
            size="1024x1024",
            config=_pg(),
            preset=_EPS_PRESET,
            blocks=PromptBlocks(quality="masterpiece", content="   ", style=""),
        )


def test_passing_no_blocks_is_exactly_the_old_single_prompt_behaviour():
    spec = build_batch_spec(
        prompt="a girl",
        negative=None,
        style="photo",
        model=_SD,
        lora_strength=0,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg(),
    )
    assert spec.workflow == "sdxl_txt2img"
    assert spec.prompt_template == (
        "{character}, photorealistic, detailed skin, 85mm, shallow depth of field"
    )


# ------------------------------------------------------------------ artist blender


def test_render_artists_emits_weighted_syntax_and_omits_weight_one():
    assert render_artists([{"tag": "by a", "weight": 1.0}]) == "by a"
    assert render_artists([{"tag": "by a", "weight": 1.2}]) == "(by a:1.2)"
    assert (
        render_artists([{"tag": "by a", "weight": 1.2}, {"tag": "by b", "weight": 0.8}])
        == "(by a:1.2), (by b:0.8)"
    )


def test_render_artists_rounds_to_two_decimals():
    assert render_artists([{"tag": "by a", "weight": 1.15}]) == "(by a:1.15)"
    assert render_artists([{"tag": "by a", "weight": 1.2000000000000002}]) == "(by a:1.2)"


def test_format_weighted_escapes_literal_parens_inside_the_tag():
    """A tag that carries its own parens (a character disambiguator, say) must not be
    mistaken for attention-weight syntax once wrapped."""
    assert format_weighted("chen (touhou)", 1.2) == "(chen \\(touhou\\):1.2)"


def test_format_weighted_reweights_an_already_weighted_tag_without_double_wrapping():
    assert format_weighted("(a:1.2)", 0.8) == "(a:0.8)"


def test_weighted_form_regex_does_not_match_a_multi_tag_string():
    """ "(a:1.2), (b:0.8)" is two already-rendered tags concatenated, not one weighted tag --
    the unescaped ")" then "(" in the middle must break the match, or a re-weight would
    swallow both tags as a single "core" and discard one of their weights."""
    from skua.playground.artists import _WEIGHTED_FORM

    assert _WEIGHTED_FORM.match("(a:1.2), (b:0.8)") is None
    assert _WEIGHTED_FORM.match("(a:1.2)") is not None
    assert _WEIGHTED_FORM.match("(chen \\(touhou\\):1.2)") is not None


def test_format_weighted_on_a_multi_tag_string_escapes_it_as_plain_text_not_a_wrapper():
    assert format_weighted("(a:1.2), (b:0.8)", 1.3) == "(\\(a\\:1.2\\), \\(b\\:0.8\\):1.3)"


@pytest.fixture
def studio_cfg(tmp_path):
    return load_config(
        overrides={
            "paths": {"data_root": str(tmp_path / "data"), "db_path": str(tmp_path / "skua.db")}
        }
    )


def test_artist_combos_save_load_and_delete(studio_cfg):
    assert load_combos(studio_cfg) == []
    save_combo(studio_cfg, "내 조합", [{"tag": "by a", "weight": 1.2}])
    combos = load_combos(studio_cfg)
    assert [c.name for c in combos] == ["내 조합"]
    assert combos[0].artists == [{"tag": "by a", "weight": 1.2}]
    assert delete_combo(studio_cfg, "내 조합") == []


def test_load_combos_skips_malformed_entries_but_keeps_valid_siblings(studio_cfg):
    """A hand-edited (or half-written) combos file must never brick the feature: a missing
    weight, a non-numeric weight, or a non-dict artist entry is dropped with a log warning,
    not a crash -- and its well-formed siblings still load."""
    from skua.playground.store import playground_dir, write_json_atomic

    write_json_atomic(
        playground_dir(studio_cfg) / "artist_combos.json",
        [
            {
                "name": "mixed",
                "artists": [
                    {"tag": "good one", "weight": 1.2},
                    {"tag": "missing weight"},
                    {"tag": "bad weight", "weight": "not-a-number"},
                    "not a dict",
                    {"tag": "good two", "weight": 0.9},
                ],
            }
        ],
    )
    combos = load_combos(studio_cfg)
    assert [c.name for c in combos] == ["mixed"]
    assert combos[0].artists == [
        {"tag": "good one", "weight": 1.2},
        {"tag": "good two", "weight": 0.9},
    ]


def test_saving_the_same_combo_name_twice_upserts(studio_cfg):
    save_combo(studio_cfg, "x", [{"tag": "by a", "weight": 1.0}])
    combos = save_combo(studio_cfg, "x", [{"tag": "by b", "weight": 0.9}])
    assert len(combos) == 1
    assert combos[0].artists[0]["tag"] == "by b"


def test_deleting_an_unknown_combo_is_a_no_op(studio_cfg):
    save_combo(studio_cfg, "x", [{"tag": "by a", "weight": 1.0}])
    assert [c.name for c in delete_combo(studio_cfg, "없음")] == ["x"]


@pytest.fixture
def studio_client(studio_cfg):
    db_path = Path(studio_cfg.paths.db_path)
    connect(db_path).close()
    client = TestClient(
        create_app(db_path, LocalStorage(root=Path(studio_cfg.paths.data_root)), studio_cfg)
    )
    yield client
    client.close()


def test_artist_combo_crud_round_trip_over_http(studio_client):
    assert studio_client.get("/api/artist-combos").json() == {"combos": []}
    posted = studio_client.post(
        "/api/artist-combos",
        json={
            "name": "느낌1",
            "artists": [{"tag": "by a", "weight": 1.2}, {"tag": "by b", "weight": 0.8}],
        },
    )
    assert posted.status_code == 200
    assert posted.json()["combos"][0]["name"] == "느낌1"
    assert studio_client.delete("/api/artist-combos/느낌1").json() == {"combos": []}


@pytest.mark.parametrize(
    "payload",
    [
        {"name": "", "artists": [{"tag": "by a", "weight": 1.0}]},
        {"name": "x", "artists": []},
        {"name": "x", "artists": [{"tag": "a", "weight": 1.0}] * 5},
        {"name": "x", "artists": [{"tag": "a", "weight": 1.6}]},
        {"name": "x", "artists": [{"tag": "a", "weight": 0.4}]},
        {"name": "x", "artists": [{"tag": "", "weight": 1.0}]},
    ],
)
def test_artist_combo_post_rejects_bad_payloads_with_422(studio_client, payload):
    assert studio_client.post("/api/artist-combos", json=payload).status_code == 422


def test_generate_accepts_blocks_without_a_top_level_prompt(studio_client, monkeypatch):
    from skua.generate.runner import RunReport
    from skua.playground import app as playground_app_module

    def fake_run(repo, storage, client, batch_id, config, on_progress=None, cancel_event=None):
        for image in repo.images(batch_id=batch_id):
            repo.transition(image.id, allowed_from={"planned"}, to="generating", actor="t")
            repo.transition(image.id, allowed_from={"generating"}, to="generated", actor="t")
        return RunReport(generated=1, failed=0, skipped=0)

    monkeypatch.setattr(playground_app_module, "run_batch", fake_run)
    r = studio_client.post(
        "/api/generate",
        json={"blocks": {"quality": "masterpiece", "content": "a girl", "style": "by a"}},
    )
    assert r.status_code == 200
    studio_client.app.state.last_thread.join(timeout=5)


def test_generate_with_neither_prompt_nor_blocks_is_422(studio_client):
    assert studio_client.post("/api/generate", json={}).status_code == 422
