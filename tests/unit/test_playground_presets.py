from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from skua.comfy.workflow import TEMPLATES_DIR, LoraSpec, RenderParams, load_template
from skua.config import PlaygroundConfig, PlaygroundPreset, load_config
from skua.generate.runner import batch_render_extra, build_spec_json
from skua.generate.spec import RenderExtraSpec, parse_spec, spec_hash
from skua.playground.presets import find_preset, legacy_preset, resolve_presets
from skua.playground.spec_builder import build_batch_spec

VPRED = "sdxl_vpred_txt2img"

BASIC = RenderParams(
    prompt="a girl",
    negative_prompt="lowres",
    seed=42,
    steps=28,
    cfg=4.0,
    sampler="euler",
    scheduler="normal",
    width=1024,
    height=1024,
    model="some-vpred.safetensors",
    filename_prefix="skua/0001",
    loras=[LoraSpec(name="char01_lora.safetensors", strength=0.7)],
)


def _by_class(graph: dict) -> dict[str, str]:
    return {node["class_type"]: node_id for node_id, node in graph.items()}


def test_every_shipped_template_loads_and_all_binding_paths_resolve():
    """A guard for the whole templates/ directory, not just the one under test —
    a broken node id in any sidecar (binding or mirror) is a runtime SpecError otherwise."""

    def _resolve(graph: object, path: list[str], label: str) -> None:
        cursor: object = graph
        for part in path:
            assert isinstance(cursor, dict) and part in cursor, f"{label} @ {part}"
            cursor = cursor[part]

    names = sorted(p.stem for p in Path(TEMPLATES_DIR).glob("*.json"))
    assert VPRED in names
    for name in names:
        template = load_template(name)
        for key, path in template.bindings.items():
            _resolve(template.graph, path, f"{name}.{key}")
        for key, paths in template.mirrors.items():
            for index, path in enumerate(paths):
                _resolve(template.graph, path, f"{name}.{key}.mirror[{index}]")
        for slot in template.lora_slots:
            for path in slot.values():
                _resolve(template.graph, path, f"{name}.lora")


def test_vpred_template_chains_model_sampling_then_rescale_into_the_sampler():
    graph = load_template(VPRED).graph
    ids = _by_class(graph)
    ckpt, lora = ids["CheckpointLoaderSimple"], ids["LoraLoader"]
    msd, rescale, ksampler = ids["ModelSamplingDiscrete"], ids["RescaleCFG"], ids["KSampler"]
    assert graph[lora]["inputs"]["model"] == [ckpt, 0]
    assert graph[msd]["inputs"]["model"] == [lora, 0]
    assert graph[rescale]["inputs"]["model"] == [msd, 0]
    assert graph[ksampler]["inputs"]["model"] == [rescale, 0]
    # CLIP still comes off the LoRA loader, VAE still off the checkpoint.
    for node in graph.values():
        if node["class_type"] == "CLIPTextEncode":
            assert node["inputs"]["clip"] == [lora, 1]
    assert graph[ids["VAEDecode"]]["inputs"]["vae"] == [ckpt, 2]


def test_vpred_template_declares_v_prediction_and_zsnr():
    graph = load_template(VPRED).graph
    msd = graph[_by_class(graph)["ModelSamplingDiscrete"]]
    assert msd["inputs"]["sampling"] == "v_prediction"
    assert msd["inputs"]["zsnr"] is True


def test_vpred_template_binds_the_rescale_multiplier():
    template = load_template(VPRED)
    assert "rescale_multiplier" in template.bindings
    rendered = template.render(RenderParams(**{**BASIC.__dict__, "rescale_multiplier": 0.7}))
    rescale = rendered[_by_class(rendered)["RescaleCFG"]]
    assert rescale["inputs"]["multiplier"] == 0.7


def test_vpred_template_is_stable_json():
    """The JSON must stay a byte-for-byte re-exportable API-format graph."""
    raw = (Path(TEMPLATES_DIR) / f"{VPRED}.json").read_text(encoding="utf-8")
    assert json.loads(raw)  # parses
    assert raw.endswith("\n")


def _minimal_spec_dict(**over: Any) -> dict[str, Any]:
    base = {
        "name": "t",
        "model": "m.safetensors",
        "prompt_template": "{character}",
        "variables": {"character": ["a girl"]},
    }
    return base | over


def test_render_extra_defaults_to_all_none():
    spec = parse_spec(_minimal_spec_dict())
    assert spec.render_extra == RenderExtraSpec()
    assert spec.render_extra.rescale_multiplier is None
    assert spec.render_extra.style_prompt is None


def test_render_extra_is_part_of_batch_identity():
    """Two requests that differ only in RescaleCFG strength are different images, so
    they must be different batches -- plan_batch dedupes on spec_hash."""
    plain = parse_spec(_minimal_spec_dict())
    tuned = parse_spec(_minimal_spec_dict(render_extra={"rescale_multiplier": 0.7}))
    assert spec_hash(plain) != spec_hash(tuned)


def test_render_extra_rejects_an_unknown_key():
    from skua.errors import SpecError

    with pytest.raises(SpecError):
        parse_spec(_minimal_spec_dict(render_extra={"rescale_multiplyer": 0.7}))


def test_batch_render_extra_round_trips_through_spec_json():
    from skua.db.models import Batch

    spec = parse_spec(
        _minimal_spec_dict(
            render_extra={"rescale_multiplier": 0.55, "style_prompt": "by some artist"}
        )
    )
    snapshot = build_spec_json(spec, load_config())
    batch = Batch(
        id="B",
        name="t",
        spec_path=None,
        spec_json=snapshot,
        spec_hash="h",
        workflow_template="sdxl_vpred_txt2img",
        status="pending",
        planned_count=1,
        created_at="2026-08-27T00:00:00Z",
        updated_at="2026-08-27T00:00:00Z",
        completed_at=None,
    )
    extra = batch_render_extra(batch)
    assert extra.rescale_multiplier == 0.55
    assert extra.style_prompt == "by some artist"


def test_batch_render_extra_on_a_legacy_snapshot_is_all_none():
    """Batches planned before this feature have no render_extra key in spec_json."""
    from skua.db.models import Batch

    batch = Batch(
        id="B",
        name="t",
        spec_path=None,
        spec_json='{"spec":{},"config":{}}',
        spec_hash="h",
        workflow_template="sdxl_txt2img",
        status="pending",
        planned_count=1,
        created_at="2026-08-27T00:00:00Z",
        updated_at="2026-08-27T00:00:00Z",
        completed_at=None,
    )
    assert batch_render_extra(batch) == RenderExtraSpec()


_SD = "sd_xl_base_1.0.safetensors"
_ANIMAGINE = "animagine-xl-4.0.safetensors"
_NOOBAI = "NoobAI-XL-v1.1.safetensors"
_NOOBAI_VPRED = "noobaiXLVpred-v1.0.safetensors"


def test_preset_defaults_are_the_eps_sdxl_defaults():
    preset = PlaygroundPreset(id="p", label="테스트", model=_SD)
    assert preset.workflow == "sdxl_txt2img"
    assert preset.prediction == "eps"
    assert (preset.steps, preset.cfg, preset.sampler, preset.scheduler) == (
        28,
        6.0,
        "dpmpp_2m",
        "karras",
    )
    assert preset.rescale_multiplier is None


def test_a_v_prediction_preset_must_name_a_vpred_workflow():
    """The whole point of the preset system: you cannot pair a v-pred checkpoint with
    the eps graph by editing one field and forgetting another."""
    with pytest.raises(ValueError):
        PlaygroundConfig(
            presets=[PlaygroundPreset(id="bad", label="나쁨", model=_NOOBAI_VPRED, prediction="v")]
        )


def test_a_v_prediction_preset_with_the_vpred_workflow_is_accepted():
    cfg = PlaygroundConfig(
        models=[_NOOBAI_VPRED],
        presets=[
            PlaygroundPreset(
                id="noobai-vpred",
                label="NoobAI v-pred",
                model=_NOOBAI_VPRED,
                workflow="sdxl_vpred_txt2img",
                prediction="v",
                cfg=4.0,
                sampler="euler",
                scheduler="normal",
                rescale_multiplier=0.7,
            )
        ],
    )
    assert cfg.presets[0].rescale_multiplier == 0.7


def test_an_eps_prediction_preset_must_not_name_a_vpred_workflow():
    """The symmetric mistake burns just as badly: an eps checkpoint pushed through
    ModelSamplingDiscrete(v_prediction) + RescaleCFG is wrong in the other direction."""
    with pytest.raises(ValueError):
        PlaygroundConfig(
            models=[_SD],
            presets=[
                PlaygroundPreset(
                    id="bad-eps",
                    label="나쁨",
                    model=_SD,
                    workflow="sdxl_vpred_txt2img",
                    prediction="eps",
                )
            ],
        )


def test_a_preset_model_must_be_in_playground_models():
    with pytest.raises(ValueError, match="not-configured"):
        PlaygroundConfig(
            models=[_SD],
            presets=[
                PlaygroundPreset(id="orphan", label="고아", model="not-configured.safetensors")
            ],
        )


def test_duplicate_preset_ids_are_rejected():
    with pytest.raises(ValueError):
        PlaygroundConfig(
            presets=[
                PlaygroundPreset(id="dup", label="A", model=_SD),
                PlaygroundPreset(id="dup", label="B", model=_ANIMAGINE),
            ]
        )


def test_resolve_presets_falls_back_to_one_preset_per_model_and_style():
    """With no [[playground.presets]] tables at all, every entry in `models` expands to
    one fallback preset per legacy style (photo/anime/none) -- since the style radios are
    gone from the UI, every (model, style) combination a user could previously reach must
    still be reachable through the preset dropdown alone."""
    cfg = PlaygroundConfig(models=[_SD, _ANIMAGINE, _NOOBAI], presets=[])
    presets = resolve_presets(cfg)
    assert len(presets) == 9  # 3 models x 3 styles
    assert [p.model for p in presets[:3]] == [_SD, _SD, _SD]
    assert all(p.prediction == "eps" for p in presets)
    assert all(p.workflow == "sdxl_txt2img" for p in presets)

    ids = [p.id for p in presets]
    assert len(ids) == len(set(ids)), "fallback preset ids must be unique"
    assert "sdxl-photo" in ids and "sdxl-anime" in ids and "sdxl-none" in ids
    assert "animagine-anime" in ids
    assert "noobai-anime" in ids

    by_id = {p.id: p for p in presets}
    assert by_id["sdxl-photo"].sampler == "dpmpp_2m" and by_id["sdxl-photo"].cfg == 6.0
    assert by_id["animagine-anime"].sampler == "euler_ancestral"
    assert by_id["animagine-anime"].cfg == 5.5
    assert by_id["noobai-anime"].sampler == "euler_ancestral"
    assert by_id["noobai-anime"].cfg == 5.5
    assert (
        by_id["animagine-anime"].quality_tags == "masterpiece, high score, great score, absurdres"
    )
    assert (
        by_id["noobai-anime"].quality_tags == "masterpiece, best quality, newest, absurdres, safe"
    )

    assert by_id["sdxl-anime"].label == "SDXL · 애니"
    assert by_id["animagine-photo"].label == "Animagine XL · 실사"
    assert by_id["noobai-none"].label == "NoobAI-XL · 무보정"


def test_explicit_presets_win_over_the_model_fallback():
    cfg = PlaygroundConfig(
        models=[_SD, _ANIMAGINE],
        presets=[PlaygroundPreset(id="only", label="하나만", model=_SD, cfg=3.5)],
    )
    assert [p.id for p in resolve_presets(cfg)] == ["only"]


def test_find_preset_by_id_and_unknown_id_raises():
    cfg = PlaygroundConfig(models=[_SD], presets=[PlaygroundPreset(id="x", label="X", model=_SD)])
    assert find_preset(cfg, "x").label == "X"
    with pytest.raises(KeyError):
        find_preset(cfg, "nope")


def test_legacy_preset_reproduces_the_animagine_anime_tail_and_negative():
    preset = legacy_preset(_ANIMAGINE, "anime")
    assert preset.quality_tags == "masterpiece, high score, great score, absurdres"
    assert "low score, bad score" in preset.negative
    assert preset.sampler == "euler_ancestral"


def test_legacy_preset_reproduces_the_noobai_anime_tail_and_negative():
    preset = legacy_preset(_NOOBAI, "anime")
    assert preset.quality_tags == "masterpiece, best quality, newest, absurdres, safe"
    assert "photorealistic, 3d" in preset.negative


def test_legacy_preset_family_match_is_case_insensitive():
    assert legacy_preset("noobai-xl-vpred-v1.0.safetensors", "photo").sampler == "euler_ancestral"


def test_skua_toml_presets_load_and_validate():
    """The shipped skua.toml must actually parse into presets -- a typo there is a boot
    failure for the playground, not a lint warning."""
    cfg = load_config()
    assert cfg.playground.presets, "skua.toml must define [[playground.presets]]"
    ids = [p.id for p in cfg.playground.presets]
    assert len(ids) == len(set(ids))
    for preset in cfg.playground.presets:
        assert preset.model in cfg.playground.models, f"{preset.id} model not in models list"
        if preset.prediction == "v":
            assert "vpred" in preset.workflow


_VPRED_PRESET = PlaygroundPreset(
    id="noobai-vpred",
    label="NoobAI v-pred",
    model=_NOOBAI_VPRED,
    workflow="sdxl_vpred_txt2img",
    prediction="v",
    steps=28,
    cfg=4.0,
    sampler="euler",
    scheduler="normal",
    rescale_multiplier=0.7,
    quality_tags="masterpiece, best quality",
    negative="lowres, worst quality",
)


def _pg(**over: Any) -> PlaygroundConfig:
    return PlaygroundConfig(
        models=[_SD, _NOOBAI_VPRED], lora_name="char01_lora.safetensors", **over
    )


def test_a_preset_drives_workflow_model_and_every_sampler_setting():
    spec = build_batch_spec(
        prompt="a girl",
        negative=None,
        style="none",
        model=_SD,  # deliberately the *wrong* model: the preset must win
        lora_strength=0.7,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg(),
        preset=_VPRED_PRESET,
    )
    assert spec.workflow == "sdxl_vpred_txt2img"
    assert spec.model == _NOOBAI_VPRED
    assert spec.params.cfg == 4.0
    assert spec.params.sampler == "euler"
    assert spec.params.scheduler == "normal"
    assert spec.params.steps == 28


def test_a_preset_puts_its_rescale_multiplier_in_render_extra():
    spec = build_batch_spec(
        prompt="a girl",
        negative=None,
        style="none",
        model=_SD,
        lora_strength=0,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg(),
        preset=_VPRED_PRESET,
    )
    assert spec.render_extra.rescale_multiplier == 0.7


def test_a_preset_supplies_the_quality_tail_and_the_default_negative():
    spec = build_batch_spec(
        prompt="a girl",
        negative=None,
        style="none",
        model=_SD,
        lora_strength=0,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg(),
        preset=_VPRED_PRESET,
    )
    assert spec.prompt_template == "{character}, masterpiece, best quality"
    assert spec.negative_prompt == "lowres, worst quality"


def test_a_user_negative_still_overrides_the_preset_negative():
    spec = build_batch_spec(
        prompt="a girl",
        negative="내 네거티브",
        style="none",
        model=_SD,
        lora_strength=0,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg(),
        preset=_VPRED_PRESET,
    )
    assert spec.negative_prompt == "내 네거티브"


def test_a_preset_with_empty_quality_tags_produces_a_bare_template():
    bare = PlaygroundPreset(id="bare", label="맨몸", model=_SD)
    spec = build_batch_spec(
        prompt="a girl",
        negative=None,
        style="none",
        model=_SD,
        lora_strength=0,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg(),
        preset=bare,
    )
    assert spec.prompt_template == "{character}"


def test_an_eps_preset_leaves_render_extra_empty():
    """An eps template has no `rescale_multiplier` binding at all, so
    `WorkflowTemplate.render` would silently skip it rather than raise -- there is no
    node for the value to land on. An eps preset must therefore leave `rescale_multiplier`
    unset itself; a nonzero value there would be silently dropped, not caught."""
    spec = build_batch_spec(
        prompt="a girl",
        negative=None,
        style="none",
        model=_SD,
        lora_strength=0,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg(),
        preset=PlaygroundPreset(id="eps", label="eps", model=_SD),
    )
    assert spec.render_extra.rescale_multiplier is None
