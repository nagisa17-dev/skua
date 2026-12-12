from __future__ import annotations

import json
from pathlib import Path

import pytest

from skua.comfy.detailer import DETAILER_STAGE_KEYS
from skua.comfy.workflow import TEMPLATES_DIR, LoraSpec, RenderParams, load_template

DETAIL_TEMPLATES = (
    "sdxl_txt2img_detail",
    "sdxl_txt2img_3split_detail",
    "sdxl_vpred_txt2img_detail",
    "sdxl_vpred_txt2img_3split_detail",
)
VPRED_DETAIL = ("sdxl_vpred_txt2img_detail", "sdxl_vpred_txt2img_3split_detail")
BASE_OF = {
    "sdxl_txt2img_detail": "sdxl_txt2img",
    "sdxl_txt2img_3split_detail": "sdxl_txt2img_3split",
    "sdxl_vpred_txt2img_detail": "sdxl_vpred_txt2img",
    "sdxl_vpred_txt2img_3split_detail": "sdxl_vpred_txt2img_3split",
}


def _ids_by_class(graph: dict) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for node_id, node in graph.items():
        out.setdefault(node["class_type"], []).append(node_id)
    return out


@pytest.mark.parametrize("name", DETAIL_TEMPLATES)
def test_detail_template_loads(name):
    assert load_template(name).name == name


@pytest.mark.parametrize("name", DETAIL_TEMPLATES)
def test_detail_template_json_is_stable_and_api_format(name):
    raw = (Path(TEMPLATES_DIR) / f"{name}.json").read_text(encoding="utf-8")
    graph = json.loads(raw)
    assert raw.endswith("\n")
    for node_id, node in graph.items():
        assert node_id.isdigit(), node_id
        assert isinstance(node["class_type"], str)
        assert isinstance(node["inputs"], dict)


@pytest.mark.parametrize("name", DETAIL_TEMPLATES)
def test_every_link_points_at_an_existing_node(name):
    graph = load_template(name).graph
    for node in graph.values():
        for value in node["inputs"].values():
            if isinstance(value, list):
                assert len(value) == 2, value
                assert isinstance(value[0], str) and isinstance(value[1], int), value
                assert value[0] in graph, value


@pytest.mark.parametrize("name", DETAIL_TEMPLATES)
def test_pipeline_order_is_t2i_then_hires_then_hand_then_face_then_save(name):
    """The order is a hard requirement, and it is only visible in the link topology."""
    graph = load_template(name).graph
    ids = _ids_by_class(graph)
    base, hires = sorted(ids["KSampler"], key=int)
    upscale = ids["LatentUpscaleBy"][0]
    decode = ids["VAEDecodeTiled"][0]
    hand, face = sorted(ids["DetailerForEach"], key=int)
    save = ids["SaveImage"][0]

    assert graph[upscale]["inputs"]["samples"] == [base, 0]
    assert graph[hires]["inputs"]["latent_image"] == [upscale, 0]
    assert graph[decode]["inputs"]["samples"] == [hires, 0]
    assert graph[hand]["inputs"]["image"] == [decode, 0]
    assert graph[face]["inputs"]["image"] == [hand, 0]
    assert graph[save]["inputs"]["images"] == [face, 0]


@pytest.mark.parametrize("name", DETAIL_TEMPLATES)
def test_hires_upscale_is_nearest_exact_at_1_5x(name):
    graph = load_template(name).graph
    upscale = graph[_ids_by_class(graph)["LatentUpscaleBy"][0]]["inputs"]
    assert upscale["upscale_method"] == "nearest-exact"
    assert upscale["scale_by"] == 1.5
    hires = graph[sorted(_ids_by_class(graph)["KSampler"], key=int)[1]]["inputs"]
    assert hires["denoise"] == 0.5
    assert hires["steps"] == 28


@pytest.mark.parametrize("name", DETAIL_TEMPLATES)
def test_detail_templates_decode_through_vae_decode_tiled(name):
    """MPS hits MPSGraph's INT_MAX on a plain VAEDecode once the 1.5x hires pass pushes
    the decode past ~1536x2304 (repro: 1024x1536 request, seeds 21914126 / 1144197877).
    The four _detail templates hires before decoding, so they -- and only they -- must
    decode through VAEDecodeTiled instead."""
    graph = load_template(name).graph
    ids = _ids_by_class(graph)
    decode_id = ids["VAEDecodeTiled"][0]
    node = graph[decode_id]
    assert node["class_type"] == "VAEDecodeTiled"
    assert set(node["inputs"]) == {
        "samples",
        "vae",
        "tile_size",
        "overlap",
        "temporal_size",
        "temporal_overlap",
    }
    # samples/vae links are unchanged from the plain VAEDecode this replaces.
    hires = sorted(ids["KSampler"], key=int)[1]
    ckpt = ids["CheckpointLoaderSimple"][0]
    assert node["inputs"]["samples"] == [hires, 0]
    assert node["inputs"]["vae"] == [ckpt, 2]
    # live-verified VAEDecodeTiled contract: pinned literals, deliberately unbound.
    assert node["inputs"]["tile_size"] == 512
    assert node["inputs"]["overlap"] == 64
    assert node["inputs"]["temporal_size"] == 64
    assert node["inputs"]["temporal_overlap"] == 8
    assert "VAEDecode" not in ids


@pytest.mark.parametrize("name", BASE_OF.values())
def test_non_detail_base_templates_still_decode_through_plain_vae_decode(name):
    """The symmetric guard: only the 4 _detail templates hires before decoding, so only
    they need tiling. The 6 shipped base templates must stay byte-untouched."""
    graph = load_template(name).graph
    ids = _ids_by_class(graph)
    assert "VAEDecode" in ids
    assert "VAEDecodeTiled" not in ids


@pytest.mark.parametrize("name", VPRED_DETAIL)
def test_vpred_detailers_inherit_the_rescalecfg_model(name):
    """THE critical property: DetailerForEach takes a MODEL link, so wiring it to the
    ModelSamplingDiscrete -> RescaleCFG output makes its internal sampling v-pred by
    construction. If this ever points at the LoraLoader instead, every detailed region
    comes back burnt while the rest of the image looks fine."""
    graph = load_template(name).graph
    ids = _ids_by_class(graph)
    msd = ids["ModelSamplingDiscrete"][0]
    rescale = ids["RescaleCFG"][0]
    assert graph[rescale]["inputs"]["model"] == [msd, 0]
    assert graph[msd]["inputs"]["sampling"] == "v_prediction"
    assert graph[msd]["inputs"]["zsnr"] is True
    for node_id in ids["DetailerForEach"] + ids["KSampler"]:
        assert graph[node_id]["inputs"]["model"] == [rescale, 0], node_id


@pytest.mark.parametrize("name", ("sdxl_txt2img_detail", "sdxl_txt2img_3split_detail"))
def test_eps_detailers_take_the_loraloader_model(name):
    """The symmetric mistake burns just as badly (CLAUDE.md): an eps checkpoint must not
    go through a v-pred chain, and these graphs have no such chain at all."""
    graph = load_template(name).graph
    ids = _ids_by_class(graph)
    assert "ModelSamplingDiscrete" not in ids and "RescaleCFG" not in ids
    lora = ids["LoraLoader"][0]
    for node_id in ids["DetailerForEach"] + ids["KSampler"]:
        assert graph[node_id]["inputs"]["model"] == [lora, 0], node_id


@pytest.mark.parametrize("name", DETAIL_TEMPLATES)
def test_detailers_share_the_base_conditioning_and_vae(name):
    graph = load_template(name).graph
    ids = _ids_by_class(graph)
    ckpt, lora = ids["CheckpointLoaderSimple"][0], ids["LoraLoader"][0]
    base = sorted(ids["KSampler"], key=int)[0]
    positive = graph[base]["inputs"]["positive"]
    negative = graph[base]["inputs"]["negative"]
    for node_id in ids["DetailerForEach"] + [sorted(ids["KSampler"], key=int)[1]]:
        assert graph[node_id]["inputs"]["positive"] == positive
        assert graph[node_id]["inputs"]["negative"] == negative
    for node_id in ids["DetailerForEach"]:
        assert graph[node_id]["inputs"]["clip"] == [lora, 1]
        assert graph[node_id]["inputs"]["vae"] == [ckpt, 2]


@pytest.mark.parametrize("name", DETAIL_TEMPLATES)
def test_node_input_sets_match_the_live_verified_contract(name):
    """Input names were read off a running server's /object_info; a typo here is a silent
    HTTP 400 at submit time, hours later."""
    graph = load_template(name).graph
    ids = _ids_by_class(graph)
    assert set(graph[ids["LatentUpscaleBy"][0]]["inputs"]) == {
        "samples",
        "upscale_method",
        "scale_by",
    }
    for node_id in ids["UltralyticsDetectorProvider"]:
        assert set(graph[node_id]["inputs"]) == {"model_name"}
    for node_id in ids["ImpactSimpleDetectorSEGS"]:
        assert set(graph[node_id]["inputs"]) == {
            "bbox_detector",
            "image",
            "bbox_threshold",
            "bbox_dilation",
            "crop_factor",
            "drop_size",
            "sub_threshold",
            "sub_dilation",
            "sub_bbox_expansion",
            "sam_mask_hint_threshold",
        }
    for node_id in ids["DetailerForEach"]:
        assert set(graph[node_id]["inputs"]) == {
            "image",
            "segs",
            "model",
            "clip",
            "vae",
            "guide_size",
            "guide_size_for",
            "max_size",
            "seed",
            "steps",
            "cfg",
            "sampler_name",
            "scheduler",
            "positive",
            "negative",
            "denoise",
            "feather",
            "noise_mask",
            "force_inpaint",
            "wildcard",
            "cycle",
        }


@pytest.mark.parametrize("name", DETAIL_TEMPLATES)
def test_sam_is_not_wired(name):
    """Deliberately out of scope for v1 -- see the plan. An unwired SAMLoader would also
    never execute, so its absence is the honest encoding of that decision."""
    graph = load_template(name).graph
    assert "SAMLoader" not in _ids_by_class(graph)
    for node_id in _ids_by_class(graph).get("ImpactSimpleDetectorSEGS", []):
        assert "sam_model_opt" not in graph[node_id]["inputs"]


@pytest.mark.parametrize("name", DETAIL_TEMPLATES)
def test_every_stage_declares_all_six_bindings(name):
    template = load_template(name)
    for key in DETAILER_STAGE_KEYS:
        for field in (
            "detector",
            "denoise",
            "guide_size",
            "wildcard",
            "bbox_threshold",
            "drop_size",
        ):
            assert f"{key}_{field}" in template.bindings, f"{name}: {key}_{field}"


@pytest.mark.parametrize("name", DETAIL_TEMPLATES)
def test_every_sampler_in_the_graph_is_mirrored_onto_the_preset_settings(name):
    """A hires or detailer sampler left on a JSON literal is how a v-pred preset ends up
    hires-ing at cfg 6.0."""
    template = load_template(name)
    graph = template.graph
    ids = _ids_by_class(graph)
    hires = sorted(ids["KSampler"], key=int)[1]
    sampler_nodes = [hires, *ids["DetailerForEach"]]
    for key, input_name in (
        ("cfg", "cfg"),
        ("sampler", "sampler_name"),
        ("scheduler", "scheduler"),
        ("seed", "seed"),
    ):
        mirrored = {path[0] for path in template.mirrors.get(key, [])}
        assert set(sampler_nodes) <= mirrored, f"{name}: {key} not mirrored onto {sampler_nodes}"
        for path in template.mirrors[key]:
            assert path[2] == input_name


@pytest.mark.parametrize("name", DETAIL_TEMPLATES)
def test_the_base_template_is_untouched_by_its_detail_variant(name):
    """Byte-for-byte: the 6 shipped templates must not move."""
    base = BASE_OF[name]
    base_graph = json.loads((Path(TEMPLATES_DIR) / f"{base}.json").read_text(encoding="utf-8"))
    detail_graph = json.loads((Path(TEMPLATES_DIR) / f"{name}.json").read_text(encoding="utf-8"))
    for node_id, node in base_graph.items():
        assert node_id in detail_graph
        if node_id in {"8", "9"}:
            continue  # rewired to the hires latent / the last detailer's image
        assert detail_graph[node_id] == node, node_id


def test_rendering_a_detail_template_writes_every_stage_value():
    from skua.comfy.detailer import DetailerStageParams

    params = RenderParams(
        prompt="a girl",
        negative_prompt="lowres",
        seed=99,
        steps=26,
        cfg=4.0,
        sampler="euler_ancestral",
        scheduler="normal",
        width=1024,
        height=1024,
        model="rouwei_080_vpred_fp16.safetensors",
        filename_prefix="skua/0001",
        loras=[LoraSpec(name="char01_lora.safetensors", strength=0.7)],
        rescale_multiplier=0.7,
        detail={
            "hand": DetailerStageParams(
                detector="bbox/hand_yolov8s.pt",
                denoise=0.55,
                guide_size=768.0,
                wildcard="five fingers",
                bbox_threshold=0.5,
                drop_size=10,
            ),
            "face": DetailerStageParams(
                detector="bbox/face_yolov8m.pt",
                denoise=0.4,
                guide_size=512.0,
                wildcard="",
                bbox_threshold=1.0,
                drop_size=16384,
            ),
        },
    )
    graph = load_template("sdxl_vpred_txt2img_detail").render(params)
    assert graph["22"]["inputs"]["model_name"] == "bbox/hand_yolov8s.pt"
    assert graph["23"]["inputs"]["bbox_threshold"] == 0.5
    assert graph["24"]["inputs"]["denoise"] == 0.55
    assert graph["24"]["inputs"]["guide_size"] == 768.0
    assert graph["24"]["inputs"]["wildcard"] == "five fingers"
    # face stage is OFF: structurally unreachable threshold + oversized drop_size
    assert graph["26"]["inputs"]["bbox_threshold"] == 1.0
    assert graph["26"]["inputs"]["drop_size"] == 16384
    # every sampler in the graph got the preset's own settings via `mirrors`
    for node_id in ("3", "21", "24", "27"):
        assert graph[node_id]["inputs"]["cfg"] == 4.0
        assert graph[node_id]["inputs"]["sampler_name"] == "euler_ancestral"
        assert graph[node_id]["inputs"]["scheduler"] == "normal"
        assert graph[node_id]["inputs"]["seed"] == 99
    assert graph["3"]["inputs"]["steps"] == 26 and graph["21"]["inputs"]["steps"] == 26
    assert graph["24"]["inputs"]["steps"] == 20  # detailer steps stay pinned
    assert graph["12"]["inputs"]["multiplier"] == 0.7
