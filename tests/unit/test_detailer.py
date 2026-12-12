from __future__ import annotations

import pytest
import yaml

from skua.comfy.detailer import (
    DENOISE_MAX,
    DENOISE_MIN,
    DETAILER_BINDING_KEYS,
    DETAILER_PARAM_FIELDS,
    DETAILER_STAGE_KEYS,
    DETAILER_STAGES,
    GUIDE_SIZE_OPTIONS,
    OFF_BBOX_THRESHOLD,
    OFF_DROP_SIZE,
    ON_BBOX_THRESHOLD,
    ON_DROP_SIZE,
    stage_by_key,
)
from skua.comfy.workflow import RenderParams, load_template
from skua.errors import SpecError


def test_stage_keys_are_unique_and_hand_comes_first():
    """Pipeline order is strict: hand detailer runs before face (스펙 요구사항)."""
    assert DETAILER_STAGE_KEYS == ("hand", "face")
    assert len(set(DETAILER_STAGE_KEYS)) == len(DETAILER_STAGE_KEYS)


def test_stage_defaults_match_the_pinned_recipe():
    hand = stage_by_key("hand")
    face = stage_by_key("face")
    assert hand.default_denoise == 0.5
    assert face.default_denoise == 0.4
    assert hand.default_wildcard == "1girl, hand, detailed fingers, five fingers"
    assert hand.default_guide_size == 512.0 and face.default_guide_size == 512.0
    assert hand.label == "손" and face.label == "얼굴"
    assert "0.4 미만" in hand.tooltip and "0.6 초과" in hand.tooltip


def test_binding_keys_are_the_cross_product_of_stages_and_fields():
    assert {
        f"{key}_{field}" for key in DETAILER_STAGE_KEYS for field in DETAILER_PARAM_FIELDS
    } == DETAILER_BINDING_KEYS
    assert "hand_denoise" in DETAILER_BINDING_KEYS
    assert "face_bbox_threshold" in DETAILER_BINDING_KEYS


def test_off_guards_are_structurally_unsatisfiable():
    """A sigmoid confidence never reaches 1.0, so the OFF threshold can never match --
    unlike 0.99, which is only *probably* safe."""
    assert OFF_BBOX_THRESHOLD == 1.0
    assert ON_BBOX_THRESHOLD < OFF_BBOX_THRESHOLD
    assert OFF_DROP_SIZE > 4096  # larger than any crop a 1.5x hires render can produce
    assert ON_DROP_SIZE < OFF_DROP_SIZE


def test_guide_size_options_include_the_default():
    assert GUIDE_SIZE_OPTIONS == (384.0, 512.0, 768.0)
    for stage in DETAILER_STAGES:
        assert stage.default_guide_size in GUIDE_SIZE_OPTIONS
        assert DENOISE_MIN <= stage.default_denoise <= DENOISE_MAX


def test_stage_by_key_rejects_an_unknown_key():
    with pytest.raises(KeyError):
        stage_by_key("elbow")


_GRAPH = {
    "1": {
        "inputs": {"seed": 0, "cfg": 6.0, "sampler_name": "euler", "text": "x"},
        "class_type": "KSampler",
        "_meta": {"title": "base"},
    },
    "2": {
        "inputs": {"seed": 0, "cfg": 6.0, "sampler_name": "euler"},
        "class_type": "KSampler",
        "_meta": {"title": "hires"},
    },
    "3": {
        "inputs": {"seed": 0, "cfg": 6.0, "sampler_name": "euler"},
        "class_type": "DetailerForEach",
        "_meta": {"title": "hand"},
    },
}

_BINDINGS = {
    "prompt": ["1", "inputs", "text"],
    "negative_prompt": ["1", "inputs", "text"],
    "seed": ["1", "inputs", "seed"],
    "steps": ["1", "inputs", "seed"],
    "cfg": ["1", "inputs", "cfg"],
    "sampler": ["1", "inputs", "sampler_name"],
    "scheduler": ["1", "inputs", "sampler_name"],
    "width": ["1", "inputs", "seed"],
    "height": ["1", "inputs", "seed"],
    "model": ["1", "inputs", "text"],
    "filename_prefix": ["1", "inputs", "text"],
}


def _write_template(tmp_path, name, *, graph=None, bindings=None, extra=None):
    import json

    (tmp_path / f"{name}.json").write_text(
        json.dumps(graph if graph is not None else _GRAPH), encoding="utf-8"
    )
    sidecar = {"bindings": bindings if bindings is not None else dict(_BINDINGS)}
    sidecar.update(extra or {})
    (tmp_path / f"{name}.bind.yaml").write_text(yaml.safe_dump(sidecar), encoding="utf-8")
    return tmp_path


def _params(**over: object):
    base = dict(
        prompt="p",
        negative_prompt="n",
        seed=7,
        steps=1,
        cfg=4.0,
        sampler="euler_ancestral",
        scheduler="normal",
        width=1,
        height=1,
        model="m",
        filename_prefix="f",
    )
    base.update(over)
    return RenderParams(**base)


def test_a_mirrored_binding_writes_the_same_value_to_every_listed_path(tmp_path):
    """cfg/sampler/scheduler/seed are ONE logical parameter that lands on several nodes.
    Pinning the hires sampler's cfg in the JSON instead is exactly the v-pred burn:
    a vpred preset at cfg 4.0 would hires at whatever literal the file happens to hold."""
    _write_template(
        tmp_path,
        "mirrored",
        extra={
            "mirrors": {
                "cfg": [["2", "inputs", "cfg"], ["3", "inputs", "cfg"]],
                "sampler": [["2", "inputs", "sampler_name"], ["3", "inputs", "sampler_name"]],
                "seed": [["2", "inputs", "seed"], ["3", "inputs", "seed"]],
            }
        },
    )
    rendered = load_template("mirrored", tmp_path).render(_params())
    assert rendered["1"]["inputs"]["cfg"] == 4.0
    assert rendered["2"]["inputs"]["cfg"] == 4.0
    assert rendered["3"]["inputs"]["cfg"] == 4.0
    assert rendered["2"]["inputs"]["sampler_name"] == "euler_ancestral"
    assert rendered["3"]["inputs"]["seed"] == 7


def test_a_mirror_without_a_primary_binding_is_rejected(tmp_path):
    _write_template(
        tmp_path, "orphan", extra={"mirrors": {"hand_denoise": [["3", "inputs", "cfg"]]}}
    )
    with pytest.raises(SpecError, match="no matching binding"):
        load_template("orphan", tmp_path)


def test_a_template_without_mirrors_has_an_empty_mirror_map(tmp_path):
    _write_template(tmp_path, "plain")
    assert load_template("plain", tmp_path).mirrors == {}


def test_a_mirror_path_must_be_a_list_of_paths(tmp_path):
    _write_template(tmp_path, "flat", extra={"mirrors": {"cfg": ["2", "inputs", "cfg"]}})
    with pytest.raises(SpecError):
        load_template("flat", tmp_path)


def test_a_none_valued_binding_skips_its_mirrors_too(tmp_path):
    """`scheduler=None` means "keep the template default" -- on every path, not just the
    primary one, or a mirrored node would silently diverge from its base."""
    _write_template(
        tmp_path,
        "nullable",
        extra={"mirrors": {"scheduler": [["2", "inputs", "sampler_name"]]}},
    )
    rendered = load_template("nullable", tmp_path).render(_params(scheduler=None))
    assert rendered["2"]["inputs"]["sampler_name"] == "euler_ancestral"  # from `sampler`


def test_detail_stage_params_flatten_into_prefixed_binding_keys(tmp_path):
    from skua.comfy.detailer import DetailerStageParams

    graph = {
        "1": dict(_GRAPH["1"]),
        "9": {
            "inputs": {"denoise": 0.5, "wildcard": "", "drop_size": 10},
            "class_type": "DetailerForEach",
            "_meta": {"title": "hand"},
        },
    }
    bindings = dict(_BINDINGS)
    bindings.update(
        {
            "hand_denoise": ["9", "inputs", "denoise"],
            "hand_wildcard": ["9", "inputs", "wildcard"],
            "hand_drop_size": ["9", "inputs", "drop_size"],
        }
    )
    _write_template(tmp_path, "staged", graph=graph, bindings=bindings)
    params = _params(
        detail={
            "hand": DetailerStageParams(
                detector="bbox/hand_yolov8s.pt",
                denoise=0.55,
                guide_size=768.0,
                wildcard="five fingers",
                bbox_threshold=0.5,
                drop_size=10,
            )
        }
    )
    rendered = load_template("staged", tmp_path).render(params)
    assert rendered["9"]["inputs"]["denoise"] == 0.55
    assert rendered["9"]["inputs"]["wildcard"] == "five fingers"
    assert rendered["9"]["inputs"]["drop_size"] == 10


def test_an_unknown_detailer_binding_key_is_still_rejected(tmp_path):
    """Unknown-key rejection is the whole point of the binding sidecar contract."""
    bindings = dict(_BINDINGS)
    bindings["hand_denoize"] = ["1", "inputs", "cfg"]
    _write_template(tmp_path, "typo", bindings=bindings)
    with pytest.raises(SpecError, match="unknown bindings"):
        load_template("typo", tmp_path)


def test_render_extra_has_a_field_for_every_stage_and_spec_field():
    """The stage table and the pydantic model must not drift: pydantic needs literal
    field declarations, so this is the guard that they stay in sync."""
    from skua.comfy.detailer import DETAILER_SPEC_FIELDS
    from skua.generate.spec import RenderExtraSpec

    for key in DETAILER_STAGE_KEYS:
        for field in DETAILER_SPEC_FIELDS:
            assert f"{key}_{field}" in RenderExtraSpec.model_fields, f"{key}_{field}"


def test_render_extra_defaults_leave_every_stage_absent():
    from skua.generate.detail import detail_params
    from skua.generate.spec import RenderExtraSpec

    assert detail_params(RenderExtraSpec()) == {}


def test_detail_params_translates_enabled_into_the_on_guards():
    from skua.generate.detail import detail_params
    from skua.generate.spec import RenderExtraSpec

    params = detail_params(
        RenderExtraSpec(
            hand_enabled=True,
            hand_detector="bbox/hand_yolov8s.pt",
            hand_denoise=0.55,
            hand_guide_size=768.0,
            hand_wildcard="five fingers",
        )
    )
    assert set(params) == {"hand"}
    assert params["hand"].bbox_threshold == ON_BBOX_THRESHOLD
    assert params["hand"].drop_size == ON_DROP_SIZE
    assert params["hand"].denoise == 0.55
    assert params["hand"].guide_size == 768.0


def test_detail_params_translates_disabled_into_the_off_guards():
    """A disabled stage still renders -- as a structural no-op -- so the OFF leg of an A/B
    keeps the identical hires pipeline and isolates exactly the detailer."""
    from skua.generate.detail import detail_params
    from skua.generate.spec import RenderExtraSpec

    params = detail_params(
        RenderExtraSpec(hand_enabled=False, hand_detector="bbox/hand_yolov8s.pt")
    )
    assert params["hand"].bbox_threshold == OFF_BBOX_THRESHOLD
    assert params["hand"].drop_size == OFF_DROP_SIZE


def test_detail_params_fills_stage_defaults_for_omitted_values():
    from skua.generate.detail import detail_params
    from skua.generate.spec import RenderExtraSpec

    params = detail_params(
        RenderExtraSpec(
            hand_enabled=True,
            hand_detector="bbox/hand_yolov8s.pt",
            face_enabled=True,
            face_detector="bbox/face_yolov8m.pt",
        )
    )
    assert params["hand"].denoise == stage_by_key("hand").default_denoise
    assert params["face"].denoise == stage_by_key("face").default_denoise
    assert params["hand"].wildcard == stage_by_key("hand").default_wildcard


def test_an_empty_wildcard_is_preserved_not_replaced_by_the_default():
    """`""` is a legitimate value (the face stage's own default), so the fill-in must test
    `is None`, not truthiness -- and the same trap applies to denoise 0.0."""
    from skua.generate.detail import detail_params
    from skua.generate.spec import RenderExtraSpec

    params = detail_params(
        RenderExtraSpec(hand_enabled=True, hand_detector="d.pt", hand_wildcard="")
    )
    assert params["hand"].wildcard == ""


def test_a_stage_without_a_detector_is_dropped():
    """No detector filename means the config never named one; rendering a graph with an
    empty model_name would be a value_not_in_list 400 at submit time."""
    from skua.generate.detail import detail_params
    from skua.generate.spec import RenderExtraSpec

    assert detail_params(RenderExtraSpec(hand_enabled=True)) == {}


def test_detailer_fields_are_part_of_batch_identity():
    from skua.generate.spec import parse_spec, spec_hash

    base = {
        "name": "t",
        "model": "m.safetensors",
        "prompt_template": "{character}",
        "variables": {"character": ["a girl"]},
    }
    off = parse_spec({**base, "render_extra": {"hand_enabled": False, "hand_detector": "d.pt"}})
    on = parse_spec({**base, "render_extra": {"hand_enabled": True, "hand_detector": "d.pt"}})
    assert spec_hash(off) != spec_hash(on)


def test_render_extra_still_rejects_an_unknown_key():
    from skua.generate.spec import parse_spec

    with pytest.raises(SpecError):
        parse_spec(
            {
                "name": "t",
                "model": "m.safetensors",
                "prompt_template": "{character}",
                "variables": {"character": ["a girl"]},
                "render_extra": {"hand_enabeld": True},
            }
        )
