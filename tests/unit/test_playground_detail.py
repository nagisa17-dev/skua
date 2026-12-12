from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from skua.comfy.detailer import DETAILER_STAGE_KEYS, GUIDE_SIZE_OPTIONS, stage_by_key
from skua.config import PlaygroundConfig, PlaygroundPreset
from skua.errors import SpecError
from skua.playground.spec_builder import PromptBlocks, build_batch_spec, detail_workflow

_SD = "sd_xl_base_1.0.safetensors"
_ROUWEI = "rouwei_080_vpred_fp16.safetensors"

_VPRED_PRESET = PlaygroundPreset(
    id="rouwei-vpred",
    label="RouWei v-pred",
    model=_ROUWEI,
    workflow="sdxl_vpred_txt2img",
    prediction="v",
    steps=26,
    cfg=4.0,
    sampler="euler_ancestral",
    scheduler="normal",
    rescale_multiplier=0.7,
)


def _pg(**over: Any) -> PlaygroundConfig:
    return PlaygroundConfig(models=[_SD, _ROUWEI], lora_name="char01_lora.safetensors", **over)


def _detail(**over: Any) -> dict[str, Any]:
    stages = {key: {"enabled": True} for key in DETAILER_STAGE_KEYS}
    stages.update(over)
    return {"stages": stages}


def _build(**over: Any):
    kwargs: dict[str, Any] = dict(
        prompt="a girl",
        negative=None,
        style="none",
        model=_SD,
        lora_strength=0.0,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg(),
        preset=None,
    )
    kwargs.update(over)
    return build_batch_spec(**kwargs)


def test_detail_workflow_appends_the_suffix():
    assert detail_workflow("sdxl_vpred_txt2img") == "sdxl_vpred_txt2img_detail"
    assert detail_workflow("sdxl_txt2img_3split") == "sdxl_txt2img_3split_detail"


def test_no_detail_request_keeps_the_existing_template():
    """The default path must be bit-for-bit what it was before this feature."""
    spec = _build()
    assert spec.workflow == "sdxl_txt2img"
    assert spec.render_extra.hand_enabled is None
    assert spec.render_extra.face_enabled is None


def test_a_detail_request_selects_the_detail_template():
    spec = _build(detail=_detail())
    assert spec.workflow == "sdxl_txt2img_detail"


def test_a_detail_request_with_a_style_block_selects_the_3split_detail_template():
    """`_3split` first, then `_detail` -- the suffix order is part of the filename contract."""
    spec = _build(
        prompt="",
        blocks=PromptBlocks(content="a girl", style="by someone"),
        detail=_detail(),
    )
    assert spec.workflow == "sdxl_txt2img_3split_detail"


def test_a_vpred_preset_selects_the_vpred_detail_template():
    spec = _build(preset=_VPRED_PRESET, detail=_detail())
    assert spec.workflow == "sdxl_vpred_txt2img_detail"
    assert spec.render_extra.rescale_multiplier == 0.7
    assert spec.params.cfg == 4.0


def test_a_detail_request_with_every_stage_disabled_still_uses_the_detail_template():
    """This IS the A/B control leg: identical hires pipeline, detailers structurally
    switched off. Falling back to the plain template here would compare two different
    pipelines and call it a detailer comparison."""
    spec = _build(detail=_detail(hand={"enabled": False}, face={"enabled": False}))
    assert spec.workflow == "sdxl_txt2img_detail"
    assert spec.render_extra.hand_enabled is False
    assert spec.render_extra.face_enabled is False


def test_stage_defaults_come_from_the_stage_table():
    spec = _build(detail=_detail())
    assert spec.render_extra.hand_denoise == stage_by_key("hand").default_denoise
    assert spec.render_extra.face_denoise == stage_by_key("face").default_denoise
    assert spec.render_extra.hand_wildcard == stage_by_key("hand").default_wildcard


def test_request_values_override_the_stage_defaults():
    spec = _build(
        detail=_detail(hand={"enabled": True, "denoise": 0.6, "guide_size": 768, "wildcard": "x"})
    )
    assert spec.render_extra.hand_denoise == 0.6
    assert spec.render_extra.hand_guide_size == 768.0
    assert spec.render_extra.hand_wildcard == "x"


def test_detectors_come_from_config_not_from_code():
    spec = _build(
        config=_pg(detail={"detectors": {"hand": "bbox/other.pt", "face": "bbox/face.pt"}}),
        detail=_detail(),
    )
    assert spec.render_extra.hand_detector == "bbox/other.pt"


def test_an_omitted_stage_defaults_to_disabled_but_present():
    spec = _build(detail={"stages": {"hand": {"enabled": True}}})
    assert spec.render_extra.hand_enabled is True
    assert spec.render_extra.face_enabled is False


def test_a_preset_without_a_detail_template_pair_fails_with_both_names():
    bad = PlaygroundPreset(id="bad", label="없음", model=_SD, workflow="sdxl_txt2img_nope")
    with pytest.raises(SpecError, match="sdxl_txt2img_nope_detail"):
        _build(preset=bad, detail=_detail())


def test_the_two_legs_of_a_detailer_ab_are_different_batches():
    from skua.generate.spec import spec_hash

    on = _build(detail=_detail())
    off = _build(detail=_detail(hand={"enabled": False}, face={"enabled": False}))
    assert spec_hash(on) != spec_hash(off)


@pytest.fixture
def client(tmp_path, monkeypatch):
    from skua.config import load_config
    from skua.playground.app import create_app
    from skua.storage.local import LocalStorage

    db_path = tmp_path / "skua.db"
    data_root = tmp_path / "data"
    storage = LocalStorage(root=data_root)
    # `PathsConfig` is frozen (see tests/unit/test_playground.py's own `client` fixture) --
    # `load_config(overrides=...)` is the current way to point it at a tmp_path, not
    # attribute assignment after the fact. Deviation from task-4-brief.md's fixture snippet,
    # which predates that freeze; recorded per this task's "test wins" rule.
    config = load_config(
        overrides={"paths": {"data_root": str(data_root), "db_path": str(db_path)}}
    )
    return TestClient(create_app(db_path, storage, config))


def test_api_config_exposes_every_stage_with_its_ui_defaults(client):
    """Korean labels, tooltips and numeric ranges are served, not duplicated in JS --
    there is no JS test harness, so the contract has to be pinned server-side."""
    payload = client.get("/api/config").json()
    detail = payload["detail"]
    assert isinstance(detail["available"], bool)
    assert [s["key"] for s in detail["stages"]] == list(DETAILER_STAGE_KEYS)
    by_key = {s["key"]: s for s in detail["stages"]}
    assert by_key["hand"]["label"] == "손"
    assert by_key["face"]["label"] == "얼굴"
    assert by_key["hand"]["default_denoise"] == 0.5
    assert by_key["face"]["default_denoise"] == 0.4
    assert by_key["hand"]["default_wildcard"] == "1girl, hand, detailed fingers, five fingers"
    assert "0.4 미만" in by_key["hand"]["tooltip"]
    assert by_key["hand"]["guide_size_options"] == list(GUIDE_SIZE_OPTIONS)
    assert by_key["hand"]["detector"] == "bbox/hand_yolov8s.pt"
    assert detail["denoise"] == {"min": 0.35, "max": 0.65, "step": 0.05}


def test_generate_rejects_an_unknown_stage_key(client):
    response = client.post(
        "/api/generate",
        json={"prompt": "a girl", "detail": {"stages": {"elbow": {"enabled": True}}}},
    )
    assert response.status_code == 422


def test_generate_rejects_a_denoise_outside_the_slider_range(client):
    response = client.post(
        "/api/generate",
        json={
            "prompt": "a girl",
            "detail": {"stages": {"hand": {"enabled": True, "denoise": 0.9}}},
        },
    )
    assert response.status_code == 422


def test_generate_rejects_an_unknown_guide_size(client):
    response = client.post(
        "/api/generate",
        json={
            "prompt": "a girl",
            "detail": {"stages": {"hand": {"enabled": True, "guide_size": 999}}},
        },
    )
    assert response.status_code == 422


def test_detail_preflight_passes_when_every_configured_detector_is_installed():
    from skua.playground.preflight import detail_preflight

    class _Client:
        def enum_options(self, node_class, input_name):
            return ["bbox/face_yolov8m.pt", "bbox/hand_yolov8s.pt", "segm/person_yolov8m-seg.pt"]

    from skua.config import load_config

    available, reason = detail_preflight(_Client(), load_config())
    assert available is True
    assert reason is None


def test_detail_preflight_names_the_missing_file_and_where_to_put_it():
    from skua.config import load_config
    from skua.playground.preflight import detail_preflight

    class _Client:
        def enum_options(self, node_class, input_name):
            return ["bbox/face_yolov8m.pt"]

    available, reason = detail_preflight(_Client(), load_config())
    assert available is False
    assert "bbox/hand_yolov8s.pt" in reason
    assert "models/ultralytics" in reason
    assert "손" in reason  # Korean, and it names which stage is affected


def test_detail_preflight_reports_a_missing_impact_pack():
    from skua.config import load_config
    from skua.playground.preflight import detail_preflight

    class _Client:
        def enum_options(self, node_class, input_name):
            return None

    available, reason = detail_preflight(_Client(), load_config())
    assert available is False
    assert "Impact" in reason


def test_api_config_reports_the_preflight_result(tmp_path):
    from skua.config import load_config
    from skua.playground.app import create_app
    from skua.storage.local import LocalStorage

    db_path = tmp_path / "skua.db"
    data_root = tmp_path / "data"
    # `PathsConfig` is frozen -- `load_config(overrides=...)` is the current way to point it
    # at a tmp_path, not attribute assignment after the fact (brief snippet predates that
    # freeze; deviation recorded per this task's "test wins" rule, same as test-4's `client`
    # fixture).
    config = load_config(
        overrides={"paths": {"data_root": str(data_root), "db_path": str(db_path)}}
    )
    app = create_app(
        db_path,
        LocalStorage(tmp_path / "files"),
        config,
        detail_available=False,
        detail_unavailable_reason="테스트 사유",
    )
    payload = TestClient(app).get("/api/config").json()
    assert payload["detail"]["available"] is False
    assert payload["detail"]["unavailable_reason"] == "테스트 사유"


def test_history_records_the_detailer_settings(client):
    body = {
        "prompt": "a girl",
        "seed": 5,
        "detail": {
            "stages": {
                "hand": {"enabled": True, "denoise": 0.55, "guide_size": 512, "wildcard": "w"},
                "face": {"enabled": False, "denoise": 0.4, "guide_size": 512, "wildcard": ""},
            }
        },
    }
    assert client.post("/api/generate", json=body).status_code == 200
    entries = client.get("/api/history").json()["entries"]
    recorded = entries[0]["request"]["detail"]["stages"]
    assert recorded["hand"]["enabled"] is True
    assert recorded["hand"]["denoise"] == 0.55
    assert recorded["face"]["enabled"] is False
    assert entries[0]["workflow"].endswith("_detail")


def test_reposting_a_recorded_body_reproduces_the_same_pipeline(client, monkeypatch):
    # Two sequential /api/generate calls need the first run's background thread to finish
    # (see `_require_idle`'s single-run lock) before the second is accepted. A real
    # `run_batch` against this dev box's live ComfyUI server can take far longer than any
    # sane join() timeout, so fake it out the same way tests/unit/test_playground.py does.
    from skua.generate.runner import RunReport
    from skua.playground import app as playground_app_module

    def _fake_run_batch_immediate(
        repo, storage, comfy_client, batch_id, config, on_progress=None, cancel_event=None
    ):
        images = repo.images(batch_id=batch_id)
        for image in images:
            repo.transition(image.id, allowed_from={"planned"}, to="generating", actor="test")
            repo.transition(image.id, allowed_from={"generating"}, to="generated", actor="test")
        return RunReport(generated=len(images), failed=0, skipped=0)

    monkeypatch.setattr(playground_app_module, "run_batch", _fake_run_batch_immediate)

    body = {
        "prompt": "a girl",
        "seed": 5,
        "detail": {"stages": {"hand": {"enabled": True}}},
    }
    assert client.post("/api/generate", json=body).status_code == 200
    client.app.state.last_thread.join(timeout=5)
    recorded = client.get("/api/history").json()["entries"][0]["request"]
    again = client.post("/api/generate", json={**recorded, "rerun": True})
    assert again.status_code == 200
    assert client.get("/api/history").json()["entries"][0]["workflow"].endswith("_detail")


def test_an_ab_pair_can_run_the_same_seed_with_detailers_on_and_off(client):
    on = {"prompt": "a girl", "detail": {"stages": {"hand": {"enabled": True}}}}
    off = {"prompt": "a girl", "detail": {"stages": {"hand": {"enabled": False}}}}
    response = client.post("/api/ab", json={"seed": 42, "a": on, "b": off})
    assert response.status_code == 200
    payload = response.json()
    assert payload["seed"] == 42
    assert payload["a"]["batch_id"] != payload["b"]["batch_id"]
    entries = {e["batch_id"]: e for e in client.get("/api/history").json()["entries"]}
    # Both legs stay on the SAME pipeline -- that is what makes it a detailer comparison.
    assert entries[payload["a"]["batch_id"]]["workflow"].endswith("_detail")
    assert entries[payload["b"]["batch_id"]]["workflow"].endswith("_detail")


def test_generate_with_detail_is_refused_when_detail_is_unavailable(tmp_path):
    """`detail_available=False` used to be advisory only: `/api/config` reported it, but
    `_plan_one` never consulted it, so a recorded body with `detail` (e.g. via `rerun` or an
    A/B leg) sailed through `build_batch_spec` and only failed later, deep in rendering. It
    must be refused up front, before planning, with the same reason `/api/config` reports."""
    from skua.config import load_config
    from skua.playground.app import create_app
    from skua.storage.local import LocalStorage

    db_path = tmp_path / "skua.db"
    data_root = tmp_path / "data"
    config = load_config(
        overrides={"paths": {"data_root": str(data_root), "db_path": str(db_path)}}
    )
    app = create_app(
        db_path,
        LocalStorage(tmp_path / "files"),
        config,
        detail_available=False,
        detail_unavailable_reason="없음",
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/generate",
            json={"prompt": "a girl", "detail": {"stages": {"hand": {"enabled": True}}}},
        )
    assert response.status_code == 422
    assert response.json()["detail"] == "없음"


def test_generate_still_works_when_the_preflight_failed(tmp_path):
    """A failed preflight disables the UI toggle; it must NOT block plain generation --
    the detail pipeline is an add-on, not a dependency."""
    from skua.config import load_config
    from skua.playground.app import create_app
    from skua.storage.local import LocalStorage

    db_path = tmp_path / "skua.db"
    data_root = tmp_path / "data"
    config = load_config(
        overrides={"paths": {"data_root": str(data_root), "db_path": str(db_path)}}
    )
    app = create_app(
        db_path,
        LocalStorage(tmp_path / "files"),
        config,
        detail_available=False,
        detail_unavailable_reason="없음",
    )
    with TestClient(app) as client:
        response = client.post("/api/generate", json={"prompt": "a girl"})
    assert response.status_code == 200
