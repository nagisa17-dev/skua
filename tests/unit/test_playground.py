from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from skua.cli import app as cli_app
from skua.comfy.http_client import RealComfyClient
from skua.config import PlaygroundConfig, load_config
from skua.db.engine import connect
from skua.db.repo import Repo
from skua.generate.matrix import expand
from skua.generate.runner import RunReport
from skua.generate.spec import LoraEntry
from skua.playground import app as playground_app_module
from skua.playground.app import create_app
from skua.playground.spec_builder import build_batch_spec
from skua.storage.local import LocalStorage

runner = CliRunner()

_SD_MODEL = "sd_xl_base_1.0.safetensors"
_ANIMAGINE_MODEL = "animagine-xl-4.0.safetensors"
_NOOBAI_MODEL = "NoobAI-XL-v1.1.safetensors"


def _pg_config(**over: Any) -> PlaygroundConfig:
    return PlaygroundConfig(
        models=[_SD_MODEL, _ANIMAGINE_MODEL], lora_name="char01_lora.safetensors", **over
    )


# --------------------------------------------------------------------------- spec_builder


def test_style_photo_appends_tail_and_default_negative():
    spec = build_batch_spec(
        prompt="a girl standing in a street",
        negative=None,
        style="photo",
        model=_SD_MODEL,
        lora_strength=0.7,
        seed=None,
        count=1,
        size="1024x1024",
        config=_pg_config(),
    )
    assert spec.prompt_template == (
        "{character}, photorealistic, detailed skin, 85mm, shallow depth of field"
    )
    assert spec.negative_prompt == (
        "lowres, bad anatomy, bad hands, extra fingers, missing fingers, blurry, "
        "watermark, text, logo, cropped, deformed, ugly, duplicate, multiple girls, "
        "bad face, bad eyes"
    )


def test_style_anime_appends_tail_and_default_negative():
    spec = build_batch_spec(
        prompt="a girl",
        negative=None,
        style="anime",
        model=_SD_MODEL,
        lora_strength=0.7,
        seed=None,
        count=1,
        size="1024x1024",
        config=_pg_config(),
    )
    assert spec.prompt_template == (
        "{character}, anime illustration, cel shading, clean lineart, vibrant colors"
    )
    assert spec.negative_prompt == (
        "photorealistic, photo, 3d render, lowres, bad anatomy, bad hands, extra "
        "fingers, extra limbs, blurry, watermark, text, logo, deformed, multiple girls"
    )


def test_style_none_has_no_tail_and_minimal_negative():
    spec = build_batch_spec(
        prompt="a girl",
        negative=None,
        style="none",
        model=_SD_MODEL,
        lora_strength=0.7,
        seed=None,
        count=1,
        size="1024x1024",
        config=_pg_config(),
    )
    assert spec.prompt_template == "{character}"
    assert spec.negative_prompt == "lowres, bad anatomy, watermark, text"


def test_user_negative_overrides_style_default():
    spec = build_batch_spec(
        prompt="a girl",
        negative="my custom negative",
        style="photo",
        model=_SD_MODEL,
        lora_strength=0.7,
        seed=None,
        count=1,
        size="1024x1024",
        config=_pg_config(),
    )
    assert spec.negative_prompt == "my custom negative"


def test_lora_strength_zero_yields_no_loras():
    spec = build_batch_spec(
        prompt="a girl",
        negative=None,
        style="none",
        model=_SD_MODEL,
        lora_strength=0,
        seed=None,
        count=1,
        size="1024x1024",
        config=_pg_config(),
    )
    assert spec.loras == []


def test_lora_strength_positive_yields_configured_lora():
    spec = build_batch_spec(
        prompt="a girl",
        negative=None,
        style="none",
        model=_SD_MODEL,
        lora_strength=0.4,
        seed=None,
        count=1,
        size="1024x1024",
        config=_pg_config(),
    )
    assert spec.loras == [LoraEntry(name="char01_lora.safetensors", strength=0.4)]


def test_lora_name_override_replaces_the_configured_global_lora():
    """A selected artist-style LoRA (skua.playground.artist_styles) replaces
    `config.lora_name` for this one request -- design decision 21."""
    spec = build_batch_spec(
        prompt="a girl",
        negative=None,
        style="none",
        model=_SD_MODEL,
        lora_strength=0.4,
        seed=None,
        count=1,
        size="1024x1024",
        config=_pg_config(),
        lora_name="style_geometric_demo.safetensors",
    )
    assert spec.loras == [LoraEntry(name="style_geometric_demo.safetensors", strength=0.4)]


def test_lora_name_override_of_none_keeps_the_configured_global_lora():
    spec = build_batch_spec(
        prompt="a girl",
        negative=None,
        style="none",
        model=_SD_MODEL,
        lora_strength=0.4,
        seed=None,
        count=1,
        size="1024x1024",
        config=_pg_config(),
        lora_name=None,
    )
    assert spec.loras == [LoraEntry(name="char01_lora.safetensors", strength=0.4)]


def test_lora_name_override_with_zero_strength_still_yields_no_loras():
    spec = build_batch_spec(
        prompt="a girl",
        negative=None,
        style="none",
        model=_SD_MODEL,
        lora_strength=0,
        seed=None,
        count=1,
        size="1024x1024",
        config=_pg_config(),
        lora_name="style_geometric_demo.safetensors",
    )
    assert spec.loras == []


def test_seed_given_uses_incrementing_policy_from_that_seed():
    """A given seed must be deterministic *and* yield `count` distinct renders —
    `policy="fixed"` would repeat the same seed `count` times instead."""
    spec = build_batch_spec(
        prompt="a girl",
        negative=None,
        style="none",
        model=_SD_MODEL,
        lora_strength=0,
        seed=555,
        count=3,
        size="1024x1024",
        config=_pg_config(),
    )
    assert spec.seeds.policy == "incrementing"
    assert spec.seeds.base == 555
    assert spec.seeds.per_variant == 3
    planned = expand(spec)
    assert [p.seed for p in planned] == [555, 556, 557]


def test_seed_omitted_uses_incrementing_policy_with_random_base():
    spec = build_batch_spec(
        prompt="a girl",
        negative=None,
        style="none",
        model=_SD_MODEL,
        lora_strength=0,
        seed=None,
        count=2,
        size="1024x1024",
        config=_pg_config(),
    )
    assert spec.seeds.policy == "incrementing"
    assert 0 <= spec.seeds.base < 2**31
    assert spec.seeds.per_variant == 2


def test_spec_expands_to_count_images():
    spec = build_batch_spec(
        prompt="a girl",
        negative=None,
        style="none",
        model=_SD_MODEL,
        lora_strength=0,
        seed=1,
        count=4,
        size="1024x1536",
        config=_pg_config(),
    )
    planned = expand(spec)
    assert len(planned) == 4
    assert all(p.width == 1024 and p.height == 1536 for p in planned)


def test_qc_override_lands_in_effective_qc():
    """`spec.qc` must actually reach the merged QC config `run_batch`/`qc.engine`
    see (`Config.qc.merged_with`) — the calibrated sharpness/face overrides are the
    whole point of setting `qc:` on the built spec."""
    spec = build_batch_spec(
        prompt="a girl",
        negative=None,
        style="none",
        model=_SD_MODEL,
        lora_strength=0,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg_config(),
    )
    effective_qc = load_config().qc.merged_with(spec.qc)
    assert effective_qc.sharpness.min_laplacian_var == 50.0
    assert effective_qc.face.max_faces == 1


def test_braces_in_prompt_do_not_break_render_prompt():
    """A user prompt with literal `{...}` must pass through untouched: it is bound as
    the `character` variable's *value*, never re-parsed by `string.Formatter`."""
    spec = build_batch_spec(
        prompt="a {weird} prompt",
        negative=None,
        style="none",
        model=_SD_MODEL,
        lora_strength=0,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg_config(),
    )
    planned = expand(spec)
    assert len(planned) == 1
    assert planned[0].prompt == "a {weird} prompt"


def test_braces_in_prompt_survive_alongside_a_style_tail():
    spec = build_batch_spec(
        prompt="a {weird} prompt",
        negative=None,
        style="photo",
        model=_SD_MODEL,
        lora_strength=0,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg_config(),
    )
    planned = expand(spec)
    assert planned[0].prompt == (
        "a {weird} prompt, photorealistic, detailed skin, 85mm, shallow depth of field"
    )


def test_default_model_keeps_dpmpp_sampler_defaults():
    spec = build_batch_spec(
        prompt="a girl",
        negative=None,
        style="photo",
        model=_SD_MODEL,
        lora_strength=0,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg_config(),
    )
    assert spec.model == _SD_MODEL
    assert spec.params.sampler == "dpmpp_2m"
    assert spec.params.scheduler == "karras"
    assert spec.params.cfg == 6.0


def test_animagine_model_uses_its_own_sampler_defaults():
    spec = build_batch_spec(
        prompt="a girl",
        negative=None,
        style="photo",
        model=_ANIMAGINE_MODEL,
        lora_strength=0,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg_config(),
    )
    assert spec.model == _ANIMAGINE_MODEL
    assert spec.params.sampler == "euler_ancestral"
    assert spec.params.scheduler == "normal"
    assert spec.params.cfg == 5.5


def test_animagine_photo_style_keeps_generic_tail():
    """Only the *anime* preset is redefined for Animagine — other styles keep their
    generic tail even though the sampler defaults still switch."""
    spec = build_batch_spec(
        prompt="a girl",
        negative=None,
        style="photo",
        model=_ANIMAGINE_MODEL,
        lora_strength=0,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg_config(),
    )
    assert spec.prompt_template == (
        "{character}, photorealistic, detailed skin, 85mm, shallow depth of field"
    )


def test_animagine_anime_style_uses_danbooru_tail_and_negative():
    spec = build_batch_spec(
        prompt="a girl",
        negative=None,
        style="anime",
        model=_ANIMAGINE_MODEL,
        lora_strength=0,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg_config(),
    )
    assert spec.prompt_template == ("{character}, masterpiece, high score, great score, absurdres")
    assert spec.negative_prompt == (
        "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, "
        "fewer digits, cropped, worst quality, low quality, low score, bad score, "
        "average score, signature, watermark, username, blurry, multiple girls"
    )


def test_animagine_anime_style_negative_override_still_wins():
    spec = build_batch_spec(
        prompt="a girl",
        negative="custom negative",
        style="anime",
        model=_ANIMAGINE_MODEL,
        lora_strength=0,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg_config(),
    )
    assert spec.negative_prompt == "custom negative"


def test_sd_model_anime_style_keeps_generic_tail_unaffected_by_animagine_branch():
    spec = build_batch_spec(
        prompt="a girl",
        negative=None,
        style="anime",
        model=_SD_MODEL,
        lora_strength=0,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg_config(),
    )
    assert spec.prompt_template == (
        "{character}, anime illustration, cel shading, clean lineart, vibrant colors"
    )


def test_noobai_model_uses_its_own_sampler_defaults():
    spec = build_batch_spec(
        prompt="a girl",
        negative=None,
        style="photo",
        model=_NOOBAI_MODEL,
        lora_strength=0,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg_config(),
    )
    assert spec.model == _NOOBAI_MODEL
    assert spec.params.sampler == "euler_ancestral"
    assert spec.params.scheduler == "normal"
    assert spec.params.cfg == 5.5


def test_noobai_model_name_match_is_case_insensitive():
    spec = build_batch_spec(
        prompt="a girl",
        negative=None,
        style="photo",
        model="noobai-xl-vpred-v1.0.safetensors",
        lora_strength=0,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg_config(),
    )
    assert spec.params.sampler == "euler_ancestral"
    assert spec.params.scheduler == "normal"
    assert spec.params.cfg == 5.5


def test_noobai_photo_style_keeps_generic_tail():
    """Only the *anime* preset is redefined for NoobAI-XL — other styles keep their
    generic tail even though the sampler defaults still switch."""
    spec = build_batch_spec(
        prompt="a girl",
        negative=None,
        style="photo",
        model=_NOOBAI_MODEL,
        lora_strength=0,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg_config(),
    )
    assert spec.prompt_template == (
        "{character}, photorealistic, detailed skin, 85mm, shallow depth of field"
    )


def test_noobai_anime_style_uses_its_own_tail_and_negative():
    spec = build_batch_spec(
        prompt="a girl",
        negative=None,
        style="anime",
        model=_NOOBAI_MODEL,
        lora_strength=0,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg_config(),
    )
    assert spec.prompt_template == (
        "{character}, masterpiece, best quality, newest, absurdres, safe"
    )
    assert spec.negative_prompt == (
        "lowres, worst quality, low quality, old, early, bad anatomy, bad hands, "
        "missing fingers, extra digit, fewer digits, watermark, signature, username, "
        "text, blurry, multiple girls, photorealistic, 3d"
    )


def test_noobai_anime_style_negative_override_still_wins():
    spec = build_batch_spec(
        prompt="a girl",
        negative="custom negative",
        style="anime",
        model=_NOOBAI_MODEL,
        lora_strength=0,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg_config(),
    )
    assert spec.negative_prompt == "custom negative"


def test_noobai_and_animagine_branches_do_not_cross_contaminate():
    """Regression: adding the NoobAI-XL branch must not change Animagine's own
    tail/negative/sampler defaults, and vice versa."""
    animagine_spec = build_batch_spec(
        prompt="a girl",
        negative=None,
        style="anime",
        model=_ANIMAGINE_MODEL,
        lora_strength=0,
        seed=1,
        count=1,
        size="1024x1024",
        config=_pg_config(),
    )
    assert animagine_spec.prompt_template == (
        "{character}, masterpiece, high score, great score, absurdres"
    )
    assert animagine_spec.negative_prompt == (
        "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, "
        "fewer digits, cropped, worst quality, low quality, low score, bad score, "
        "average score, signature, watermark, username, blurry, multiple girls"
    )


# --------------------------------------------------------------------------- FastAPI app


@pytest.fixture
def app_client(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "skua.db"
    data_root = tmp_path / "data"
    conn = connect(db_path)  # create tables up front
    conn.close()
    storage = LocalStorage(root=data_root)
    config = load_config(
        overrides={
            "paths": {"data_root": str(data_root), "db_path": str(db_path)},
            "playground": {
                "models": [_SD_MODEL, _ANIMAGINE_MODEL],
                "lora_name": "char01_lora.safetensors",
                # Isolate from the real skua.toml's [[playground.presets]] tables: this
                # fixture's tests assert the *fallback* one-preset-per-model behaviour
                # (skua.playground.presets.resolve_presets), not whatever presets the
                # project config happens to ship.
                "presets": [],
            },
        }
    )
    app = create_app(db_path, storage, config)
    client = TestClient(app)
    # `_last_model` is process-global (see app.py), not per-app -- reset it so this test's
    # behaviour (and, more importantly, whether the model-switch guard fires a real /free
    # HTTP call to whatever `config.comfy.base_url` happens to be) never depends on what
    # some earlier test in the suite last generated.
    monkeypatch.setattr(playground_app_module, "_last_model", None)
    yield client, db_path
    client.close()


@pytest.fixture
def app_client_with_style(tmp_path: Path, monkeypatch):
    """Same shape as `app_client`, plus a `train.comfy_loras_dir` pointed at a controlled
    tmp directory that actually has `style_geometric_demo.safetensors` published in
    it -- so the shipped artist-style registry's one trained entry with a real file
    resolves as trained (not degraded), deterministically, regardless of what's actually
    installed on the machine running the suite.
    """
    db_path = tmp_path / "skua.db"
    data_root = tmp_path / "data"
    conn = connect(db_path)
    conn.close()
    storage = LocalStorage(root=data_root)
    loras_dir = tmp_path / "comfy_loras"
    loras_dir.mkdir()
    (loras_dir / "style_geometric_demo.safetensors").write_bytes(b"")
    config = load_config(
        overrides={
            "paths": {"data_root": str(data_root), "db_path": str(db_path)},
            "playground": {
                "models": [_SD_MODEL, _ANIMAGINE_MODEL],
                "lora_name": "char01_lora.safetensors",
                "presets": [],
            },
            "train": {"comfy_loras_dir": str(loras_dir)},
        }
    )
    app = create_app(db_path, storage, config)
    client = TestClient(app)
    monkeypatch.setattr(playground_app_module, "_last_model", None)
    yield client, db_path
    client.close()


def _fake_run_batch_immediate(
    repo, storage, client, batch_id, config, on_progress=None, cancel_event=None
):
    images = repo.images(batch_id=batch_id)
    for image in images:
        repo.transition(image.id, allowed_from={"planned"}, to="generating", actor="test")
        repo.transition(image.id, allowed_from={"generating"}, to="generated", actor="test")
    return RunReport(generated=len(images), failed=0, skipped=0)


def test_healthz(app_client):
    client, _db = app_client
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_shell_renders(app_client):
    client, _db = app_client
    r = client.get("/")
    assert r.status_code == 200
    assert "Playground" in r.text


def test_get_repo_opens_its_connection_tolerant_of_a_cross_thread_close(app_client, monkeypatch):
    """Outage 2026-08-28: the server log showed `sqlite3.ProgrammingError: SQLite
    objects created in a thread can only be used in that same thread` raised from
    `conn.close()` inside `get_repo`. Root cause: `get_repo` is a sync-generator
    `Depends`, which Starlette runs via `contextmanager_in_threadpool` -- the
    generator's pre-`yield` half (`connect()`) and its post-`yield` `finally` half
    (`conn.close()`) are each dispatched with their own `run_in_threadpool` call, and
    anyio's worker pool does not promise those two calls land on the same OS thread.
    tests/unit/test_engine.py has the true repro (open on one thread, close on
    another) directly against `connect()`; this pins the *construction pattern* --
    that `get_repo` actually asks for the `check_same_thread=False` connection the
    fix needs -- without depending on anyio's non-deterministic scheduling to
    reproduce the crash live through a real request.
    """
    client, _db = app_client
    calls: list[dict[str, object]] = []
    real_connect = playground_app_module.connect

    def _spy_connect(db_path: Path, **kwargs: object) -> object:
        calls.append(kwargs)
        return real_connect(db_path, **kwargs)

    monkeypatch.setattr(playground_app_module, "connect", _spy_connect)
    r = client.get("/api/history")
    assert r.status_code == 200
    # `calls == [...]` (exact single-call equality) would be immune to a legitimate
    # extra call this request itself makes, but brittle against a stray connect from
    # cross-test coupling (e.g. a background thread from an earlier test landing
    # here) -- what actually matters is that every call this spy saw used the fix's
    # `check_same_thread=False`, and that it saw at least one.
    assert calls and all(c == {"check_same_thread": False} for c in calls)


def test_api_config_returns_configured_models(app_client):
    client, _db = app_client
    r = client.get("/api/config")
    assert r.status_code == 200
    assert r.json()["models"] == [_SD_MODEL, _ANIMAGINE_MODEL]


@pytest.mark.parametrize(
    "overrides",
    [
        {"lora_strength": 1.5},
        {"lora_strength": -0.1},
        {"count": 0},
        {"count": 5},
        {"style": "sepia"},
        {"prompt": ""},
        {"prompt": "x" * 8001},
        {"size": "512x512"},
        {"seed": -1},
        {"model": "not-a-configured-model.safetensors"},
    ],
)
def test_generate_body_validation_422(app_client, overrides):
    client, _db = app_client
    body = {"prompt": "a girl"} | overrides
    r = client.post("/api/generate", json=body)
    assert r.status_code == 422


def test_generate_with_explicit_valid_model_is_accepted(app_client, monkeypatch):
    client, _db = app_client
    monkeypatch.setattr(playground_app_module, "run_batch", _fake_run_batch_immediate)

    r = client.post("/api/generate", json={"prompt": "a girl", "model": _ANIMAGINE_MODEL})
    assert r.status_code == 200

    thread: threading.Thread = client.app.state.last_thread
    thread.join(timeout=5)


def test_api_config_returns_models_and_presets(app_client):
    client, _db = app_client
    body = client.get("/api/config").json()
    assert body["models"] == [_SD_MODEL, _ANIMAGINE_MODEL]
    # No [[playground.presets]] configured (see app_client's isolated overrides), so this
    # expands to one fallback preset per (model, style) -- see
    # presets.resolve_presets / _fallback_presets_for_model.
    ids = [p["id"] for p in body["presets"]]
    assert ids == [
        "sdxl-photo",
        "sdxl-anime",
        "sdxl-none",
        "animagine-photo",
        "animagine-anime",
        "animagine-none",
    ]
    first = body["presets"][0]
    assert set(first) >= {
        "id",
        "label",
        "model",
        "workflow",
        "prediction",
        "steps",
        "cfg",
        "sampler",
        "scheduler",
        "rescale_multiplier",
        "quality_tags",
        "negative",
    }


def test_api_config_includes_artist_style_registry(app_client_with_style):
    client, _db = app_client_with_style
    body = client.get("/api/config").json()
    by_id = {s["id"]: s for s in body["artist_styles"]}
    assert set(by_id) == {"ink_lines", "soft_light", "geometric_demo", "watercolor_demo"}

    ink_lines = by_id["ink_lines"]
    assert ink_lines["label"] == "Ink Lines"
    assert ink_lines["prompt_tag"] == "ink_lines"
    assert ink_lines["lora_name"] is None
    assert ink_lines["default_strength"] is None
    assert ink_lines["trained"] is False

    az = by_id["geometric_demo"]
    assert az["prompt_tag"] == "skua_sty_geometric_demo"
    assert az["lora_name"] == "style_geometric_demo.safetensors"
    assert az["default_strength"] == 0.8
    assert az["trained"] is True

    # watercolor_demo's LoRA file isn't published in this fixture's loras dir -- it degrades to
    # prompt-tag-only, exactly like a real machine that hasn't published every LoRA yet.
    alcott = by_id["watercolor_demo"]
    assert alcott["lora_name"] is None
    assert alcott["default_strength"] is None
    assert alcott["trained"] is False


def _spec_of(db_path: Path, batch_id: str) -> dict[str, Any]:
    """The `spec` half of `batches.spec_json`'s snapshot (see runner.build_spec_json --
    it also carries the full effective config and merged qc alongside the spec)."""
    conn = connect(db_path)
    try:
        batch = Repo(conn).get_batch(batch_id)
        assert batch is not None
        return json.loads(batch.spec_json)["spec"]
    finally:
        conn.close()


def test_generate_with_a_known_style_lora_id_selects_its_lora_in_the_spec(
    app_client_with_style, monkeypatch
):
    client, db_path = app_client_with_style
    monkeypatch.setattr(playground_app_module, "run_batch", _fake_run_batch_immediate)
    r = client.post(
        "/api/generate",
        json={
            "prompt": "a girl",
            "lora_strength": 0.5,
            "style_lora": {"id": "geometric_demo"},
        },
    )
    assert r.status_code == 200
    client.app.state.last_thread.join(timeout=5)
    spec = _spec_of(db_path, r.json()["batch_id"])
    assert spec["loras"] == [{"name": "style_geometric_demo.safetensors", "strength": 0.5}]


def test_generate_with_an_unknown_style_lora_id_is_422(app_client_with_style):
    client, _db = app_client_with_style
    r = client.post(
        "/api/generate", json={"prompt": "a girl", "style_lora": {"id": "does-not-exist"}}
    )
    assert r.status_code == 422


def test_generate_with_a_native_only_style_lora_id_is_422(app_client_with_style):
    """`ink_lines` is a native-tag-only entry (no `lora_name`) -- selecting it as a `style_lora`
    is a client error, not a silent no-op, matching decision 21's "at most one *trained*
    style LoRA" contract."""
    client, _db = app_client_with_style
    r = client.post("/api/generate", json={"prompt": "a girl", "style_lora": {"id": "ink_lines"}})
    assert r.status_code == 422


def test_generate_with_a_degraded_style_lora_id_is_422(app_client_with_style):
    """watercolor_demo's LoRA file is not published in this fixture's loras dir, so the registry
    entry degraded to prompt-tag-only -- selecting it as `style_lora` must 422 exactly like
    a native artist, not silently fall back to the global default LoRA."""
    client, _db = app_client_with_style
    r = client.post(
        "/api/generate", json={"prompt": "a girl", "style_lora": {"id": "watercolor_demo"}}
    )
    assert r.status_code == 422


def test_history_round_trip_persists_the_style_lora_selection(app_client_with_style, monkeypatch):
    client, _db = app_client_with_style
    monkeypatch.setattr(playground_app_module, "run_batch", _fake_run_batch_immediate)
    r = client.post(
        "/api/generate",
        json={"prompt": "a girl", "style_lora": {"id": "geometric_demo"}},
    )
    assert r.status_code == 200
    batch_id = r.json()["batch_id"]
    client.app.state.last_thread.join(timeout=5)

    history = client.get("/api/history").json()
    entry = next(e for e in history["entries"] if e["batch_id"] == batch_id)
    assert entry["request"]["style_lora"] == {"id": "geometric_demo"}


def test_generate_with_an_unknown_preset_id_is_422(app_client):
    client, _db = app_client
    r = client.post("/api/generate", json={"prompt": "a girl", "preset": "nope"})
    assert r.status_code == 422


def test_generate_with_a_known_preset_id_is_accepted(app_client, monkeypatch):
    client, _db = app_client
    monkeypatch.setattr(playground_app_module, "run_batch", _fake_run_batch_immediate)
    r = client.post("/api/generate", json={"prompt": "a girl", "preset": "animagine-anime"})
    assert r.status_code == 200
    client.app.state.last_thread.join(timeout=5)


def test_generate_runs_in_background_thread_and_poll_reflects_status(app_client, monkeypatch):
    client, _db_path = app_client
    monkeypatch.setattr(playground_app_module, "run_batch", _fake_run_batch_immediate)

    r = client.post("/api/generate", json={"prompt": "a girl in a park", "count": 2})
    assert r.status_code == 200
    body = r.json()
    batch_id = body["batch_id"]
    assert len(body["image_ids"]) == 2

    thread: threading.Thread = client.app.state.last_thread
    thread.join(timeout=5)
    assert not thread.is_alive()

    r2 = client.get(f"/api/batch/{batch_id}")
    assert r2.status_code == 200
    statuses = [row["status"] for row in r2.json()]
    assert statuses == ["generated", "generated"]
    assert all("seed" in row and "seq" in row for row in r2.json())


def test_generate_batch_unknown_id_is_404(app_client):
    client, _db = app_client
    r = client.get("/api/batch/does-not-exist")
    assert r.status_code == 404


def test_concurrent_generate_enqueues_instead_of_409(app_client, monkeypatch):
    """docs/superpowers/plans/2026-09-04-generation-queue.md, Task 1: a second
    `/api/generate` while one is already running no longer 409s -- it is admitted to
    the bounded FIFO queue and reports `queued`/`position` instead. See
    test_playground_queue.py for the full admission/ordering/dedup/limit contract;
    this keeps the pre-queue name's spirit (busy does not reject) with the new
    outcome."""
    client, _db = app_client
    release = threading.Event()

    def blocking_run_batch(
        repo, storage, client_, batch_id, config, on_progress=None, cancel_event=None
    ):
        release.wait(timeout=5)
        return _fake_run_batch_immediate(repo, storage, client_, batch_id, config)

    monkeypatch.setattr(playground_app_module, "run_batch", blocking_run_batch)

    r1 = client.post("/api/generate", json={"prompt": "first prompt"})
    assert r1.status_code == 200
    first_thread: threading.Thread = client.app.state.last_thread

    r2 = client.post("/api/generate", json={"prompt": "second prompt"})
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["queued"] is True
    assert body2["position"] == 1
    assert body2["entry_id"] is not None

    release.set()
    first_thread.join(timeout=5)
    assert not first_thread.is_alive()


def test_favorite_toggle_round_trips_through_batch_status(app_client, monkeypatch):
    client, _db = app_client
    monkeypatch.setattr(playground_app_module, "run_batch", _fake_run_batch_immediate)
    r = client.post("/api/generate", json={"prompt": "a girl"})
    client.app.state.last_thread.join(timeout=5)
    image_id = r.json()["image_ids"][0]

    rows = client.get(f"/api/batch/{r.json()['batch_id']}").json()
    assert rows[0]["favorite"] is False

    fav = client.post(f"/api/images/{image_id}/favorite", json={"value": True})
    assert fav.status_code == 200
    assert fav.json() == {"ok": True, "id": image_id, "favorite": True, "excluded": False}

    rows = client.get(f"/api/batch/{r.json()['batch_id']}").json()
    assert rows[0]["favorite"] is True

    unfav = client.post(f"/api/images/{image_id}/favorite", json={"value": False})
    assert unfav.status_code == 200
    rows = client.get(f"/api/batch/{r.json()['batch_id']}").json()
    assert rows[0]["favorite"] is False


def test_favorite_unknown_id_is_404(app_client):
    client, _db = app_client
    r = client.post("/api/images/does-not-exist/favorite", json={"value": True})
    assert r.status_code == 404


def test_favorite_missing_value_is_422(app_client):
    client, _db = app_client
    r = client.post("/api/images/does-not-exist/favorite", json={})
    assert r.status_code == 422


def test_media_unknown_id_is_404_not_traversal(app_client):
    client, _db = app_client
    r = client.get("/media/does-not-exist?size=full")
    assert r.status_code == 404
    r2 = client.get("/media/..%2F..%2Fetc%2Fpasswd?size=full")
    assert r2.status_code == 404


# --------------------------------------------------------------------- model-switch guard


@pytest.fixture
def app_client_with_comfy(tmp_path: Path, mock_server: str, monkeypatch):
    """Like `app_client`, but `config.comfy.base_url` points at a real (mock) ComfyUI --
    needed only by the model-switch guard tests below, which must observe a real
    `POST /free` landing on the wire, not just that `run_batch` got called."""
    db_path = tmp_path / "skua.db"
    data_root = tmp_path / "data"
    conn = connect(db_path)
    conn.close()
    storage = LocalStorage(root=data_root)
    config = load_config(
        overrides={
            "paths": {"data_root": str(data_root), "db_path": str(db_path)},
            "comfy": {"base_url": mock_server},
            "playground": {
                "models": [_SD_MODEL, _ANIMAGINE_MODEL],
                "lora_name": "char01_lora.safetensors",
                "presets": [],
            },
        }
    )
    app = create_app(db_path, storage, config)
    client = TestClient(app)
    monkeypatch.setattr(playground_app_module, "run_batch", _fake_run_batch_immediate)
    monkeypatch.setattr(playground_app_module, "_last_model", None)
    yield client, mock_server
    client.close()


def _free_calls(mock_server: str) -> int:
    return int(httpx.get(f"{mock_server}/_mock/free_calls", timeout=10).json()["count"])


def test_generate_same_model_twice_does_not_free_memory(app_client_with_comfy):
    client, mock_server = app_client_with_comfy

    r1 = client.post("/api/generate", json={"prompt": "a girl", "model": _SD_MODEL})
    assert r1.status_code == 200
    client.app.state.last_thread.join(timeout=5)

    r2 = client.post("/api/generate", json={"prompt": "a girl at the beach", "model": _SD_MODEL})
    assert r2.status_code == 200
    client.app.state.last_thread.join(timeout=5)

    assert _free_calls(mock_server) == 0


def test_generate_model_switch_frees_memory_once(app_client_with_comfy):
    client, mock_server = app_client_with_comfy

    r1 = client.post("/api/generate", json={"prompt": "a girl", "model": _SD_MODEL})
    assert r1.status_code == 200
    client.app.state.last_thread.join(timeout=5)
    assert _free_calls(mock_server) == 0  # first generation ever: nothing to free relative to

    r2 = client.post("/api/generate", json={"prompt": "a girl", "model": _ANIMAGINE_MODEL})
    assert r2.status_code == 200
    client.app.state.last_thread.join(timeout=5)
    assert _free_calls(mock_server) == 1

    # A third call back on the *original* model is still a switch -- the guard compares
    # against the last model actually run, not "have we ever seen this model before".
    r3 = client.post("/api/generate", json={"prompt": "a girl", "model": _SD_MODEL})
    assert r3.status_code == 200
    client.app.state.last_thread.join(timeout=5)
    assert _free_calls(mock_server) == 2


def test_ab_compare_frees_memory_between_legs_with_different_models(app_client_with_comfy):
    """A/B's two legs run sequentially on one thread (see `_start`); when they use
    different models, the guard must fire *between* them, exactly as if they were two
    separate `/api/generate` calls."""
    client, mock_server = app_client_with_comfy

    # Warm `_last_model` up front so the assertions below isolate "between legs" from
    # "first generation ever".
    warm = client.post("/api/generate", json={"prompt": "warm up", "model": _SD_MODEL})
    assert warm.status_code == 200
    client.app.state.last_thread.join(timeout=5)
    assert _free_calls(mock_server) == 0

    body = {
        "a": {"prompt": "a girl", "model": _SD_MODEL},
        "b": {"prompt": "a girl", "model": _ANIMAGINE_MODEL},
    }
    r = client.post("/api/ab", json=body)
    assert r.status_code == 200
    client.app.state.last_thread.join(timeout=5)

    assert _free_calls(mock_server) == 1


def test_ab_compare_same_model_both_legs_does_not_free_memory(app_client_with_comfy):
    client, mock_server = app_client_with_comfy

    body = {
        "a": {"prompt": "a girl", "model": _SD_MODEL},
        "b": {"prompt": "a boy", "model": _SD_MODEL},
    }
    r = client.post("/api/ab", json=body)
    assert r.status_code == 200
    client.app.state.last_thread.join(timeout=5)

    assert _free_calls(mock_server) == 0


# --------------------------------------------------------------------------- CLI


def test_playground_boots_uvicorn_when_comfy_healthy(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "skua.db"
    data_root = tmp_path / "data"
    monkeypatch.setenv("SKUA__PATHS__DB_PATH", str(db_path))
    monkeypatch.setenv("SKUA__PATHS__DATA_ROOT", str(data_root))
    monkeypatch.setattr(RealComfyClient, "health", lambda self: True)

    calls = {}

    def fake_run(app_obj, host, port):
        calls["app_obj"] = app_obj
        calls["host"] = host
        calls["port"] = port

    opened = {}

    def fake_open(url):
        opened["url"] = url

    monkeypatch.setattr("skua.cli.uvicorn.run", fake_run)
    monkeypatch.setattr("skua.cli.webbrowser.open", fake_open)

    result = runner.invoke(cli_app, ["playground", "--port", "9911", "--open"])

    assert result.exit_code == 0, result.output
    assert calls["port"] == 9911
    assert calls["app_obj"] is not None
    assert "9911" in opened["url"]


def test_playground_refuses_to_boot_when_comfy_unreachable(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "skua.db"
    data_root = tmp_path / "data"
    monkeypatch.setenv("SKUA__PATHS__DB_PATH", str(db_path))
    monkeypatch.setenv("SKUA__PATHS__DATA_ROOT", str(data_root))
    monkeypatch.setattr(RealComfyClient, "health", lambda self: False)
    monkeypatch.setattr("skua.cli.uvicorn.run", lambda *a, **k: pytest.fail("must not boot"))

    result = runner.invoke(cli_app, ["playground"])

    assert result.exit_code == 1
    assert "unreachable" in result.output.lower() or "comfy" in result.output.lower()
