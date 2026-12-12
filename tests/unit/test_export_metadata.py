from __future__ import annotations

import io
import json

import piexif
import pytest
from PIL import Image as PILImage

from skua.config import load_config
from skua.db.models import Batch, Image
from skua.errors import SpecError
from skua.export.metadata import build_sidecar, embed_kwargs


def _batch() -> Batch:
    return Batch(
        id="01BATCH0000000000000000000",
        name="demo-batch",
        spec_path=None,
        spec_json="{}",
        spec_hash="hash",
        workflow_template="sdxl_txt2img",
        status="completed",
        planned_count=1,
        created_at="2026-08-20T00:00:00Z",
        updated_at="2026-08-20T00:00:00Z",
        completed_at="2026-08-20T00:05:00Z",
    )


def _image(content_grade: str) -> Image:
    return Image(
        id="01IMAGE00000000000000000001",
        batch_id="01BATCH0000000000000000000",
        seq=1,
        parent_image_id=None,
        status="qc_pass",
        character="char01",
        style="photorealistic",
        content_grade=content_grade,
        model="juggernautXL_v9.safetensors",
        lora_json=json.dumps([{"name": "char01_lora.safetensors", "strength": 0.8}]),
        prompt="a photo of char01",
        negative_prompt="blurry",
        vars_json="{}",
        seed=1234567,
        cfg=6.0,
        steps=28,
        sampler="dpmpp_2m",
        scheduler="karras",
        width=1024,
        height=1536,
        prompt_id=None,
        file_key="generated/2026/08/01BATCH0000000000000000000/char01_20260820_000000_0001_1234567.png",
        file_bytes=123456,
        sha256="deadbeef",
        phash="0" * 16,
        claim_token=None,
        favorite=0,
        excluded=0,
        export_key=None,
        qc_score=5,
        qc_auto_json=None,
        qc_note=None,
        error=None,
        attempts=1,
        lease_expires_at=None,
        created_at="2026-08-20T00:01:00Z",
        updated_at="2026-08-20T00:01:00Z",
        generated_at="2026-08-20T00:01:00Z",
        qc_auto_at="2026-08-20T00:02:00Z",
        reviewed_at="2026-08-20T00:03:00Z",
        exported_at=None,
    )


def test_build_sidecar_includes_prompt_for_general_grade():
    config = load_config(overrides={"paths": {"data_root": ".", "db_path": "./x.db"}})
    sidecar = build_sidecar(_image("general"), _batch(), config)
    assert sidecar["prompt"] == "a photo of char01"
    assert sidecar["negative_prompt"] == "blurry"
    assert sidecar["character"] == "char01"
    assert sidecar["seed"] == 1234567
    assert sidecar["resolution"] == "1024x1536"
    assert sidecar["batch"] == "demo-batch"
    assert sidecar["loras"] == [{"name": "char01_lora.safetensors", "strength": 0.8}]


def test_build_sidecar_strips_prompt_above_general_grade():
    config = load_config(
        overrides={
            "paths": {"data_root": ".", "db_path": "./x.db"},
            "export": {"strip_prompt_when_grade_above": "general"},
        }
    )
    sidecar = build_sidecar(_image("premium"), _batch(), config)
    assert "prompt" not in sidecar
    assert "negative_prompt" not in sidecar
    assert sidecar["character"] == "char01"


def test_embed_kwargs_png_roundtrip():
    sidecar = {
        "id": "x",
        "prompt": "hello world",
        "seed": 1,
        "steps": 28,
        "sampler": "dpmpp_2m",
        "cfg": 6.0,
        "resolution": "1024x1536",
    }
    kwargs = embed_kwargs("png", sidecar)
    buf = io.BytesIO()
    PILImage.new("RGB", (16, 16)).save(buf, format="PNG", **kwargs)
    buf.seek(0)
    reopened = PILImage.open(buf)
    assert json.loads(reopened.text["skua:meta"]) == sidecar
    assert "parameters" in reopened.text


def test_embed_kwargs_jpeg_roundtrip():
    sidecar = {"id": "x", "prompt": "hello world", "seed": 1}
    kwargs = embed_kwargs("jpeg", sidecar)
    buf = io.BytesIO()
    PILImage.new("RGB", (16, 16)).save(buf, format="JPEG", **kwargs)
    buf.seek(0)
    exif_dict = piexif.load(buf.getvalue())
    raw = exif_dict["Exif"][piexif.ExifIFD.UserComment]
    text = piexif.helper.UserComment.load(raw)
    assert json.loads(text) == sidecar


def test_embed_kwargs_webp_roundtrip():
    sidecar = {"id": "x", "prompt": "hello world", "seed": 1}
    kwargs = embed_kwargs("webp", sidecar)
    buf = io.BytesIO()
    PILImage.new("RGB", (16, 16)).save(buf, format="WEBP", **kwargs)
    buf.seek(0)
    exif_dict = piexif.load(buf.getvalue())
    raw = exif_dict["Exif"][piexif.ExifIFD.UserComment]
    text = piexif.helper.UserComment.load(raw)
    assert json.loads(text) == sidecar


def test_embed_kwargs_rejects_an_unsupported_format_as_a_spec_error():
    with pytest.raises(SpecError, match="unsupported export format"):
        embed_kwargs("bmp", {"id": "x"})
