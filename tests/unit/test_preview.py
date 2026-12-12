from __future__ import annotations

from pathlib import Path

import pytest

from skua.comfy import preview
from skua.comfy.preview import load_preview_params
from skua.comfy.workflow import LoraSpec, RenderParams
from skua.errors import SpecError
from skua.generate.matrix import expand
from skua.generate.spec import load_spec

SPEC = Path(__file__).resolve().parents[2] / "specs" / "demo.yaml"


def expected_params(index: int, *, prefix: str = "preview") -> RenderParams:
    """The RenderParams `--index N` must produce, derived from the one real expander."""
    spec = load_spec(SPEC)
    item = expand(spec)[index]
    return RenderParams(
        prompt=item.prompt,
        negative_prompt=item.negative_prompt,
        seed=item.seed,
        steps=item.steps,
        cfg=item.cfg,
        sampler=item.sampler,
        scheduler=item.scheduler,
        width=item.width,
        height=item.height,
        model=spec.model,
        filename_prefix=f"{prefix}/{index:04d}",
        loras=[LoraSpec(name=lora.name, strength=lora.strength) for lora in spec.loras],
    )


def test_preview_index_matches_expand_index_for_every_image() -> None:
    total = len(expand(load_spec(SPEC)))
    assert total == 4  # demo spec: 2 lighting x 2 landscape, per_variant 1
    for index in range(total):
        assert load_preview_params(SPEC, index) == expected_params(index)


def test_preview_index_zero_is_the_first_combination() -> None:
    params = load_preview_params(SPEC, 0)
    assert params.seed == 1234567
    assert params.steps == 8
    assert params.cfg == 6.0
    assert params.sampler == "dpmpp_2m"
    assert params.scheduler == "karras"
    assert params.width == 512
    assert params.height == 512
    assert params.model == "mock-checkpoint.safetensors"
    assert params.negative_prompt.startswith("lowres")
    assert params.prompt == "morning light over a mountain lake, landscape illustration"
    assert not params.prompt.endswith("\n")
    assert [(lora.name, lora.strength) for lora in params.loras] == [
        ("mock-lora.safetensors", 0.80)
    ]


def test_preview_incrementing_seed() -> None:
    assert load_preview_params(SPEC, 3).seed == 1234570


def test_preview_filename_prefix_is_configurable() -> None:
    params = load_preview_params(SPEC, 2, default_filename_prefix="scratch")
    assert params.filename_prefix == "scratch/0002"
    assert params == expected_params(2, prefix="scratch")


def test_preview_index_out_of_range() -> None:
    with pytest.raises(SpecError, match="out of range"):
        load_preview_params(SPEC, 99)
    with pytest.raises(SpecError, match="out of range"):
        load_preview_params(SPEC, -1)  # never silently wrap to the last image


def test_missing_spec_file_raises(tmp_path: Path) -> None:
    with pytest.raises(SpecError):
        load_preview_params(tmp_path / "nope.yaml", 0)


def test_spec_with_missing_prompt_variable_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(
        "version: 1\nname: b\nworkflow: sdxl_txt2img\nmodel: m.safetensors\n"
        "prompt_template: '{character} in {setting}'\n"
        "variables:\n  character: ['c']\n"
        "params: {steps: 20, cfg: 5.0, sampler: euler, width: 1024, height: 1024}\n"
        "seeds: {policy: fixed, base: 1}\n",
        encoding="utf-8",
    )
    with pytest.raises(SpecError, match="undeclared variables"):
        load_preview_params(path, 0)


def test_preview_owns_no_expander_any_more() -> None:
    assert not hasattr(preview, "preview_combinations")
    assert not hasattr(preview, "_SCALAR_PARAM_DEFAULTS")
