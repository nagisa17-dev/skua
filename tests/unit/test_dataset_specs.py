from __future__ import annotations

from pathlib import Path

import pytest

from skua.generate.matrix import expand
from skua.generate.spec import load_spec
from skua.train.captions import CHARACTER, derive_caption

SPEC_DIR = Path(__file__).resolve().parents[2] / "specs"
NAMES = ("studio", "outdoor", "indoor", "closeup")
SEED_BASES = {
    "studio": 5_000_000,
    "outdoor": 5_100_000,
    "indoor": 5_200_000,
    "closeup": 5_300_000,
}


@pytest.fixture(params=NAMES)
def dataset_spec(request):
    return request.param, load_spec(SPEC_DIR / f"dataset_char01_{request.param}.yaml")


def test_expands_to_72_candidates(dataset_spec):
    _, spec = dataset_spec
    assert len(expand(spec)) == 72


def test_canonical_descriptor_is_fixed(dataset_spec):
    _, spec = dataset_spec
    assert spec.variables["character"] == [CHARACTER]
    assert spec.variables["hair"] == ["long black hair"]
    assert spec.variables["style"] == ["photorealistic"]


def test_axis_cardinalities_match_the_spec_ranges(dataset_spec):
    _, spec = dataset_spec
    assert len(spec.variables["outfit"]) == 4
    assert len(spec.variables["pose"]) == 3
    assert len(spec.variables["lighting"]) == 3
    assert len(spec.variables["angle"]) == 2


def test_generation_params(dataset_spec):
    _, spec = dataset_spec
    assert (spec.params.steps, spec.params.cfg) == (28, 6.0)
    assert (spec.params.sampler, spec.params.scheduler) == ("dpmpp_2m", "karras")
    assert (spec.params.width, spec.params.height) == (1024, 1024)


def test_no_lora_is_applied_to_the_candidate_pool(dataset_spec):
    _, spec = dataset_spec
    assert spec.loras == []


def test_seed_ranges_are_disjoint(dataset_spec):
    name, spec = dataset_spec
    assert spec.seeds.policy == "incrementing"
    assert spec.seeds.per_variant == 1
    assert spec.seeds.base == SEED_BASES[name]
    seeds = [item.seed for item in expand(spec)]
    assert seeds == list(range(SEED_BASES[name], SEED_BASES[name] + 72))


def test_phash_is_relaxed_so_curation_can_do_the_deduplication(dataset_spec):
    _, spec = dataset_spec
    assert spec.qc["phash"] == {"max_similarity": 0.98, "blocking": False}


def test_closeup_raises_the_face_area_ceiling():
    spec = load_spec(SPEC_DIR / "dataset_char01_closeup.yaml")
    assert spec.qc["face"]["max_face_area_ratio"] == 0.85


def test_every_planned_image_derives_a_trigger_first_caption(dataset_spec):
    _, spec = dataset_spec
    captions = {derive_caption(item.vars) for item in expand(spec)}
    # angle is deliberately not part of the caption (it's a generation axis, not an
    # identity attribute - see captions.CAPTION_VAR_ORDER), so the 2 angle variants of
    # each outfit x pose x lighting combination collapse onto one shared caption:
    # 4 outfits x 3 poses x 3 lighting = 36 distinct captions, not 72.
    assert len(captions) == 36
    for caption in captions:
        assert caption.startswith("char01, 1girl, long black hair, blue eyes, ")
        assert caption.endswith(", photorealistic")


def test_all_four_specs_have_distinct_names_and_settings():
    specs = [load_spec(SPEC_DIR / f"dataset_char01_{name}.yaml") for name in NAMES]
    assert len({spec.name for spec in specs}) == 4
    assert len({spec.variables["setting"][0] for spec in specs}) == 4
