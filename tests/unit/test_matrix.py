from __future__ import annotations

from typing import Any

import pytest

from skua.generate.matrix import expand
from skua.generate.spec import parse_spec


def base_spec(**over: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "name": "t",
        "model": "m.safetensors",
        "prompt_template": "{character}, {hair}, {outfit}, {setting}",
        "negative_prompt": "blurry",
        "variables": {
            "character": ["char01"],
            "hair": ["long black hair", "ponytail"],
            "outfit": ["white dress", "denim jacket"],
            "setting": ["studio background"],
        },
        "params": {
            "steps": 28,
            "cfg": 6.0,
            "sampler": "dpmpp_2m",
            "scheduler": "karras",
            "width": 1024,
            "height": 1536,
        },
        "expand": "matrix",
        "seeds": {"policy": "incrementing", "base": 1000, "per_variant": 2},
    }
    data.update(over)
    return data


def test_matrix_count_and_order() -> None:
    planned = expand(parse_spec(base_spec()))
    assert len(planned) == 8  # 1 x 2 x 2 x 1 combos x per_variant 2
    assert [p.seq for p in planned] == list(range(1, 9))
    # last axis (setting) is length 1; outfit varies fastest, per_variant innermost
    assert [(p.vars["hair"], p.vars["outfit"]) for p in planned] == [
        ("long black hair", "white dress"),
        ("long black hair", "white dress"),
        ("long black hair", "denim jacket"),
        ("long black hair", "denim jacket"),
        ("ponytail", "white dress"),
        ("ponytail", "white dress"),
        ("ponytail", "denim jacket"),
        ("ponytail", "denim jacket"),
    ]


def test_expand_is_deterministic_across_calls() -> None:
    spec = parse_spec(base_spec(seeds={"policy": "random", "base": 0, "per_variant": 1}))
    assert expand(spec) == expand(spec)

    rnd = parse_spec(
        base_spec(expand="random", count=5, seeds={"policy": "random", "base": 0, "per_variant": 1})
    )
    first, second = expand(rnd), expand(rnd)
    assert first == second
    assert len(first) == 5


def test_list_params_join_the_matrix_after_variables() -> None:
    data = base_spec()
    data["params"]["steps"] = [24, 28]
    data["params"]["cfg"] = [5.0, 6.0]
    data["seeds"]["per_variant"] = 1
    planned = expand(parse_spec(data))
    assert len(planned) == 4 * 2 * 2
    assert [(p.steps, p.cfg) for p in planned[:4]] == [(24, 5.0), (24, 6.0), (28, 5.0), (28, 6.0)]
    assert planned[0].vars["hair"] == "long black hair"
    assert planned[4].vars["hair"] == "long black hair"


def test_list_params_follow_yaml_file_order() -> None:
    data = base_spec()
    data["params"] = {
        "cfg": [5.0, 6.0],
        "steps": [24, 28],
        "sampler": "dpmpp_2m",
        "scheduler": "karras",
        "width": 1024,
        "height": 1536,
    }
    data["seeds"]["per_variant"] = 1
    planned = expand(parse_spec(data))
    # cfg is declared first, so it is the slower axis; steps varies fastest
    assert [(p.cfg, p.steps) for p in planned[:4]] == [(5.0, 24), (5.0, 28), (6.0, 24), (6.0, 28)]


def test_count_truncates_in_cartesian_order() -> None:
    data = base_spec()
    data["count"] = 3
    planned = expand(parse_spec(data))
    assert len(planned) == 3
    assert [p.seq for p in planned] == [1, 2, 3]
    assert planned == expand(parse_spec(base_spec()))[:3]


def test_zip_broadcasts_length_one_axes() -> None:
    data = base_spec(expand="zip")
    data["seeds"]["per_variant"] = 1
    planned = expand(parse_spec(data))
    assert len(planned) == 2
    assert [(p.vars["hair"], p.vars["outfit"]) for p in planned] == [
        ("long black hair", "white dress"),
        ("ponytail", "denim jacket"),
    ]
    assert all(p.vars["character"] == "char01" for p in planned)


def test_seed_policy_fixed() -> None:
    data = base_spec()
    data["seeds"] = {"policy": "fixed", "base": 42, "per_variant": 2}
    planned = expand(parse_spec(data))
    assert {p.seed for p in planned} == {42}


def test_seed_policy_incrementing_is_monotonic() -> None:
    planned = expand(parse_spec(base_spec()))
    assert [p.seed for p in planned] == [1000 + i for i in range(8)]


def test_seed_policy_random_is_reproducible_and_in_range() -> None:
    data = base_spec()
    data["seeds"] = {"policy": "random", "base": 0, "per_variant": 1}
    spec = parse_spec(data)
    seeds = [p.seed for p in expand(spec)]
    assert seeds == [p.seed for p in expand(spec)]
    assert len(set(seeds)) == len(seeds)
    assert all(0 <= s < 2**63 for s in seeds)

    other = parse_spec({**data, "name": "t2"})
    assert [p.seed for p in expand(other)] != seeds


def test_prompt_is_rendered_at_expand_time() -> None:
    planned = expand(parse_spec(base_spec()))
    assert planned[0].prompt == "char01, long black hair, white dress, studio background"
    block = base_spec(prompt_template="{character}, {hair}, {outfit}, {setting}\n")
    assert not expand(parse_spec(block))[0].prompt.endswith("\n")
    assert planned[0].negative_prompt == "blurry"
    assert planned[0].scheduler == "karras"
    assert planned[0].width == 1024 and planned[0].height == 1536


def test_random_count_respects_per_variant_grouping() -> None:
    data = base_spec(expand="random", count=5)
    data["seeds"] = {"policy": "incrementing", "base": 0, "per_variant": 3}
    planned = expand(parse_spec(data))
    assert len(planned) == 5
    # groups of per_variant share one combination; the last group is truncated
    assert planned[0].vars == planned[1].vars == planned[2].vars
    assert planned[3].vars == planned[4].vars


def test_planned_images_are_immutable() -> None:
    planned = expand(parse_spec(base_spec()))
    with pytest.raises(AttributeError):
        planned[0].seq = 99  # type: ignore[misc]
