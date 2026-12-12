from __future__ import annotations

import json
import math

import numpy as np

from skua.util import json_default, sanitize_json_floats


def test_json_default_coerces_numpy_scalar() -> None:
    assert json_default(np.float32(1.5)) == 1.5


def test_json_default_resanitizes_a_nan_numpy_scalar() -> None:
    """`np.float32(nan).item()` is a bare Python `float('nan')`; if `json_default`
    returned it unsanitized, `json.dumps(..., allow_nan=False, default=json_default)`
    would raise ValueError right back out of the fallback it's supposed to fix."""
    assert json_default(np.float32("nan")) is None
    assert json.dumps({"v": np.float32("nan")}, allow_nan=False, default=json_default) == (
        '{"v": null}'
    )


def test_json_default_resanitizes_an_infinite_numpy_scalar() -> None:
    assert json_default(np.float64("inf")) is None
    assert json_default(np.float64("-inf")) is None


def test_sanitize_json_floats_leaves_finite_values_alone() -> None:
    assert sanitize_json_floats({"a": 1.5, "b": [1, 2.0, "x"], "c": None}) == {
        "a": 1.5,
        "b": [1, 2.0, "x"],
        "c": None,
    }


def test_sanitize_json_floats_replaces_non_finite_values_with_none() -> None:
    assert sanitize_json_floats(math.nan) is None
    assert sanitize_json_floats(float("inf")) is None
    assert sanitize_json_floats(float("-inf")) is None
    assert sanitize_json_floats({"v": [math.nan, {"w": float("inf")}]}) == {
        "v": [None, {"w": None}]
    }
