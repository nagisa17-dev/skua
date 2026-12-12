"""Pure expansion of a `BatchSpec` into the ordered list of images to generate.

Determinism is the whole point: `plan` writes every seed and file name into the DB
up front, so a partial re-run can never produce a different image for a given seq.

Ordering contract
-----------------
1. Axes are `variables` in YAML file order, then list-valued `params` in YAML file
   order (`ParamsSpec.axis_order()`).  This order is not ours to choose: M0-M1's
   `comfy/preview.py` already exposes it through `pipeline comfy render-workflow
   --index N`, so it is reproduced verbatim and preview delegates here (below).
2. `matrix` is `itertools.product` over the axes - the last axis varies fastest.
3. `zip` walks the axes index-wise; axes of length 1 broadcast.
4. `random` draws each axis independently (with replacement) from an RNG seeded with
   the first 64 bits of `spec_hash`, so the sample is reproducible from the spec alone.
5. `seeds.per_variant` is the innermost repetition: one combination emits
   `per_variant` consecutive images that differ only by seed.
6. `count` truncates the resulting *image* stream (after per-variant expansion), which
   makes `count` mean "how many images do I get" for every expand mode.

`expand(spec)[N]` is what `pipeline comfy render-workflow --index N` renders (seq N+1);
`skua.comfy.preview.load_preview_params` is a thin adapter over this function and holds
no expansion logic of its own.

Seed policies (spec §5): `fixed` -> `base` for every image (A/B variable comparison),
`incrementing` -> `base + (seq - 1)`, `random` -> the first 8 bytes of
`sha256(f"{spec_hash}:{seq}")` masked to 63 bits (positive, fits SQLite's signed
64-bit INTEGER and ComfyUI's seed widget).
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product
from typing import Any

from skua.comfy.workflow import render_prompt
from skua.errors import SpecError
from skua.generate.spec import BatchSpec, spec_hash

_SEED_MASK = (1 << 63) - 1

# (kind, name, values) where kind is "var" or "param"
_Axis = tuple[str, str, list[Any]]


@dataclass(frozen=True)
class PlannedImage:
    seq: int
    vars: dict[str, str]
    steps: int
    cfg: float
    sampler: str
    scheduler: str | None
    width: int
    height: int
    seed: int
    prompt: str
    negative_prompt: str


def _axes(spec: BatchSpec) -> list[_Axis]:
    axes: list[_Axis] = [("var", key, list(values)) for key, values in spec.variables.items()]
    axes += [("param", name, values) for name, values in spec.params.axes()]
    return axes


def _split(axes: list[_Axis], values: tuple[Any, ...]) -> tuple[dict[str, str], dict[str, Any]]:
    variables: dict[str, str] = {}
    params: dict[str, Any] = {}
    for (kind, name, _), value in zip(axes, values, strict=True):
        if kind == "var":
            variables[name] = str(value)
        else:
            params[name] = value
    return variables, params


def _zip_stream(axes: list[_Axis]) -> Iterator[tuple[Any, ...]]:
    length = max((len(values) for _, _, values in axes), default=1)
    for i in range(length):
        yield tuple(values[0] if len(values) == 1 else values[i] for _, _, values in axes)


def _random_stream(axes: list[_Axis], rng: random.Random) -> Iterator[tuple[Any, ...]]:
    while True:
        yield tuple(rng.choice(values) for _, _, values in axes)


def _seed_for(spec: BatchSpec, shash: str, seq: int) -> int:
    policy = spec.seeds.policy
    if policy == "fixed":
        return spec.seeds.base
    if policy == "incrementing":
        return spec.seeds.base + (seq - 1)
    digest = hashlib.sha256(f"{shash}:{seq}".encode()).digest()
    return int.from_bytes(digest[:8], "big") & _SEED_MASK


def expand(spec: BatchSpec) -> list[PlannedImage]:
    """Expand `spec` into the ordered, fully determined list of images to generate."""
    shash = spec_hash(spec)
    axes = _axes(spec)

    stream: Iterator[tuple[Any, ...]]
    if spec.expand == "matrix":
        stream = product(*[values for _, _, values in axes])
    elif spec.expand == "zip":
        stream = _zip_stream(axes)
    else:
        if spec.count is None:  # guarded by BatchSpec validation; defensive for direct calls
            raise SpecError("count is required when expand='random'")
        stream = _random_stream(axes, random.Random(int(shash[:16], 16)))

    scalars = spec.params.scalars()
    limit = spec.count
    planned: list[PlannedImage] = []

    for values in stream:
        variables, axis_params = _split(axes, values)
        merged = {**scalars, **axis_params}
        # stripped: block-scalar templates end in a newline, which has no business in
        # the DB `prompt` column or in a ComfyUI text node (preview.py stripped too).
        prompt = render_prompt(spec.prompt_template, variables).strip()
        scheduler = merged["scheduler"]
        for _ in range(spec.seeds.per_variant):
            if limit is not None and len(planned) >= limit:
                return planned
            seq = len(planned) + 1
            planned.append(
                PlannedImage(
                    seq=seq,
                    vars=dict(variables),
                    steps=int(merged["steps"]),
                    cfg=float(merged["cfg"]),
                    sampler=str(merged["sampler"]),
                    scheduler=None if scheduler is None else str(scheduler),
                    width=int(merged["width"]),
                    height=int(merged["height"]),
                    seed=_seed_for(spec, shash, seq),
                    prompt=prompt,
                    negative_prompt=spec.negative_prompt,
                )
            )
        if limit is not None and len(planned) >= limit:
            return planned
    return planned
