"""Batch spec (YAML) model, loader and canonical hash.

`spec_hash` is the batch identity key (spec §5): re-running the same spec picks up
the existing batch instead of creating a second one.  It is the sha256 of the
*canonical* JSON dump of the validated model - sorted keys, no whitespace - so YAML
key order, indentation and comments cannot change it, while any semantic field
(including `name`) does.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from string import Formatter
from typing import Any, ClassVar, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from skua.errors import SpecError

ExpandMode = Literal["matrix", "zip", "random"]
SeedPolicy = Literal["fixed", "incrementing", "random"]


class LoraEntry(BaseModel):
    """One LoRA slot: file name plus a single strength applied to model and clip."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    strength: float = 0.8


class ParamsSpec(BaseModel):
    """Sampler parameters.  Every field is scalar *or* a list; a list makes it a
    matrix/zip axis.

    Axis order is the order the keys appear in the YAML file - that is the ordering
    `pipeline comfy render-workflow --index N` already exposes (M0-M1 `comfy/preview.py`)
    and it is what an author sees when they read their own spec.  Keys the file omits
    fall back to `AXIS_ORDER`.
    """

    model_config = ConfigDict(extra="forbid")

    steps: int | list[int] = 28
    cfg: float | list[float] = 6.0
    sampler: str | list[str] = "dpmpp_2m"
    scheduler: str | list[str] | None = "karras"
    width: int | list[int] = 1024
    height: int | list[int] = 1024
    declared_order: tuple[str, ...] = Field(default=(), exclude=True, repr=False)

    AXIS_ORDER: ClassVar[tuple[str, ...]] = (
        "steps",
        "cfg",
        "sampler",
        "scheduler",
        "width",
        "height",
    )

    @model_validator(mode="before")
    @classmethod
    def _capture_declared_order(cls, data: Any) -> Any:
        """Remember the YAML key order.  `exclude=True` keeps the field out of
        `model_dump`, so key order can never leak into the canonical JSON or move
        `spec_hash` - only the values a spec declares are part of batch identity."""
        if isinstance(data, Mapping):
            kept = {key: value for key, value in data.items() if key != "declared_order"}
            return {**kept, "declared_order": tuple(str(key) for key in kept)}
        return data

    def axis_order(self) -> list[str]:
        """Param names in YAML file order, then any the file omitted, in `AXIS_ORDER`."""
        ordered = [name for name in self.declared_order if name in self.AXIS_ORDER]
        ordered += [name for name in self.AXIS_ORDER if name not in ordered]
        return ordered

    def axes(self) -> list[tuple[str, list[Any]]]:
        """List-valued params, in `axis_order()`."""
        out: list[tuple[str, list[Any]]] = []
        for name in self.axis_order():
            value = getattr(self, name)
            if isinstance(value, list):
                out.append((name, list(value)))
        return out

    def scalars(self) -> dict[str, Any]:
        """Params that are not axes, keyed by field name."""
        return {
            name: getattr(self, name)
            for name in self.AXIS_ORDER
            if not isinstance(getattr(self, name), list)
        }


class SeedsSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy: SeedPolicy = "incrementing"
    base: int = 0
    per_variant: int = Field(default=1, ge=1)


class RenderExtraSpec(BaseModel):
    """Optional, batch-level workflow parameters that are not `images` columns.

    These reach `WorkflowTemplate.render` through `runner.batch_render_extra`, which reads
    them back out of the `batches.spec_json` snapshot. They live here rather than on
    `ParamsSpec` deliberately: `ParamsSpec` fields are matrix *axes* (`float | list[float]`),
    and making a multiplier an axis would mean carrying it through `PlannedImage` and into
    the `images` table -- a schema migration for a knob that is constant within a batch.

    They ARE part of `spec_hash`: two otherwise-identical requests with different RescaleCFG
    strengths produce different images and must therefore be different batches.

    The `<stage>_*` fields carry the *semantic* detailer settings, one group per row of
    `comfy.detailer.DETAILER_STAGES`. `enabled` is deliberately NOT translated here into
    the graph-level `bbox_threshold`/`drop_size` guards -- `generate.detail.detail_params`
    is the single place that translation happens, so the snapshot can never hold an
    `enabled` that disagrees with its own derived threshold. `None` on every field means
    "this batch has no detail pipeline at all", which is what every pre-existing spec has.
    """

    model_config = ConfigDict(extra="forbid")

    rescale_multiplier: float | None = None
    style_prompt: str | None = None

    hand_enabled: bool | None = None
    hand_detector: str | None = None
    hand_denoise: float | None = None
    hand_guide_size: float | None = None
    hand_wildcard: str | None = None

    face_enabled: bool | None = None
    face_detector: str | None = None
    face_denoise: float | None = None
    face_guide_size: float | None = None
    face_wildcard: str | None = None


class BatchSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = 1
    name: str = Field(min_length=1)
    workflow: str = "sdxl_txt2img"
    model: str = Field(min_length=1)
    content_grade: Literal["general", "premium"] = "general"
    loras: list[LoraEntry] = Field(default_factory=list)
    prompt_template: str = Field(min_length=1)
    negative_prompt: str = ""
    variables: dict[str, list[str]] = Field(default_factory=dict)
    params: ParamsSpec = Field(default_factory=ParamsSpec)
    render_extra: RenderExtraSpec = Field(default_factory=RenderExtraSpec)
    expand: ExpandMode = "matrix"
    count: int | None = None
    seeds: SeedsSpec = Field(default_factory=SeedsSpec)
    qc: dict[str, Any] = Field(default_factory=dict)
    export: dict[str, Any] = Field(default_factory=dict)

    def axis_lengths(self) -> dict[str, int]:
        """Dotted axis name -> number of values (variables first, then list params)."""
        lengths = {f"variables.{k}": len(v) for k, v in self.variables.items()}
        lengths.update({f"params.{k}": len(v) for k, v in self.params.axes()})
        return lengths

    @model_validator(mode="after")
    def _validate_spec(self) -> BatchSpec:
        if not self.variables:
            raise ValueError("variables must declare at least one key")
        for key, values in self.variables.items():
            if not values:
                raise ValueError(f"variables.{key} must have at least one value")
        if "character" not in self.variables:
            raise ValueError("variables must include 'character' (images.character is NOT NULL)")

        referenced = {field for _, field, _, _ in Formatter().parse(self.prompt_template) if field}
        undeclared = sorted(referenced - set(self.variables))
        if undeclared:
            raise ValueError(f"prompt_template references undeclared variables: {undeclared}")

        if self.count is not None and self.count < 1:
            raise ValueError("count must be >= 1")
        if self.expand == "random" and self.count is None:
            raise ValueError("count is required when expand='random'")

        if self.expand == "zip":
            lengths = self.axis_lengths()
            multi = {name: n for name, n in lengths.items() if n != 1}
            if len(set(multi.values())) > 1:
                raise ValueError(
                    f"expand='zip' requires equal list lengths (length 1 broadcasts); got {lengths}"
                )
        return self


def parse_spec(data: Mapping[str, Any], *, source: str | None = None) -> BatchSpec:
    """Validate a spec mapping.  Every validation failure surfaces as `SpecError`."""
    try:
        return BatchSpec.model_validate(dict(data))
    except ValidationError as exc:
        where = f" in {source}" if source else ""
        details = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}"
            for err in exc.errors()
        )
        raise SpecError(f"invalid batch spec{where}: {details}") from exc


def load_spec(path: Path) -> BatchSpec:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SpecError(f"cannot read spec {path}: {exc}") from exc
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise SpecError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise SpecError(f"{path}: top-level YAML must be a mapping")
    return parse_spec(raw, source=str(path))


def canonical_json(spec: BatchSpec) -> str:
    """Canonical serialisation used for hashing and for the batches.spec_json snapshot."""
    return json.dumps(
        spec.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def spec_hash(spec: BatchSpec) -> str:
    return hashlib.sha256(canonical_json(spec).encode("utf-8")).hexdigest()
