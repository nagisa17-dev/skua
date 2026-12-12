"""Workflow templating.

The API-format JSON stays byte-for-byte re-exportable; all parameterisation happens
through the sidecar `.bind.yaml`, so `seed` stays an int and `cfg` stays a float
(string substitution into the JSON would destroy both).
"""

from __future__ import annotations

import copy
import json
import string
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from skua.comfy.detailer import DETAILER_BINDING_KEYS, DETAILER_PARAM_FIELDS, DetailerStageParams
from skua.errors import SpecError

TEMPLATES_DIR = Path(__file__).parent / "templates"

_REQUIRED_BINDINGS = frozenset(
    {
        "prompt",
        "negative_prompt",
        "seed",
        "steps",
        "cfg",
        "sampler",
        "scheduler",
        "width",
        "height",
        "model",
        "filename_prefix",
    }
)

# Bindings a template MAY declare. A template that does not declare one simply does not
# have the corresponding node (sdxl_txt2img has no RescaleCFG and no ConditioningConcat),
# and `render` skips it — the alternative, forcing every template to grow every node, is
# what turns a declarative graph library into a graph *builder*.
#
# The detailer keys are derived from `comfy.detailer.DETAILER_STAGES` rather than listed
# by hand: the stage table is the single place a new detail stage is declared.
_OPTIONAL_BINDINGS = frozenset({"rescale_multiplier", "style_prompt"}) | DETAILER_BINDING_KEYS

_KNOWN_BINDINGS = _REQUIRED_BINDINGS | _OPTIONAL_BINDINGS

# Keys whose value may legitimately be None, meaning "leave whatever the template JSON
# already has". `scheduler` has always behaved this way; the optional keys inherit it,
# because a preset that sets no multiplier wants the graph's own default, not a crash.
_NONE_KEEPS_TEMPLATE_DEFAULT = frozenset({"scheduler"}) | _OPTIONAL_BINDINGS

# Top-level sections a `.bind.yaml` sidecar may declare. A typo'd section name (e.g.
# `mirorrs:`) must not load silently as an empty, unused section -- that would leave the
# mirror table quietly empty with no error at all, the same "burn" the unknown-bindings
# check below already guards against.
_KNOWN_SIDECAR_SECTIONS = frozenset({"bindings", "lora_slots", "mirrors"})


@dataclass(frozen=True, slots=True)
class LoraSpec:
    name: str
    strength: float


@dataclass(frozen=True)
class RenderParams:
    """Everything the template needs for one image.

    The two trailing fields are *optional* template parameters: only templates that
    declare the matching binding consume them, and `None` means "keep the template's own
    default". They carry preset-level decisions (RescaleCFG strength, the concatenated
    artist/style conditioning block) that are not columns on `images`; the runner reads
    them from the batch's `spec_json` snapshot — see `runner.batch_render_extra`.
    """

    prompt: str
    negative_prompt: str
    seed: int
    steps: int
    cfg: float
    sampler: str
    scheduler: str | None
    width: int
    height: int
    model: str
    filename_prefix: str
    loras: list[LoraSpec] = field(default_factory=list)
    rescale_multiplier: float | None = None
    style_prompt: str | None = None
    # stage key ("hand"/"face") -> that stage's resolved values. Flattened into
    # `<key>_<field>` binding keys by `render`, so a template that declares none of them
    # (every non-`_detail` template) simply ignores this. An empty dict is "no detail
    # pipeline", which is what every pre-existing caller passes.
    detail: dict[str, DetailerStageParams] = field(default_factory=dict)


def canonical_json(graph: Mapping[str, Any]) -> str:
    """Stable serialisation used by golden files and by `comfy render-workflow`."""
    return json.dumps(graph, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


@dataclass(frozen=True, slots=True)
class WorkflowTemplate:
    name: str
    graph: dict[str, Any]
    bindings: dict[str, list[str]]
    lora_slots: list[dict[str, list[str]]]
    # Additional paths that receive the SAME value as their like-named binding. `cfg`,
    # `sampler`, `scheduler`, `seed` and `steps` are single logical parameters that land on
    # several nodes once a graph has more than one sampler (base + hires + one KSampler
    # inside each DetailerForEach). Mirroring them keeps every sampler in the graph on the
    # preset's own settings; pinning them as JSON literals instead is precisely the
    # "v-pred checkpoint driven at eps CFG" burn recorded in CLAUDE.md.
    mirrors: dict[str, list[list[str]]] = field(default_factory=dict)

    def render(self, params: RenderParams) -> dict[str, Any]:
        """Deep-copy the graph and write every bound parameter into it."""
        graph = copy.deepcopy(self.graph)
        # Ordering invariant: if two keys below share one primary binding path, any
        # non-None writer for that path must be listed *before* a None "keep template
        # default" key sharing it -- a None key's mirrors re-read the primary path's
        # current graph value, so they only see a co-located write if it already ran.
        values: dict[str, Any] = {
            "prompt": params.prompt,
            "negative_prompt": params.negative_prompt,
            "seed": params.seed,
            "steps": params.steps,
            "cfg": params.cfg,
            "sampler": params.sampler,
            "scheduler": params.scheduler,
            "width": params.width,
            "height": params.height,
            "model": params.model,
            "filename_prefix": params.filename_prefix,
            "rescale_multiplier": params.rescale_multiplier,
            "style_prompt": params.style_prompt,
        }
        for stage_key, stage in params.detail.items():
            for field_name in DETAILER_PARAM_FIELDS:
                values[f"{stage_key}_{field_name}"] = getattr(stage, field_name)
        for key, value in values.items():
            path = self.bindings.get(key)
            if path is None:
                continue
            if value is None:
                # `scheduler` and the optional keys mean "leave the template's own default
                # in place" when None. Any other field being None is a caller bug, not a
                # valid render request. The primary write is skipped, but a mirror still
                # needs to end up in sync with whatever the primary path actually holds --
                # which may have been written already by a *different* key sharing that same
                # path. (Hypothetically: if two binding keys ever collapsed onto one shared
                # path -- e.g. a template where `sampler` and `scheduler` both wrote the same
                # `sampler_name` field -- the second key's write would need to see the
                # first's.) Reading the graph's current value instead of skipping the mirror
                # outright is what keeps it from silently diverging back to the template's
                # original literal.
                if key in _NONE_KEEPS_TEMPLATE_DEFAULT:
                    mirrors = self.mirrors.get(key, ())
                    if mirrors:
                        current = _get_path(graph, path, f"{self.name}.{key}")
                        for index, mirror in enumerate(mirrors):
                            _set_path(graph, mirror, current, f"{self.name}.{key}.mirror[{index}]")
                    continue
                raise SpecError(f"{self.name}.{key}: value is required, got None")
            _set_path(graph, path, value, f"{self.name}.{key}")
            for index, mirror in enumerate(self.mirrors.get(key, ())):
                _set_path(graph, mirror, value, f"{self.name}.{key}.mirror[{index}]")

        if len(params.loras) > len(self.lora_slots):
            raise SpecError(
                f"{self.name}: {len(params.loras)} loras requested but the template has"
                f" {len(self.lora_slots)} slot(s)"
            )
        for index, slot in enumerate(self.lora_slots):
            if index < len(params.loras):
                lora = params.loras[index]
                _set_path(graph, slot["name"], lora.name, f"{self.name}.lora[{index}].name")
                strength: Any = float(lora.strength)
            else:
                # Unused slots stay wired but neutral; the template keeps a real installed
                # lora_name so ComfyUI can still load the node.
                strength = 0.0
            _set_path(
                graph, slot["strength_model"], strength, f"{self.name}.lora[{index}].strength"
            )
            _set_path(graph, slot["strength_clip"], strength, f"{self.name}.lora[{index}].strength")
        return graph


def _set_path(graph: dict[str, Any], path: list[str], value: Any, label: str) -> None:
    cursor: Any = graph
    for part in path[:-1]:
        if not isinstance(cursor, dict) or part not in cursor:
            raise SpecError(f"binding {label}: path element {part!r} not found in graph")
        cursor = cursor[part]
    leaf = path[-1]
    if not isinstance(cursor, dict) or leaf not in cursor:
        raise SpecError(f"binding {label}: path element {leaf!r} not found in graph")
    cursor[leaf] = _coerce_like(cursor[leaf], value, label)


def _get_path(graph: dict[str, Any], path: list[str], label: str) -> Any:
    cursor: Any = graph
    for part in path:
        if not isinstance(cursor, dict) or part not in cursor:
            raise SpecError(f"binding {label}: path element {part!r} not found in graph")
        cursor = cursor[part]
    return cursor


def _coerce_like(existing: Any, value: Any, label: str) -> Any:
    """Keep the JSON scalar type the template declares. int -> float is the only widening."""
    if isinstance(existing, bool) or isinstance(value, bool):
        if isinstance(existing, bool) and isinstance(value, bool):
            return value
        raise SpecError(f"binding {label}: expected {type(existing).__name__}, got bool")
    if isinstance(existing, float):
        if isinstance(value, int | float):
            return float(value)
        raise SpecError(f"binding {label}: expected float, got {type(value).__name__}")
    if isinstance(existing, int):
        if isinstance(value, int):
            return value
        raise SpecError(f"binding {label}: expected int, got {type(value).__name__}")
    if isinstance(existing, str):
        if isinstance(value, str):
            return value
        raise SpecError(f"binding {label}: expected str, got {type(value).__name__}")
    raise SpecError(f"binding {label}: unsupported template slot type {type(existing).__name__}")


def load_template(name: str, templates_dir: Path | None = None) -> WorkflowTemplate:
    """Load `<name>.json` plus its `<name>.bind.yaml` sidecar."""
    directory = templates_dir or TEMPLATES_DIR
    graph_path = directory / f"{name}.json"
    bind_path = directory / f"{name}.bind.yaml"
    if not graph_path.is_file():
        raise SpecError(f"workflow template not found: {graph_path}")
    if not bind_path.is_file():
        raise SpecError(f"workflow binding not found: {bind_path}")
    try:
        graph = json.loads(graph_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SpecError(f"{graph_path}: invalid JSON: {exc}") from exc
    if not isinstance(graph, dict):
        raise SpecError(f"{graph_path}: API-format workflow must be a JSON object")
    try:
        sidecar = yaml.safe_load(bind_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise SpecError(f"{bind_path}: invalid YAML: {exc}") from exc
    if not isinstance(sidecar, dict):
        raise SpecError(
            f"{bind_path}: binding sidecar must be a mapping, got {type(sidecar).__name__}"
        )
    unknown_sections = set(sidecar) - _KNOWN_SIDECAR_SECTIONS
    if unknown_sections:
        raise SpecError(f"{bind_path}: unknown sidecar sections {sorted(unknown_sections)}")
    bindings_raw = sidecar.get("bindings") or {}
    if not isinstance(bindings_raw, dict):
        raise SpecError(f"{bind_path}: `bindings` must be a mapping")
    missing = _REQUIRED_BINDINGS - set(bindings_raw)
    if missing:
        raise SpecError(f"{bind_path}: missing bindings {sorted(missing)}")
    unknown = set(bindings_raw) - _KNOWN_BINDINGS
    if unknown:
        raise SpecError(f"{bind_path}: unknown bindings {sorted(unknown)}")
    bindings: dict[str, list[str]] = {}
    for key, path in bindings_raw.items():
        bindings[key] = _binding_path(bind_path, f"bindings.{key}", path)
    slots_raw = sidecar.get("lora_slots") or []
    if not isinstance(slots_raw, list):
        raise SpecError(f"{bind_path}: `lora_slots` must be a list")
    lora_slots: list[dict[str, list[str]]] = []
    for index, slot in enumerate(slots_raw):
        if not isinstance(slot, dict) or not {
            "name",
            "strength_model",
            "strength_clip",
        } <= set(slot):
            raise SpecError(
                f"{bind_path}: lora_slots[{index}] needs name/strength_model/strength_clip"
            )
        lora_slots.append(
            {key: _binding_path(bind_path, f"lora_slots[{index}].{key}", slot[key]) for key in slot}
        )
    mirrors_raw = sidecar.get("mirrors") or {}
    if not isinstance(mirrors_raw, dict):
        raise SpecError(f"{bind_path}: `mirrors` must be a mapping")
    # A mirror without a primary binding would silently write a value nothing else sets;
    # requiring the primary keeps "one logical parameter" literally true.
    orphans = set(mirrors_raw) - set(bindings)
    if orphans:
        raise SpecError(f"{bind_path}: mirrors {sorted(orphans)} have no matching binding")
    mirrors: dict[str, list[list[str]]] = {}
    for key, paths in mirrors_raw.items():
        if not isinstance(paths, list) or not paths or not all(isinstance(p, list) for p in paths):
            raise SpecError(f"{bind_path}: mirrors.{key} must be a non-empty list of paths")
        mirrors[key] = [
            _binding_path(bind_path, f"mirrors.{key}[{index}]", path)
            for index, path in enumerate(paths)
        ]
    return WorkflowTemplate(
        name=name, graph=graph, bindings=bindings, lora_slots=lora_slots, mirrors=mirrors
    )


def _binding_path(bind_path: Path, label: str, path: Any) -> list[str]:
    """A binding path must be a list of at least two elements (a leaf needs a container)."""
    if not isinstance(path, list) or len(path) < 2:
        raise SpecError(f"{bind_path}: {label} must be a list of at least 2 elements, got {path!r}")
    return [str(part) for part in path]


def render_prompt(template: str, variables: Mapping[str, str]) -> str:
    """Substitute `{name}` fields with `string.Formatter` (no Jinja, no silent blanks)."""
    formatter = string.Formatter()
    required: set[str] = set()
    try:
        parsed = list(formatter.parse(template))
    except ValueError as exc:
        raise SpecError(f"malformed prompt template: {exc}") from exc
    for _literal, field_name, _spec, _conv in parsed:
        if field_name is None:
            continue
        if field_name == "" or field_name.isdigit():
            raise SpecError("prompt template must use named fields, not positional ones")
        required.add(field_name.split(".")[0].split("[")[0])
    missing = sorted(required - set(variables))
    if missing:
        raise SpecError(f"prompt template is missing variables: {missing}")
    try:
        return formatter.vformat(template, (), dict(variables))
    except (AttributeError, ValueError, IndexError, KeyError) as exc:
        raise SpecError(f"invalid prompt template {template!r}: {exc}") from exc
