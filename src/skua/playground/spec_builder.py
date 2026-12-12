"""Turn one Playground `/api/generate` request into a `BatchSpec`, in code — no YAML.

The generated spec always has exactly one required `variables` axis (`character`, since
`BatchSpec` requires it — spec.py's `_validate_spec`) whose single value is the user's raw
prompt text. Putting the prompt in a *variable value* rather than in the template string
means `render_prompt`'s `string.Formatter` never re-parses it for `{...}` fields, so literal
braces in the user's prompt ("a {weird} prompt") pass through untouched instead of tripping
the formatter (spec §5 / comfy/workflow.py).

`count` images come out of one `matrix` combination expanded `seeds.per_variant` times, not
from `BatchSpec.count` — with single-value axes, matrix expansion is one combination, and
`per_variant` is exactly "how many images", which is `count` renamed.

**Preset-driven.** Which checkpoint, which workflow template, which sampler/scheduler/CFG,
what RescaleCFG multiplier, and what default quality tags and negative to use are all one
`PlaygroundPreset` (see `skua.playground.presets`). Passing `preset=None` — which is what
every pre-existing caller does — falls back to `presets.legacy_preset(model, style)`, which
reproduces the old substring-matching behaviour exactly. There is one code path either way.
"""

from __future__ import annotations

import random
import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from skua.comfy.detailer import DETAILER_STAGES
from skua.comfy.workflow import load_template
from skua.config import PlaygroundConfig, PlaygroundPreset
from skua.errors import SpecError
from skua.generate.spec import BatchSpec, LoraEntry, ParamsSpec, RenderExtraSpec, SeedsSpec
from skua.playground.presets import legacy_preset

Style = Literal["photo", "anime", "none"]
Size = Literal["1024x1024", "1024x1536"]

_SEED_UPPER_BOUND = 2**31

_QC_OVERRIDE = {"sharpness": {"min_laplacian_var": 50.0}, "face": {"max_faces": 1}}


def _parse_size(size: Size) -> tuple[int, int]:
    width_str, _, height_str = size.partition("x")
    return int(width_str), int(height_str)


def new_batch_name() -> str:
    """`playground-<8 lowercase hex chars>` — short, collision-safe, greppable.

    The `playground-` prefix is also how `/api/history` finds playground batches
    (`Repo.batches(name_prefix="playground-")`), so it is load-bearing, not cosmetic.
    """
    return f"playground-{uuid.uuid4().hex[:8]}"


class PromptBlocks(BaseModel):
    """The 3-way prompt split.

    [A] `quality` — quality/aesthetic tags. Prepended to the positive prompt.
    [B] `content` — what is actually in the picture. The required half.
    [C] `style`   — artist / 화풍. Encoded separately and *appended* through
        ConditioningConcat, i.e. the A1111 `BREAK` equivalent, so it starts its own token
        chunk instead of diluting the subject.
    """

    model_config = ConfigDict(extra="forbid")

    # 8000: 실사용 프롬프트(고품질 장문 + 화가 블렌더)가 2000자를 넘겨 422로 거부되던
    # 실사고(2026-09-04) 이후 상향. ComfyUI CLIP 인코더는 장문을 77토큰 청크로 나눠
    # 처리하므로 기능상 안전하고, 이 값은 폭주 방지용 상한일 뿐이다.
    quality: str = Field(default="", max_length=8000)
    content: str = Field(default="", max_length=8000)
    style: str = Field(default="", max_length=8000)


def three_split_workflow(base: str) -> str:
    """`sdxl_vpred_txt2img` -> `sdxl_vpred_txt2img_3split`.

    Mechanical, so adding a prediction type means adding two template files and nothing
    else. The whole-directory load guard in tests/unit/test_playground_presets.py catches a
    missing pair as a unit-test failure rather than a failed generation.
    """
    return f"{base}_3split"


def detail_workflow(base: str) -> str:
    """`sdxl_vpred_txt2img_3split` -> `sdxl_vpred_txt2img_3split_detail`.

    Applied AFTER `three_split_workflow`, so the suffix order in the filename is always
    `..._3split_detail`. Same mechanical rule as `_3split`: adding a prediction type means
    adding template files and nothing else, and the whole-directory load guard in
    tests/unit/test_playground_presets.py catches a missing pair as a unit-test failure.
    """
    return f"{base}_detail"


class DetailStageRequest(BaseModel):
    """One stage's requested settings. `None` means "use this stage's table default"."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    denoise: float | None = None
    guide_size: float | None = None
    wildcard: str | None = None


class DetailRequest(BaseModel):
    """Presence of this object -- not the enabled flags -- selects the `_detail` template.

    A request with every stage disabled is the *control* leg of a detailer A/B: same hires
    pipeline, detectors structurally switched off (see comfy/detailer.py). Dropping back to
    the plain template there would compare two different pipelines.
    """

    model_config = ConfigDict(extra="forbid")

    stages: dict[str, DetailStageRequest] = Field(default_factory=dict)


def build_batch_spec(
    *,
    prompt: str,
    negative: str | None,
    style: Style,
    model: str,
    lora_strength: float,
    seed: int | None,
    count: int,
    size: Size,
    config: PlaygroundConfig,
    preset: PlaygroundPreset | None = None,
    blocks: PromptBlocks | None = None,
    detail: DetailRequest | dict[str, Any] | None = None,
    lora_name: str | None = None,
) -> BatchSpec:
    """Build the one-off `BatchSpec` for a single Playground generate request.

    `detail` accepts a raw dict as well as a `DetailRequest` -- callers below the API layer
    (tests, and any future non-HTTP caller) build one from plain data the same way pydantic
    coerces nested `BaseModel` fields from a dict at construction time.

    `lora_name` overrides `config.lora_name` for this one request -- the caller-resolved
    filename of a selected trained artist-style LoRA (skua.playground.artist_styles), which
    replaces the global default only for the request that asked for it. `None` (no
    selection) keeps the existing global-default behaviour unchanged.
    """
    if isinstance(detail, dict):
        detail = DetailRequest.model_validate(detail)
    effective = preset if preset is not None else legacy_preset(model, style)

    negative_prompt = negative if negative and negative.strip() else effective.negative
    effective_lora_name = lora_name or config.lora_name
    loras = (
        [] if lora_strength == 0 else [LoraEntry(name=effective_lora_name, strength=lora_strength)]
    )
    width, height = _parse_size(size)

    if blocks is None:
        # Legacy single-prompt path, unchanged: the trusted preset tail concatenates
        # straight into the template string.
        tail = f", {effective.quality_tags}" if effective.quality_tags else ""
        workflow = effective.workflow
        prompt_template = "{character}" + tail
        variables: dict[str, list[str]] = {"character": [prompt]}
        style_prompt: str | None = None
    else:
        content = blocks.content.strip()
        if not content:
            raise SpecError("blocks.content ([B] 내용) must not be empty")
        # [A] is user input, so it is bound as a *variable value*, never concatenated into
        # the template string -- string.Formatter would choke on a literal brace in it.
        quality = blocks.quality.strip() or effective.quality_tags.strip()
        if quality:
            prompt_template = "{quality}, {character}"
            variables = {"quality": [quality], "character": [content]}
        else:
            prompt_template = "{character}"
            variables = {"character": [content]}
        style_text = blocks.style.strip()
        style_prompt = style_text or None
        if style_prompt:
            workflow = three_split_workflow(effective.workflow)
            # Fail here, at spec-build time, rather than mid-batch inside the render/submit
            # path: a preset whose workflow has no matching `_3split` template pair is a
            # config-authoring mistake, and the 422 this becomes should name both the
            # preset and the missing template so it's fixable without digging through logs.
            try:
                load_template(workflow)
            except SpecError as exc:
                raise SpecError(
                    f"preset {effective.id!r} has no 3-split template for "
                    f"workflow {effective.workflow!r} (expected {workflow!r}): {exc}"
                ) from exc
        else:
            workflow = effective.workflow

    render_extra_fields: dict[str, object] = {
        "rescale_multiplier": effective.rescale_multiplier,
        "style_prompt": style_prompt,
    }
    if detail is not None:
        workflow = detail_workflow(workflow)
        # Fail at spec-build time with both names, exactly like the _3split path: a preset
        # whose workflow has no `_detail` pair is a config-authoring mistake and the 422
        # must be fixable without digging through logs.
        try:
            load_template(workflow)
        except SpecError as exc:
            raise SpecError(
                f"preset {effective.id!r} has no detail template for "
                f"workflow {effective.workflow!r} (expected {workflow!r}): {exc}"
            ) from exc
        for stage in DETAILER_STAGES:
            requested = detail.stages.get(stage.key, DetailStageRequest())
            render_extra_fields[f"{stage.key}_enabled"] = requested.enabled
            render_extra_fields[f"{stage.key}_detector"] = config.detail.detectors.get(stage.key)
            render_extra_fields[f"{stage.key}_denoise"] = (
                stage.default_denoise if requested.denoise is None else requested.denoise
            )
            render_extra_fields[f"{stage.key}_guide_size"] = (
                stage.default_guide_size if requested.guide_size is None else requested.guide_size
            )
            render_extra_fields[f"{stage.key}_wildcard"] = (
                stage.default_wildcard if requested.wildcard is None else requested.wildcard
            )

    seed_base = seed if seed is not None else random.randrange(_SEED_UPPER_BOUND)
    seeds = SeedsSpec(policy="incrementing", base=seed_base, per_variant=count)

    return BatchSpec(
        name=new_batch_name(),
        workflow=workflow,
        model=effective.model,
        content_grade="general",
        loras=loras,
        prompt_template=prompt_template,
        negative_prompt=negative_prompt,
        variables=variables,
        params=ParamsSpec(
            steps=effective.steps,
            cfg=effective.cfg,
            sampler=effective.sampler,
            scheduler=effective.scheduler,
            width=width,
            height=height,
        ),
        render_extra=RenderExtraSpec.model_validate(render_extra_fields),
        expand="matrix",
        seeds=seeds,
        qc=_QC_OVERRIDE,
    )
