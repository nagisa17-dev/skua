"""Single-image preview adapter for `pipeline comfy render-workflow`.

M1 shipped a private expander here because `generate/` did not exist yet.  It does now,
so this module holds no expansion logic: `--index N` is exactly `expand(spec)[N]`
(seq `N + 1`), which is the same image the batch runner would generate for that seq.
One expander, one ordering, one seed policy - a preview that disagreed with the batch
would be worse than no preview.
"""

from __future__ import annotations

from pathlib import Path

from skua.comfy.workflow import LoraSpec, RenderParams
from skua.errors import SpecError
from skua.generate.detail import detail_params
from skua.generate.matrix import expand
from skua.generate.spec import load_spec


def load_preview_params(
    spec_path: Path,
    index: int,
    *,
    default_filename_prefix: str = "preview",
) -> RenderParams:
    """Build the RenderParams for one expansion index of a batch spec.

    Signature unchanged from M1.  `SpecError` still covers every failure mode: unreadable
    file, invalid YAML, spec validation, and an out-of-range index (negative indices are
    rejected rather than wrapping to the end of the list).
    """
    spec = load_spec(Path(spec_path))
    planned = expand(spec)
    if index < 0 or index >= len(planned):
        raise SpecError(f"index {index} out of range (spec expands to {len(planned)} images)")

    item = planned[index]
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
        filename_prefix=f"{default_filename_prefix}/{index:04d}",
        loras=[LoraSpec(name=lora.name, strength=lora.strength) for lora in spec.loras],
        rescale_multiplier=spec.render_extra.rescale_multiplier,
        style_prompt=spec.render_extra.style_prompt,
        detail=detail_params(spec.render_extra),
    )
