"""`RenderExtraSpec` -> per-stage render values. The one place `enabled` becomes a graph.

`runner` and `preview` both need this translation and must produce identical graphs (a
preview that disagreed with the batch would be worse than no preview -- see
`comfy/preview.py`), so it lives in exactly one function rather than in both call sites.

Keeping the derived guards out of `RenderExtraSpec` itself matters: if the snapshot stored
both `hand_enabled` and `hand_bbox_threshold`, a hand-edited spec could set them in
contradiction and nothing would catch it. Here, `enabled` is the only truth and the guards
are computed from it every time.
"""

from __future__ import annotations

from skua.comfy.detailer import (
    DETAILER_STAGES,
    OFF_BBOX_THRESHOLD,
    OFF_DROP_SIZE,
    ON_BBOX_THRESHOLD,
    ON_DROP_SIZE,
    DetailerStageParams,
)
from skua.generate.spec import RenderExtraSpec


def detail_params(extra: RenderExtraSpec) -> dict[str, DetailerStageParams]:
    """Resolve every declared detail stage. Absent stages are simply not in the result.

    A stage counts as declared when `<key>_enabled` is not None (the request opted into the
    detail pipeline) AND `<key>_detector` names a file (the config knows what to load).
    Missing per-stage values fall back to that stage's table default; the checks are
    `is None`, never truthiness, because `""` is a real wildcard and `0.0` would be a real
    denoise.
    """
    resolved: dict[str, DetailerStageParams] = {}
    for stage in DETAILER_STAGES:
        enabled = getattr(extra, f"{stage.key}_enabled")
        detector = getattr(extra, f"{stage.key}_detector")
        if enabled is None or not detector:
            continue
        denoise = getattr(extra, f"{stage.key}_denoise")
        guide_size = getattr(extra, f"{stage.key}_guide_size")
        wildcard = getattr(extra, f"{stage.key}_wildcard")
        resolved[stage.key] = DetailerStageParams(
            detector=detector,
            denoise=stage.default_denoise if denoise is None else denoise,
            guide_size=stage.default_guide_size if guide_size is None else guide_size,
            wildcard=stage.default_wildcard if wildcard is None else wildcard,
            bbox_threshold=ON_BBOX_THRESHOLD if enabled else OFF_BBOX_THRESHOLD,
            drop_size=ON_DROP_SIZE if enabled else OFF_DROP_SIZE,
        )
    return resolved
