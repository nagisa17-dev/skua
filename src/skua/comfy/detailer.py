"""The detailer stage table — one row per detail stage, everything else derives from it.

The workflow graph is a file and cannot be built dynamically (MASTER_PLAN 설계 원칙 1), so
"a common/array structure for detailer stages" has to live *beside* the graph rather than
inside it. This table is that structure: binding key names, the `/api/config` payload the
UI renders its controls from, the boot preflight's enum check and `RenderExtraSpec`'s
field set are all derived from these rows. Adding a third stage means one row here, three
nodes in each `_detail` template, and six binding lines in each sidecar — no new code path.

Turning a single stage off does NOT need another template. `bbox_threshold = 1.0` can never
be satisfied: a YOLO confidence is a sigmoid output, strictly inside (0, 1), so the
comparison is false whether the detector uses `>` or `>=`. That makes an empty SEGS a
*structural* certainty rather than a probabilistic one (0.99 would be a bet, not a
guarantee), and `DetailerForEach` with empty SEGS returns its input image untouched.
`drop_size` is a second, independent guard for Impact versions whose size comparison runs
the other way: no crop in a 1536x2304 render is 16384px on a side.
"""

from __future__ import annotations

from dataclasses import dataclass

# ComfyUI node contract, not a model filename — these are class/input names from the
# running server's /object_info, so they belong in code (설계 원칙 5 is about *model files*).
DETECTOR_NODE_CLASS = "UltralyticsDetectorProvider"
DETECTOR_ENUM_INPUT = "model_name"


@dataclass(frozen=True, slots=True)
class DetailerStage:
    """One detail stage's identity and its UI-facing defaults."""

    key: str  # binding-key prefix and RenderExtraSpec field prefix
    label: str  # Korean, shown in the UI
    default_denoise: float
    default_guide_size: float
    default_wildcard: str
    tooltip: str  # Korean, explains what going too low/high does


@dataclass(frozen=True, slots=True)
class DetailerStageParams:
    """One stage's fully-resolved render values, flattened into `<key>_<field>` bindings."""

    detector: str
    denoise: float
    guide_size: float
    wildcard: str
    bbox_threshold: float
    drop_size: int


DETAILER_STAGES: tuple[DetailerStage, ...] = (
    DetailerStage(
        key="hand",
        label="손",
        default_denoise=0.5,
        default_guide_size=512.0,
        default_wildcard="1girl, hand, detailed fingers, five fingers",
        tooltip="0.4 미만: 깨진 형태 잔존 / 0.6 초과: 팔 연결 어긋남",
    ),
    DetailerStage(
        key="face",
        label="얼굴",
        default_denoise=0.4,
        default_guide_size=512.0,
        default_wildcard="",
        tooltip="0.4 미만: 원래 얼굴 그대로 / 0.6 초과: 다른 사람 얼굴로 바뀜",
    ),
)

DETAILER_STAGE_KEYS: tuple[str, ...] = tuple(stage.key for stage in DETAILER_STAGES)

# The per-stage fields that become `<key>_<field>` template bindings. Order is the order
# they are written into the graph; it has no semantic weight but keeps diffs stable.
DETAILER_PARAM_FIELDS: tuple[str, ...] = (
    "detector",
    "denoise",
    "guide_size",
    "wildcard",
    "bbox_threshold",
    "drop_size",
)

DETAILER_BINDING_KEYS: frozenset[str] = frozenset(
    f"{key}_{field}" for key in DETAILER_STAGE_KEYS for field in DETAILER_PARAM_FIELDS
)

# The user-facing (spec-level) fields, i.e. what RenderExtraSpec carries and what the
# history sidecar shows. `bbox_threshold`/`drop_size` are NOT here: they are derived from
# `enabled` by generate/detail.py, so the snapshot can never disagree with itself.
DETAILER_SPEC_FIELDS: tuple[str, ...] = (
    "enabled",
    "detector",
    "denoise",
    "guide_size",
    "wildcard",
)

GUIDE_SIZE_OPTIONS: tuple[float, ...] = (384.0, 512.0, 768.0)
DENOISE_MIN = 0.35
DENOISE_MAX = 0.65
DENOISE_STEP = 0.05

ON_BBOX_THRESHOLD = 0.5
ON_DROP_SIZE = 10
OFF_BBOX_THRESHOLD = 1.0
OFF_DROP_SIZE = 16384


def stage_by_key(key: str) -> DetailerStage:
    for stage in DETAILER_STAGES:
        if stage.key == key:
            return stage
    raise KeyError(key)
