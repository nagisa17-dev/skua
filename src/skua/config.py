"""Configuration tree and the layered loader.

Priority (low -> high): code defaults, ~/.config/skua/config.toml, ./skua.toml,
--config <file>, SKUA__* environment, CLI overrides.

The layering is done explicitly here rather than through pydantic-settings' source
stack: we need deterministic ordering across a *dynamic* file list and we need to
report provenance for `config show --effective`.
"""

from __future__ import annotations

import json
import os
import tomllib
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from skua.errors import ConfigError

ENV_PREFIX = "SKUA__"
PROJECT_CONFIG_NAME = "skua.toml"
USER_CONFIG_PATH = Path.home() / ".config" / "skua" / "config.toml"

_MODEL_CONFIG = ConfigDict(extra="forbid", frozen=True)


class _Section(BaseModel):
    model_config = _MODEL_CONFIG


class PathsConfig(_Section):
    data_root: Path = Path("./data")
    db_path: Path = Path("./data/skua.db")


class ComfyConfig(_Section):
    base_url: str = "http://127.0.0.1:8188"
    submit_timeout_s: float = 15.0
    job_timeout_s: float = 600.0
    stall_timeout_s: float = 120.0
    poll_interval_s: float = 2.0
    retries: int = 3


class GenerateConfig(_Section):
    default_workflow: str = "sdxl_txt2img"
    max_attempts: int = 2


class _CheckConfig(_Section):
    enabled: bool = True
    blocking: bool = True


class ResolutionCheckConfig(_CheckConfig):
    min_width: int = 1024
    min_height: int = 1024
    aspect_tolerance: float = 0.02


class FilesizeCheckConfig(_CheckConfig):
    min_bytes: int = 81920
    max_bytes: int = 26214400


class SharpnessCheckConfig(_CheckConfig):
    min_laplacian_var: float = 100.0
    normalize_long_edge: int = 1024


class FaceCheckConfig(_CheckConfig):
    # On by default: the detector (OpenCV's YuNet, `cv2.FaceDetectorYN`) is pure CPU
    # ONNX inference, unlike the earlier MediaPipe backend it replaced, so there is no
    # native-process-abort risk to gate behind an opt-in selftest anymore. See README
    # "The face check" and `uv run python -m skua.qc.face_worker --selftest` for a
    # quick sanity check that the model resolves and the detector runs.
    enabled: bool = True
    min_confidence: float = 0.6
    min_faces: int = 1
    max_faces: int = 2
    min_face_area_ratio: float = 0.01
    max_face_area_ratio: float = 0.60
    # Empty = resolve from the on-disk cache, downloading once if that's also empty.
    model_path: str = ""


class PhashCheckConfig(_CheckConfig):
    max_similarity: float = 0.90
    scope: str = "batch+published_same_character"


class OcrCheckConfig(_CheckConfig):
    enabled: bool = False
    blocking: bool = False
    min_confidence: float = 0.5
    border_ratio: float = 0.15
    min_area_ratio: float = 0.005


class QCConfig(_Section):
    order: list[str] = ["resolution", "filesize", "sharpness", "face", "phash", "ocr"]
    short_circuit: bool = True
    workers: int = 4
    resolution: ResolutionCheckConfig = ResolutionCheckConfig()
    filesize: FilesizeCheckConfig = FilesizeCheckConfig()
    sharpness: SharpnessCheckConfig = SharpnessCheckConfig()
    face: FaceCheckConfig = FaceCheckConfig()
    phash: PhashCheckConfig = PhashCheckConfig()
    ocr: OcrCheckConfig = OcrCheckConfig()

    def merged_with(self, spec_qc_override: Mapping[str, Any]) -> QCConfig:
        """Deep-merge a batch spec's `qc:` block over this config, returning a new one."""
        merged = deep_merge(self.model_dump(mode="python"), dict(spec_qc_override))
        try:
            return QCConfig.model_validate(merged)
        except ValidationError as exc:
            raise ConfigError(f"invalid qc override: {_format_errors(exc)}") from exc


class ReviewConfig(_Section):
    host: str = "127.0.0.1"
    port: int = 8765
    page_size: int = 60
    default_score: int = 4
    thumb_size: int = 512


class PlaygroundPreset(_Section):
    """One checkpoint plus every setting that checkpoint wants, as a single unit.

    Switching models in the Playground applies the *whole* set at once. That atomicity is
    the point: a v-prediction checkpoint driven with eps-shaped settings (cfg 6, no
    ModelSamplingDiscrete) does not degrade gracefully, it produces burnt, over-saturated
    garbage, and "I changed the model but forgot the CFG" is the easiest mistake to make
    in this UI.
    """

    id: str = Field(min_length=1)
    label: str = Field(min_length=1)  # shown in the UI; Korean
    model: str = Field(min_length=1)  # checkpoint filename, never hardcoded in src/
    workflow: str = Field(default="sdxl_txt2img", min_length=1)
    prediction: Literal["eps", "v"] = "eps"
    steps: int = Field(default=28, ge=1)
    cfg: float = Field(default=6.0, gt=0.0, le=30.0)
    sampler: str = Field(default="dpmpp_2m", min_length=1)
    scheduler: str = Field(default="karras", min_length=1)
    # None = leave the workflow template's own RescaleCFG default alone (and eps templates
    # have no RescaleCFG node at all, so the binding is simply absent there).
    rescale_multiplier: float | None = Field(default=None, ge=0.0, le=1.0)
    quality_tags: str = ""  # default [A] block for this checkpoint
    negative: str = ""  # default negative for this checkpoint


class PlaygroundDetailConfig(_Section):
    """Which detector file each detail stage loads.

    Model filenames belong in skua.toml, never in src/. They are
    also what the boot preflight compares against the running server's
    UltralyticsDetectorProvider enum, so a machine with different files gets a warning that
    names the file *it* was configured to want.

    Keys are `comfy.detailer.DETAILER_STAGES` keys; an unknown key is a config typo and is
    rejected rather than silently ignored.
    """

    detectors: dict[str, str] = {
        "hand": "bbox/hand_yolov8s.pt",
        "face": "bbox/face_yolov8m.pt",
    }

    @model_validator(mode="after")
    def _stage_keys_are_known(self) -> PlaygroundDetailConfig:
        from skua.comfy.detailer import DETAILER_STAGE_KEYS

        unknown = sorted(set(self.detectors) - set(DETAILER_STAGE_KEYS))
        if unknown:
            raise ValueError(
                f"playground.detail.detectors has unknown stage(s) {unknown};"
                f" known stages are {list(DETAILER_STAGE_KEYS)}"
            )
        missing = sorted(set(DETAILER_STAGE_KEYS) - set(self.detectors))
        if missing:
            raise ValueError(
                f"playground.detail.detectors is missing stage(s) {missing}; a stage with no"
                f" configured detector is silently dropped instead of writing OFF bindings,"
                f" which leaves the template's hardcoded ARMED SEGS defaults live -- add"
                f" detector file(s) for {missing}"
            )
        return self


class PlaygroundConfig(_Section):
    host: str = "127.0.0.1"
    port: int = 8899
    # First entry is the default model a request gets when it doesn't name one.
    models: list[str] = [
        "sd_xl_base_1.0.safetensors",
        "animagine-xl-4.0.safetensors",
        "NoobAI-XL-v1.1.safetensors",
    ]
    lora_name: str = "char01_lora.safetensors"
    # Empty = derive one fallback preset per `models` entry (skua.playground.presets),
    # which reproduces the pre-preset behaviour exactly.
    presets: list[PlaygroundPreset] = []
    detail: PlaygroundDetailConfig = PlaygroundDetailConfig()

    @model_validator(mode="after")
    def _presets_are_coherent(self) -> PlaygroundConfig:
        seen: set[str] = set()
        for preset in self.presets:
            if preset.id in seen:
                raise ValueError(f"duplicate playground preset id {preset.id!r}")
            seen.add(preset.id)
            # "vpred" appearing in the workflow *filename* is a naming convention, not
            # something this validator loads the template JSON to confirm -- but every
            # shipped template follows it (sdxl_txt2img vs sdxl_vpred_txt2img), and it is
            # the only signal available here without introspecting the graph on disk.
            is_vpred_workflow = "vpred" in preset.workflow
            if preset.prediction == "v" and not is_vpred_workflow:
                raise ValueError(
                    f"preset {preset.id!r}: prediction='v' requires a v-prediction workflow"
                    f" template (got workflow={preset.workflow!r}); running a v-pred"
                    " checkpoint through the eps graph produces burnt output"
                )
            # The symmetric mistake burns just as badly: an eps checkpoint pushed through
            # ModelSamplingDiscrete(v_prediction) + RescaleCFG is wrong in the other
            # direction, not merely "unnecessary".
            if preset.prediction == "eps" and is_vpred_workflow:
                raise ValueError(
                    f"preset {preset.id!r}: prediction='eps' cannot use a v-prediction"
                    f" workflow template (got workflow={preset.workflow!r}); running an eps"
                    " checkpoint through the v-pred graph produces burnt output too"
                )
            if preset.model not in self.models:
                raise ValueError(
                    f"preset {preset.id!r}: model {preset.model!r} is not in"
                    f" playground.models {self.models!r}"
                )
        return self


class ExportConfig(_Section):
    format: str = "webp"
    quality: int = 92
    max_edge: int = 0
    embed_metadata: bool = True
    strip_prompt_when_grade_above: str = "general"


class TrainConfig(_Section):
    """LoRA training (spec §4). The first block is spec §4 verbatim; the rest are the
    values Tasks 3-5 need that spec §4 left implicit (base model, MPS precision, CLIP
    model, eval thresholds) - all pinned in the plan's DECISION table rather than
    rediscovered at runtime."""

    # --- spec §4 ---------------------------------------------------------------
    # empty = newest exported/published char01, auto-selected; the one string field
    # that is legitimately allowed to be empty, so it is exempt from the nonempty-string
    # constraint the rest of the string fields below carry.
    reference_image: str = ""
    identity_min: float = Field(default=0.60, ge=0.0, le=1.0)
    dataset_count: int = Field(default=110, ge=1)
    near_dup_max: float = Field(default=0.92, ge=0.0, le=1.0)
    rank: int = Field(default=16, ge=1)
    # gt=0 (a non-positive LR trains nothing or diverges outright); le=1e-2 (this
    # script's own SDXL LoRA range never sanely goes this high - 1e-2 is 100x the
    # 1e-4 default - so a value above it is almost certainly a units mistake, e.g.
    # pasting a percentage instead of a rate).
    learning_rate: float = Field(default=1e-4, gt=0, le=1e-2)
    max_train_steps: int = Field(default=1800, ge=1)
    checkpoint_every: int = Field(default=300, ge=1)
    lora_output_name: str = Field(default="char01_lora.safetensors", min_length=1)
    comfy_loras_dir: Path = Path("./data/loras")

    # --- training wrapper ------------------------------------------------------
    base_model: str = Field(default="stabilityai/stable-diffusion-xl-base-1.0", min_length=1)
    instance_prompt: str = Field(default="char01, 1girl, long black hair, blue eyes", min_length=1)
    resolution: int = 1024
    train_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    lr_scheduler: str = Field(default="cosine", min_length=1)
    lr_warmup_steps: int = 0
    # Off by default: training the text encoder too (not just the UNet LoRA) is a
    # style-fidelity knob for datasets/checkpoints that need it, at the cost of extra
    # memory and a script-mandated float32 text encoder (see the pinned script's own
    # --train_text_encoder help text). `pipeline lora train --train-text-encoder`
    # overrides this per-run; see trainer.py's build_command and RunManifest.
    train_text_encoder: bool = False
    seed: int = 424242
    # "no" (fp32) is the MPS-safe choice: bf16 hard-raises on MPS and fp16 disables
    # accelerate's native AMP there, leaving fp16 weights with no autocast/GradScaler.
    mixed_precision: Literal["no", "fp16"] = "no"
    oom_fallback_rank: int = Field(default=8, ge=1)  # spec §2: one rank-8 retry after an OOM
    # PYTORCH_MPS_HIGH_WATERMARK_RATIO: never 0.0 (see trainer.py's module docstring,
    # "MPS" section, for the tradeoff). 0.9 keeps most of the allocator's hard-cap
    # protection - a real OOM still raises a clean, catchable error for run_training's
    # rank-8 fallback - while giving normal step-to-step variance enough headroom that
    # it doesn't false-positive into an unnecessary retry. Floored at 0.1 (not just
    # "> 0.0"): PyTorch clamps this ratio internally and values close to 0 give the
    # allocator so little headroom that ordinary variance starts false-positiving into
    # OOM anyway, defeating the point of having a ratio at all.
    mps_high_watermark_ratio: float = Field(default=0.9, ge=0.1, le=1.0)

    # --- curation / evaluation -------------------------------------------------
    clip_model: str = Field(default="openai/clip-vit-base-patch32", min_length=1)
    face_crop_margin: float = 0.35
    identity_pass: float = Field(default=0.70, ge=0.0, le=1.0)  # spec §3, original doc §7.4
    eval_strengths: list[float] = [0.7, 0.8, 0.9]

    @model_validator(mode="after")
    def _oom_fallback_rank_within_rank(self) -> TrainConfig:
        """A fallback that trains at a HIGHER rank than the primary attempt makes no
        sense (spec §2 is a rank-8 *retry*, i.e. a step down) and would defeat the
        point of falling back at all - it would OOM at least as readily as the rank it
        is supposed to rescue."""
        if self.oom_fallback_rank > self.rank:
            raise ValueError(
                f"oom_fallback_rank ({self.oom_fallback_rank}) must be <= rank ({self.rank})"
            )
        return self


class LoggingConfig(_Section):
    # `populate_by_name` so this validates from either the field name or the alias;
    # the alias is what keeps the `skua.toml` key spec-mandated `json` while the
    # Python attribute is `json_logs` - a field literally named `json` shadows
    # `BaseModel.json()` and pydantic warns about that on every import.
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    level: str = "INFO"
    json_logs: bool = Field(default=False, alias="json")
    file: Path | None = Path("./data/logs/skua.log")


class Config(BaseSettings):
    """Root config. Build it with `load_config()`, never `Config()`."""

    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX,
        env_nested_delimiter="__",
        extra="forbid",
        frozen=True,
    )

    paths: PathsConfig = PathsConfig()
    comfy: ComfyConfig = ComfyConfig()
    generate: GenerateConfig = GenerateConfig()
    qc: QCConfig = QCConfig()
    review: ReviewConfig = ReviewConfig()
    playground: PlaygroundConfig = PlaygroundConfig()
    export: ExportConfig = ExportConfig()
    train: TrainConfig = TrainConfig()
    logging: LoggingConfig = LoggingConfig()


def deep_merge(base: dict[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    """Recursive dict merge; overlay wins. Non-dict values replace wholesale."""
    out = dict(base)
    for key, value in overlay.items():
        current = out.get(key)
        if isinstance(current, dict) and isinstance(value, Mapping):
            out[key] = deep_merge(current, value)
        else:
            out[key] = value
    return out


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: invalid TOML: {exc}") from exc


def _coerce_env_value(raw: str) -> Any:
    stripped = raw.strip()
    if stripped[:1] in "[{":
        try:
            return json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"env value is not valid JSON: {raw!r}") from exc
    return raw


def _env_layer() -> dict[str, Any]:
    """SKUA__A__B=value -> {"a": {"b": value}}."""
    layer: dict[str, Any] = {}
    for key, raw in os.environ.items():
        if not key.startswith(ENV_PREFIX):
            continue
        parts = [part.lower() for part in key[len(ENV_PREFIX) :].split("__") if part]
        if not parts:
            continue
        cursor = layer
        for part in parts[:-1]:
            nxt = cursor.setdefault(part, {})
            if not isinstance(nxt, dict):
                raise ConfigError(f"conflicting env vars around {key}")
            cursor = nxt
        cursor[parts[-1]] = _coerce_env_value(raw)
    return layer


def _layers(
    config_file: Path | None, overrides: Mapping[str, Any] | None
) -> list[tuple[str, dict[str, Any]]]:
    """Ordered low -> high (label, data). Missing files contribute nothing."""
    layers: list[tuple[str, dict[str, Any]]] = []
    if USER_CONFIG_PATH.is_file():
        layers.append((str(USER_CONFIG_PATH), _read_toml(USER_CONFIG_PATH)))
    project = Path.cwd() / PROJECT_CONFIG_NAME
    if project.is_file():
        layers.append((f"./{PROJECT_CONFIG_NAME}", _read_toml(project)))
    if config_file is not None:
        path = Path(config_file)
        if not path.is_file():
            raise ConfigError(f"config file not found: {path}")
        layers.append((str(path), _read_toml(path)))
    env = _env_layer()
    if env:
        layers.append(("env", env))
    if overrides:
        layers.append(("cli", dict(overrides)))
    return layers


def _format_errors(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}" for err in exc.errors()
    )


def load_config(
    config_file: Path | None = None, overrides: Mapping[str, Any] | None = None
) -> Config:
    """Merge every layer and validate. Raises ConfigError on any bad key or value."""
    data: dict[str, Any] = {}
    for _label, layer in _layers(config_file, overrides):
        data = deep_merge(data, layer)
    try:
        return Config.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"invalid configuration: {_format_errors(exc)}") from exc


def _flatten(data: Mapping[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    for key, value in data.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, Mapping):
            yield from _flatten(value, f"{dotted}.")
        else:
            yield dotted, value


def effective_sources(
    config_file: Path | None = None, overrides: Mapping[str, Any] | None = None
) -> dict[str, str]:
    """Dotted config key -> label of the highest-priority layer that set it."""
    cfg = load_config(config_file, overrides)
    sources = {key: "default" for key, _ in _flatten(cfg.model_dump(mode="json"))}
    for label, layer in _layers(config_file, overrides):
        for key, _value in _flatten(layer):
            if key in sources:
                sources[key] = label
    return sources
