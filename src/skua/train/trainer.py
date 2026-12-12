"""Subprocess wrapper around diffusers' official `train_dreambooth_lora_sdxl.py` (spec §2).

Version locking
---------------
The script is fetched from the *tag* `v0.40.0`, not `main`, and verified against a
pinned sha256 on every resolution - the same download/cache/verify idiom
`skua/qc/checks/face.py` uses for the YuNet model, for the same reason: a URL that can
silently start serving different bytes is not a dependency you can reproduce a training
run from. The script itself calls `check_min_version("0.40.0")`, so the script and the
`diffusers==0.40.0` pin in `[project.optional-dependencies].train` are locked to each
other in both directions.

MPS
---
`mixed_precision=no` is the default and it is deliberate. In this script version, `bf16`
raises outright on MPS, and `fp16` sets `weight_dtype=torch.float16` while accelerate's
`native_amp` is force-disabled on MPS - fp16 weights with no autocast and no GradScaler,
which is how you get a NaN loss an hour into a twelve-hour run. `no` keeps everything in
fp32, which the VAE is pinned to regardless. `PYTORCH_ENABLE_MPS_FALLBACK=1` covers ops
without an MPS kernel.

`PYTORCH_MPS_HIGH_WATERMARK_RATIO` is a tradeoff, not a free lunch, which is why it is a
config field (`train.mps_high_watermark_ratio`, default 0.9) rather than a hardcoded
`0.0`. `0.0` disables the allocator's hard cap outright: a transient spike swaps into
system memory instead of aborting, but "swaps" on a unified-memory Mac means the OS can
page out other processes (or this one) under real pressure, trading a clean, retriable
OOM for an unbounded slowdown or an OS-level kill with no diagnostic tail for `is_oom()`
to read. `0.9` keeps most of the cap's protection - `is_oom()` still gets a clean
`RuntimeError`/`torch.OutOfMemoryError` for `run_training`'s rank-8 fallback to catch -
while giving the allocator enough headroom that ordinary step-to-step variance doesn't
false-positive. Never `0.0` by default.

`PYTORCH_MPS_LOW_WATERMARK_RATIO` is set alongside it, always `high - 0.1` (floored at
`0.0`), never left at PyTorch's own default of `1.4`. PyTorch's MPS allocator validates
`low <= high` at process start and raises `RuntimeError: invalid low watermark ratio`
if it isn't - 1.4 is only valid against the *stock* high watermark (also 1.4 without
tuning, or effectively "off"); once `training_env` lowers the high watermark to 0.9 (or
any config value under `train.mps_high_watermark_ratio`'s `[0.1, 1.0]` range), the
default low watermark is above it and the run aborts before step 1. Deriving low from
high keeps the two in the same relative position PyTorch's own defaults intend, for
every value `mps_high_watermark_ratio` can validly take.

Progress
--------
The script's progress bar is `tqdm`, which writes to **stderr** and separates updates
with `\\r`, not `\\n`. `subprocess_runner` therefore merges stderr into stdout and splits
on both, or the log would be one enormous line and no progress would ever be parsed.

OOM
---
Spec §2 allows exactly one rank-8 retry. A rank change invalidates every existing
checkpoint (the LoRA tensors change shape), so the retry moves the old `output/` aside
to `output.oom-rank<N>-<timestamp>/` and starts clean rather than resuming into a shape
mismatch. The move never deletes an existing salvage directory (a prior OOM's hours of
compute are not this wrapper's call to discard) - the timestamp, plus a numeric suffix
on an exact-second collision, keeps every salvage from every attempt on disk side by
side. Before the rank-8 attempt launches, `output/run_manifest.json` is rewritten (still
atomically) to record `rank=8`, so a wrapper process killed mid-fallback resumes at rank
8 on the next `--resume` rather than silently drifting back to the configured rank.

Run manifest and resume safety
-------------------------------
Every launch (fresh or fallback) writes `output/run_manifest.json` - run id, the sha256
of the dataset manifest it trained on, the *actual* rank in use (which can differ from
`cfg.rank` after an OOM fallback), the base model, and `max_train_steps` - before the
subprocess starts. A non-`--resume` launch refuses to run if `output/` already has
checkpoint directories: silently training over old state (different dataset, different
rank) is exactly the kind of run nobody can reproduce afterwards. `--resume` instead
loads the manifest and treats it as authoritative: the rank it resumes at comes FROM the
manifest (never from `cfg.rank`, which may have changed since the original launch), and
a dataset-hash or base-model/step-count mismatch refuses to resume rather than silently
continuing training on top of an incompatible run.

Checkpoint directories are only trustworthy if `accelerate.Accelerator.save_state` ran to
completion - a `checkpoint-N/` from a process killed mid-save is missing files a plain
`os.listdir` can't tell apart from a finished one. `--resume_from_checkpoint` is
therefore never passed the string `"latest"` (diffusers' own resolution can't tell
complete from partial either); a checkpoint is trusted only once it has a non-empty
`pytorch_lora_weights.safetensors` (written by this script's `save_model_hook`) AND
non-empty `optimizer.bin` AND `random_states_0.pkl` (the last file
`save_accelerator_state` writes, so its presence is the strongest "the save finished"
signal available). Anything short of that set is quarantined to
`checkpoint-N.incomplete` before resume, and the newest complete checkpoint's path is
passed explicitly. Once a run finishes successfully, every `checkpoint-N.incomplete[-n]`
under `output/` is deleted - dead weight nothing will ever resume from once training is
actually done; a run that is still failing or retrying leaves them in place in case a
postmortem needs them.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import IO, Any

import httpx

from skua.config import TrainConfig
from skua.errors import SkuaError
from skua.logging import get_logger
from skua.util import new_id, utc_now_iso

log = get_logger(__name__)

SCRIPT_VERSION = "0.40.0"
SCRIPT_FILENAME = "train_dreambooth_lora_sdxl.py"
SCRIPT_URL = (
    "https://raw.githubusercontent.com/huggingface/diffusers/v0.40.0/"
    "examples/dreambooth/train_dreambooth_lora_sdxl.py"
)
# Downloaded from the URL above on 2026-08-25 and hashed. Verified on every resolution,
# not just at download time, so a corrupted or tampered cache is never silently trusted.
SCRIPT_SHA256 = "88ffa83ccf7f45fb79fb7fc7fd23bf49ba87a5ba8b011ae295dd0b57fdd5ddfa"
SCRIPT_SIZE_BYTES = 86928
MIN_SCRIPT_BYTES = 40_000
DOWNLOAD_TIMEOUT_S = 30.0

IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})
FINAL_DIFFUSERS_WEIGHTS = "pytorch_lora_weights.safetensors"
FINAL_KOHYA_WEIGHTS = "pytorch_lora_weights_kohya.safetensors"

# The run manifest: written to output/run_manifest.json before every launch attempt
# (fresh or OOM-fallback). See the module docstring's "Run manifest and resume safety".
RUN_MANIFEST_FILENAME = "run_manifest.json"
# v2 added instance_prompt/output_name/dataset_name (all Optional, defaulting to None -
# see RunManifest's docstring). v3 added learning_rate/train_text_encoder (also
# Optional, also None on an older manifest) - UNLIKE instance_prompt's "absent is
# unverifiable, warn and proceed" treatment, an absent learning_rate/train_text_encoder
# is hard-refused on --resume exactly like model/max_train_steps: there is no safe
# guess for what LR a pre-v3 run actually trained at, so "unknown" is never treated as
# "probably fine". load_run_manifest() accepts any manifest with
# version <= RUN_MANIFEST_VERSION (older schemas simply have those fields absent/None,
# not a hard incompatibility) and refuses only a manifest from a NEWER, not-yet-understood
# schema version.
RUN_MANIFEST_VERSION = 3

# A checkpoint is only trusted if accelerate's save_state ran to completion. See the
# module docstring's "Checkpoint directories are only trustworthy..." paragraph -
# random_states_0.pkl is save_accelerator_state's last write, so its presence is the
# strongest available signal that the whole directory finished writing.
_CHECKPOINT_DIR_RE = re.compile(r"^checkpoint-(\d+)$")
_CHECKPOINT_COMPLETE_MARKERS = (
    FINAL_DIFFUSERS_WEIGHTS,
    "optimizer.bin",
    "random_states_0.pkl",
)
# checkpoint-<N>.incomplete, or checkpoint-<N>.incomplete-<n> on a quarantine collision
# (see _quarantine_incomplete_checkpoints).
_INCOMPLETE_CHECKPOINT_DIR_RE = re.compile(r"^checkpoint-\d+\.incomplete(-\d+)?$")

_PROGRESS_RE = re.compile(r"Steps:\s*\d+%\|[^|]*\|\s*(\d+)/(\d+)")
# is_oom() is anchored per-line, not "does this keyword appear anywhere in the tail":
# a 12h run's log tail can contain benign chatter (a dependency's own startup warning,
# a docstring, a stray print) that happens to contain "out of memory" without being an
# actual crash. Real OOM lines are either an exception line - one that itself STARTS
# with the error class (`RuntimeError: ...`, `torch.OutOfMemoryError: ...`, or the bare
# `Error: ...` MPS/Metal native asserts use) and also carries one of the known memory
# keywords - or the literal PyTorch MPS message "MPS backend out of memory", which is
# specific enough to trust standalone.
_OOM_LINE_START_RE = re.compile(
    r"^\s*(RuntimeError|torch\.OutOfMemoryError|Error)\b", re.IGNORECASE
)
_OOM_KEYWORD_RE = re.compile(
    r"(out of memory"
    r"|OutOfMemoryError"
    r"|Invalid buffer size"
    r"|MPSNDArray[^\n]*exceeds"
    r"|failed to allocate)",
    re.IGNORECASE,
)
_OOM_MPS_PHRASE_RE = re.compile(r"MPS backend out of memory", re.IGNORECASE)
_TAIL_CHARS = 8000


# ------------------------------------------------------------------ script asset


def script_cache_dir(data_root: Path) -> Path:
    return Path(data_root) / ".cache" / "scripts"


def _build_client() -> httpx.Client:
    """Factory seam so tests can swap in an `httpx.MockTransport` - same pattern as
    `skua.qc.checks.face._build_client`."""
    return httpx.Client(timeout=DOWNLOAD_TIMEOUT_S, follow_redirects=True)


def _is_valid_cache(path: Path) -> bool:
    try:
        if path.stat().st_size < MIN_SCRIPT_BYTES:
            return False
        return hashlib.sha256(path.read_bytes()).hexdigest() == SCRIPT_SHA256
    except OSError:
        return False


def _download_script(dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with _build_client() as client:
            response = client.get(SCRIPT_URL)
            response.raise_for_status()
            content = response.content
    except httpx.HTTPError as exc:
        raise SkuaError(f"cannot download {SCRIPT_FILENAME} from {SCRIPT_URL}: {exc}") from exc

    if len(content) < MIN_SCRIPT_BYTES:
        raise SkuaError(
            f"downloaded {SCRIPT_FILENAME} is {len(content)} bytes,"
            f" expected at least {MIN_SCRIPT_BYTES}"
        )
    if len(content) != SCRIPT_SIZE_BYTES:
        log.warning(
            "train: downloaded script size differs from the pinned reference;"
            " relying on the sha256 check",
            downloaded_bytes=len(content),
            expected_bytes=SCRIPT_SIZE_BYTES,
        )
    digest = hashlib.sha256(content).hexdigest()
    if digest != SCRIPT_SHA256:
        raise SkuaError(
            f"{SCRIPT_FILENAME} sha256 mismatch: got {digest}, expected {SCRIPT_SHA256}."
            f" The pinned URL ({SCRIPT_URL}) served unexpected bytes; refusing to run it."
        )

    handle, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=".train_", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as fp:
            fp.write(content)
        os.replace(tmp_name, dest)
    finally:
        Path(tmp_name).unlink(missing_ok=True)


def resolve_script(data_root: Path) -> Path:
    """The verified local copy of the pinned training script, downloading once if needed."""
    path = script_cache_dir(data_root) / SCRIPT_FILENAME
    if _is_valid_cache(path):
        return path
    _download_script(path)
    if not _is_valid_cache(path):
        raise SkuaError(f"{SCRIPT_FILENAME} failed post-download verification")
    return path


# ------------------------------------------------------------------ command


def training_env(
    base: Mapping[str, str] | None = None,
    *,
    mps_high_watermark_ratio: float = 0.9,
) -> dict[str, str]:
    """`os.environ` plus the MPS/tokenizer flags this script needs (plan DECISION 3).

    `mps_high_watermark_ratio` is `train.mps_high_watermark_ratio` - see the module
    docstring's MPS section for why the default is 0.9, never 0.0, and why the low
    watermark is always derived from it (`high - 0.1`, floored at `0.0`) rather than
    left at PyTorch's own default of 1.4: PyTorch validates `low <= high` at process
    start, and 1.4 is only valid against an untouched (also 1.4) high watermark - once
    this function lowers the high watermark, the stock low watermark is above it and
    the run aborts before step 1 with `RuntimeError: invalid low watermark ratio`.
    """
    env = dict(os.environ if base is None else base)
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    high = float(mps_high_watermark_ratio)
    # round(): plain, short decimals ("0.8", not "0.7999999999999999") for every
    # config-valid `high` (train.mps_high_watermark_ratio's [0.1, 1.0] range), not just
    # the 0.9 default - floating point subtraction alone can land a hair either side of
    # the intended value (e.g. 0.9 - 0.1 in raw IEEE754).
    low = round(max(0.0, high - 0.1), 2)
    env["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = repr(high)
    env["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = repr(low)
    # HF tokenizers forks a thread pool that warns (loudly, every step) under a
    # subprocess launcher; nothing here tokenizes in a hot loop.
    env["TOKENIZERS_PARALLELISM"] = "false"
    return env


def _fmt_float(value: float) -> str:
    """`1e-4 -> "0.0001"`. argparse would accept the exponent form too, but a readable
    command is the whole point of `--dry-run`."""
    return repr(float(value))


def preflight_dataset(image_dir: Path) -> int:
    """Refuse to launch unless `image_dir` holds images and nothing else.

    diffusers 0.40.0 builds its instance set with
    `[Image.open(path) for path in Path(instance_data_root).iterdir()]` - no suffix
    filter, no directory skip. One `.txt`, one `.DS_Store`, one nested folder and the
    run dies with `UnidentifiedImageError`/`IsADirectoryError` after the model has
    already loaded. Catching it here costs milliseconds; catching it there costs the
    minutes it takes SDXL to load.
    """
    directory = Path(image_dir)
    if not directory.is_dir():
        raise SkuaError(f"instance data directory does not exist: {directory}")
    count = 0
    for entry in sorted(directory.iterdir()):
        if entry.is_dir():
            raise SkuaError(
                f"{directory} must contain image files only; found the directory"
                f" {entry.name!r}. diffusers opens every entry as an image."
            )
        if entry.suffix.lower() not in IMAGE_SUFFIXES:
            raise SkuaError(
                f"{directory} must contain image files only; found {entry.name!r}."
                f" diffusers opens every entry as an image - move captions to"
                f" ../captions/ and delete stray files."
            )
        count += 1
    if count == 0:
        raise SkuaError(f"{directory} has no images to train on")
    return count


def build_command(
    cfg: TrainConfig,
    *,
    script: Path,
    image_dir: Path,
    output_dir: Path,
    rank: int,
    resume_from: Path | None = None,
    python: str = sys.executable,
) -> list[str]:
    """The full `accelerate launch` argv (spec §2 table + plan DECISION 3).

    `resume_from`, when given, is a specific `checkpoint-N` directory - never the string
    `"latest"` (see the module docstring: diffusers' own `"latest"` resolution can't
    distinguish a checkpoint a killed process only half-wrote from a finished one; the
    caller is expected to have already resolved that via `resolve_resume_checkpoint`).

    `python -m accelerate.commands.launch` rather than the `accelerate` console script:
    the module has an `if __name__ == "__main__"` entry point, and going through
    `sys.executable` binds the child to this venv with no PATH dependency.
    """
    cmd = [
        python,
        "-m",
        "accelerate.commands.launch",
        "--num_processes",
        "1",
        "--num_machines",
        "1",
        # Configures the Accelerator the script constructs; must agree with the
        # script's own --mixed_precision below, which drives weight_dtype.
        "--mixed_precision",
        cfg.mixed_precision,
        "--dynamo_backend",
        "no",
        str(script),
        "--pretrained_model_name_or_path",
        cfg.base_model,
        "--instance_data_dir",
        str(image_dir),
        "--output_dir",
        str(output_dir),
        "--instance_prompt",
        cfg.instance_prompt,
        "--resolution",
        str(cfg.resolution),
        "--train_batch_size",
        str(cfg.train_batch_size),
        "--gradient_accumulation_steps",
        str(cfg.gradient_accumulation_steps),
        "--gradient_checkpointing",
        "--learning_rate",
        _fmt_float(cfg.learning_rate),
        "--lr_scheduler",
        cfg.lr_scheduler,
        "--lr_warmup_steps",
        str(cfg.lr_warmup_steps),
        "--max_train_steps",
        str(cfg.max_train_steps),
        "--checkpointing_steps",
        str(cfg.checkpoint_every),
        "--rank",
        str(rank),
        "--seed",
        str(cfg.seed),
        "--mixed_precision",
        cfg.mixed_precision,
        # macOS + a preloaded PIL dataset: workers only add spawn cost.
        "--dataloader_num_workers",
        "0",
        # accelerate's filter_trackers rejects anything outside LoggerType and there is
        # no "none"; tensorboard is in the [train] extra for exactly this reason.
        "--report_to",
        "tensorboard",
        # ComfyUI's LoraLoader reads kohya `lora_unet_*` keys most reliably. Note the
        # script only emits this at the FINAL save, never per checkpoint.
        "--output_kohya_format",
    ]
    # A plain store_true flag on the script side (pinned v0.40.0's own argparse:
    # `parser.add_argument("--train_text_encoder", action="store_true", ...)`,
    # verified against the cached, sha256-checked copy of this exact script) - off by
    # default, so a default cfg produces the same argv as before this option existed.
    if cfg.train_text_encoder:
        cmd.append("--train_text_encoder")
    if resume_from is not None:
        cmd += ["--resume_from_checkpoint", str(resume_from)]
    return cmd


# ------------------------------------------------------------------ run manifest


@dataclass(frozen=True)
class RunManifest:
    """`output/run_manifest.json` (see the module docstring). The authority on what a
    resumed run actually trains against - `rank` in particular always overrides
    `cfg.rank` on resume, since it may have drifted after an OOM fallback.

    `instance_prompt`/`output_name`/`dataset_name` were added in schema version 2
    (`RUN_MANIFEST_VERSION`); all three default to `None` so a version-1 manifest
    written before they existed still round-trips through `RunManifest(**data)`
    (`load_run_manifest`) with them simply absent, rather than a hard schema error.
    `run_training`'s `--resume` check treats an absent `instance_prompt` as
    "cannot verify, not a mismatch" (a warning, not a refusal) - see its docstring.

    `learning_rate`/`train_text_encoder` were added in schema version 3, same
    `None`-defaulted backward-compat shape - but, unlike `instance_prompt`, an absent
    value is NOT treated as unverifiable-and-fine on `--resume`: it hard-refuses
    exactly like `model`/`max_train_steps` (there is no safe guess for what LR a
    pre-v3 run actually trained at). See `run_training`'s resume checks.
    """

    version: int
    run_id: str
    dataset_manifest_sha256: str
    rank: int
    model: str
    max_train_steps: int
    created_at: str
    instance_prompt: str | None = None
    output_name: str | None = None
    dataset_name: str | None = None
    learning_rate: float | None = None
    train_text_encoder: bool | None = None


def run_manifest_path(output_dir: Path) -> Path:
    return Path(output_dir) / RUN_MANIFEST_FILENAME


def dataset_manifest_sha256(dataset_manifest_path: Path) -> str:
    """sha256 of the exported dataset manifest's bytes - the identity the run manifest
    pins so a resume can detect a dataset that changed underneath it."""
    try:
        return hashlib.sha256(Path(dataset_manifest_path).read_bytes()).hexdigest()
    except OSError as exc:
        raise SkuaError(f"cannot read dataset manifest {dataset_manifest_path}: {exc}") from exc


def _atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".manifest_", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as fp:
            json.dump(data, fp, indent=2)
            fp.write("\n")
        os.replace(tmp_name, path)
    finally:
        Path(tmp_name).unlink(missing_ok=True)


def new_run_manifest(
    *,
    dataset_manifest_sha256: str,
    rank: int,
    model: str,
    max_train_steps: int,
    instance_prompt: str,
    output_name: str,
    dataset_name: str,
    learning_rate: float,
    train_text_encoder: bool,
) -> RunManifest:
    return RunManifest(
        version=RUN_MANIFEST_VERSION,
        run_id=new_id(),
        dataset_manifest_sha256=dataset_manifest_sha256,
        rank=rank,
        model=model,
        max_train_steps=max_train_steps,
        created_at=utc_now_iso(),
        instance_prompt=instance_prompt,
        output_name=output_name,
        dataset_name=dataset_name,
        learning_rate=learning_rate,
        train_text_encoder=train_text_encoder,
    )


def write_run_manifest(output_dir: Path, manifest: RunManifest) -> None:
    """Atomic write (tmpfile + os.replace), same idiom as `_download_script`."""
    _atomic_write_json(run_manifest_path(output_dir), asdict(manifest))


def load_run_manifest(output_dir: Path) -> RunManifest | None:
    """`None` when no manifest exists yet (a directory `run_training` has never
    launched into). A manifest that exists but is unreadable or the wrong shape is a
    hard error - that is corruption, not "no prior run"."""
    path = run_manifest_path(output_dir)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        manifest = RunManifest(**data)
    except (OSError, json.JSONDecodeError, TypeError) as exc:
        raise SkuaError(f"cannot read {path}: {exc}") from exc
    if manifest.version > RUN_MANIFEST_VERSION:
        raise SkuaError(
            f"{path} is run manifest version {manifest.version}, newer than this trainer"
            f" understands (expected <= {RUN_MANIFEST_VERSION}) - upgrade before resuming"
        )
    return manifest


# ------------------------------------------------------------------ checkpoint validation


def _checkpoint_step(path: Path) -> int | None:
    match = _CHECKPOINT_DIR_RE.match(path.name)
    return int(match.group(1)) if match else None


def _iter_checkpoint_dirs(output_dir: Path) -> list[Path]:
    """Every `checkpoint-<N>` directory directly under `output_dir`, step ascending -
    complete or not. Used both by the non-resume "refuse over existing state" guard
    (which must not care about completeness) and as the input to quarantining."""
    if not Path(output_dir).is_dir():
        return []
    dirs = [
        entry
        for entry in Path(output_dir).iterdir()
        if entry.is_dir() and _checkpoint_step(entry) is not None
    ]
    dirs.sort(key=lambda p: _checkpoint_step(p) or 0)
    return dirs


def _is_complete_checkpoint(path: Path) -> bool:
    """See the module docstring's "Checkpoint directories are only trustworthy..."
    paragraph - all three markers non-empty, or the checkpoint is not trusted."""
    for name in _CHECKPOINT_COMPLETE_MARKERS:
        marker = path / name
        try:
            if not marker.is_file() or marker.stat().st_size == 0:
                return False
        except OSError:
            return False
    return True


def _quarantine_incomplete_checkpoints(output_dir: Path) -> list[Path]:
    """Rename every incomplete `checkpoint-<N>` under `output_dir` to
    `checkpoint-<N>.incomplete[-<n>]` (never overwriting an earlier quarantine) and
    return the complete ones, step ascending."""
    complete: list[Path] = []
    for entry in _iter_checkpoint_dirs(output_dir):
        if _is_complete_checkpoint(entry):
            complete.append(entry)
            continue
        target = entry.parent / f"{entry.name}.incomplete"
        counter = 1
        while target.exists():
            target = entry.parent / f"{entry.name}.incomplete-{counter}"
            counter += 1
        entry.rename(target)
        log.warning(
            "train: quarantined an incomplete checkpoint (missing or empty"
            " pytorch_lora_weights.safetensors/optimizer.bin/random_states_0.pkl)",
            checkpoint=entry.name,
            quarantined_to=str(target),
        )
    return complete


def newest_complete_checkpoint(output_dir: Path) -> Path | None:
    """Non-mutating peek at the newest complete checkpoint, or `None`. Does not
    quarantine anything - safe to call from `--dry-run`. See `resolve_resume_checkpoint`
    for the mutating version an actual launch uses."""
    complete = [
        entry for entry in _iter_checkpoint_dirs(output_dir) if _is_complete_checkpoint(entry)
    ]
    if not complete:
        return None
    return max(complete, key=lambda p: _checkpoint_step(p) or 0)


def resolve_resume_checkpoint(output_dir: Path) -> Path:
    """Quarantine every incomplete checkpoint under `output_dir` and return the newest
    complete one, to be passed to `build_command(..., resume_from=...)` explicitly -
    never the string `"latest"`. Raises if none survive."""
    complete = _quarantine_incomplete_checkpoints(output_dir)
    if not complete:
        raise SkuaError(
            f"--resume requested but {output_dir} has no complete checkpoint to resume"
            " from (any incomplete ones were quarantined to *.incomplete). Archive"
            " output/ and start a fresh run instead."
        )
    return max(complete, key=lambda p: _checkpoint_step(p) or 0)


def _delete_quarantined_checkpoints(output_dir: Path) -> int:
    """Delete every `checkpoint-N.incomplete[-n]` directory under `output_dir` -
    quarantined either by this run's own `--resume` or an earlier one - and return how
    many were removed. Only called once a run finishes successfully: a checkpoint
    accelerate never finished writing is dead weight once training has actually
    completed, but a run that is still failing/retrying keeps them around in case a
    postmortem needs them.
    """
    directory = Path(output_dir)
    if not directory.is_dir():
        return 0
    removed = 0
    for entry in directory.iterdir():
        if entry.is_dir() and _INCOMPLETE_CHECKPOINT_DIR_RE.match(entry.name):
            shutil.rmtree(entry)
            removed += 1
    if removed:
        log.info(
            "train: deleted quarantined incomplete checkpoint(s) after a successful run",
            count=removed,
            output_dir=str(directory),
        )
    return removed


# ------------------------------------------------------------------ running


def parse_progress(line: str) -> tuple[int, int] | None:
    """`(done, total)` from a tqdm "Steps:" bar, else `None`."""
    match = _PROGRESS_RE.search(line)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def is_oom(text: str) -> bool:
    """`True` iff `text` (the runner's tail, possibly many lines) contains a real OOM
    signal - a line that both starts with an error marker and carries a memory keyword,
    or the literal MPS OOM phrase - never a keyword floating anywhere in unrelated text."""
    for line in text.splitlines():
        if _OOM_MPS_PHRASE_RE.search(line):
            return True
        if _OOM_LINE_START_RE.match(line) and _OOM_KEYWORD_RE.search(line):
            return True
    return False


@dataclass(frozen=True)
class RunOutcome:
    returncode: int
    oom: bool
    tail: str


Runner = Callable[[Sequence[str], Mapping[str, str], Path], RunOutcome]
ProgressHook = Callable[[int, int], None]


def _iter_lines(stream: IO[bytes]) -> Iterator[str]:
    """Split on both `\\n` and `\\r` - tqdm redraws with a carriage return, so a plain
    `for line in stream` yields one line for the entire run."""
    buffer = b""
    while True:
        # Chunked, not read(1): a 12-hour run emits enough tqdm redraws that a syscall
        # per byte is real CPU. os.read on the raw fd returns as soon as anything is
        # available, so progress still streams rather than arriving 4KB at a time.
        chunk = os.read(stream.fileno(), 4096)
        if not chunk:
            break
        buffer += chunk
        parts = re.split(rb"[\r\n]", buffer)
        buffer = parts.pop()
        for part in parts:
            yield part.decode("utf-8", errors="replace")
    if buffer:
        yield buffer.decode("utf-8", errors="replace")


def subprocess_runner(
    cmd: Sequence[str],
    env: Mapping[str, str],
    log_path: Path,
    *,
    on_progress: ProgressHook | None = None,
) -> RunOutcome:
    """Launch, tee every line to `log_path` (append), and report the exit code + OOM."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    tail: list[str] = []
    last_reported = -1

    with (
        log_path.open("a", encoding="utf-8") as sink,
        subprocess.Popen(
            list(cmd),
            env=dict(env),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,  # tqdm writes to stderr; both must reach the log
            bufsize=0,
        ) as process,
    ):
        assert process.stdout is not None
        for line in _iter_lines(process.stdout):
            sink.write(line + "\n")
            sink.flush()
            tail.append(line)
            if len(tail) > 400:
                del tail[:200]
            if on_progress is not None:
                progress = parse_progress(line)
                if progress is not None and progress[0] != last_reported:
                    last_reported = progress[0]
                    on_progress(*progress)
        returncode = process.wait()

    joined = "\n".join(tail)[-_TAIL_CHARS:]
    return RunOutcome(returncode=returncode, oom=is_oom(joined), tail=joined)


@dataclass(frozen=True)
class TrainResult:
    rank: int
    returncode: int
    attempts: int
    output_dir: Path
    log_path: Path
    oom_retried: bool
    tail: str = ""
    oom_salvage_dir: Path | None = None


def _oom_timestamp() -> str:
    """Factory seam (same pattern as `_build_client`) so tests can force a collision
    deterministically instead of racing the wall clock."""
    return datetime.now().strftime("%Y%m%d%H%M%S")


def _oom_salvage_dir(output_dir: Path, rank: int) -> Path:
    """A `output.oom-rank<rank>-<timestamp>[-<n>]` path that is guaranteed unused.

    Never reuses (let alone deletes) an existing salvage directory: a collision means
    two OOMs at the same rank landed in the same second, or an earlier salvage from a
    previous run is still sitting there - either way it is hours of compute this
    wrapper does not get to overwrite, so a numeric suffix is appended until the name
    is free.
    """
    stem = f"{output_dir.name}.oom-rank{rank}-{_oom_timestamp()}"
    candidate = output_dir.parent / stem
    counter = 1
    while candidate.exists():
        candidate = output_dir.parent / f"{stem}-{counter}"
        counter += 1
    return candidate


def run_training(
    cfg: TrainConfig,
    *,
    script: Path,
    image_dir: Path,
    output_dir: Path,
    dataset_manifest_path: Path,
    log_path: Path,
    resume: bool,
    runner: Runner = subprocess_runner,
) -> TrainResult:
    """One attempt at `cfg.rank`, plus at most one rank-`oom_fallback_rank` retry on OOM.

    `dataset_manifest_path` is the exported dataset's `manifest.json` - its sha256 goes
    into `output/run_manifest.json` so a later `--resume` can tell whether the training
    set changed underneath it. See the module docstring's "Run manifest and resume
    safety" for the full contract this function enforces.
    """
    preflight_dataset(image_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    env = training_env(mps_high_watermark_ratio=cfg.mps_high_watermark_ratio)

    dataset_sha = dataset_manifest_sha256(dataset_manifest_path)
    resume_from: Path | None = None

    if resume:
        manifest = load_run_manifest(output_dir)
        if manifest is None:
            raise SkuaError(
                f"--resume requested but {run_manifest_path(output_dir)} is missing -"
                f" {output_dir} was not produced by this trainer (or its manifest was"
                " lost). Archive output/ and start a fresh run instead."
            )
        if manifest.dataset_manifest_sha256 != dataset_sha:
            raise SkuaError(
                "--resume refused: dataset_manifest_sha256 mismatch (run manifest has"
                f" {manifest.dataset_manifest_sha256}, current dataset is {dataset_sha}) -"
                " the training set changed since this run started. Archive output/ and"
                " rebuild the dataset, or rebuild the dataset to match the run."
            )
        if manifest.model != cfg.base_model:
            raise SkuaError(
                "--resume refused: model mismatch (run manifest has"
                f" {manifest.model!r}, train.base_model is {cfg.base_model!r})"
            )
        if manifest.max_train_steps != cfg.max_train_steps:
            raise SkuaError(
                "--resume refused: max_train_steps mismatch (run manifest has"
                f" {manifest.max_train_steps}, train.max_train_steps is"
                f" {cfg.max_train_steps})"
            )
        # learning_rate/train_text_encoder (schema v3): hard-refused exactly like
        # model/max_train_steps above, INCLUDING when the manifest predates them
        # (None on a pre-v3 manifest never equals a real cfg value) - unlike
        # instance_prompt below, there is no safe guess for what LR/text-encoder
        # setting a pre-v3 run actually trained at, so "unknown" is never "probably
        # fine" here.
        if manifest.learning_rate != cfg.learning_rate:
            raise SkuaError(
                "--resume refused: learning_rate mismatch (run manifest has"
                f" {manifest.learning_rate!r}, train.learning_rate is"
                f" {cfg.learning_rate!r})"
            )
        if manifest.train_text_encoder != cfg.train_text_encoder:
            raise SkuaError(
                "--resume refused: train_text_encoder mismatch (run manifest has"
                f" {manifest.train_text_encoder!r}, train.train_text_encoder is"
                f" {cfg.train_text_encoder!r})"
            )
        # instance_prompt was added to the manifest schema in v2 (see RunManifest's
        # docstring); a v1 manifest has it as None - "cannot verify", not "mismatched" -
        # so that case warns and proceeds rather than hard-refusing like the checks
        # above. A v2+ manifest that genuinely disagrees with cfg.instance_prompt
        # refuses exactly like model/max_train_steps do: training the resumed steps
        # against a different prompt than the checkpoint was built on is not a resume,
        # it's a different run.
        if manifest.instance_prompt is None:
            log.warning(
                "train: run manifest predates instance_prompt tracking (schema"
                " version 1) - cannot verify --resume's instance_prompt matches;"
                " proceeding",
                output_dir=str(output_dir),
            )
        elif manifest.instance_prompt != cfg.instance_prompt:
            raise SkuaError(
                "--resume refused: instance_prompt mismatch (run manifest has"
                f" {manifest.instance_prompt!r}, train.instance_prompt is"
                f" {cfg.instance_prompt!r})"
            )
        # Rank comes FROM the manifest, never from cfg.rank: an OOM fallback may have
        # already dropped the live run to rank 8 while cfg still says 16. cfg.rank
        # disagreeing with the manifest isn't refused (a rank change mid-resume would
        # need a fresh run, not a hard error on this one) but IS worth a loud warning -
        # it's silently ignored otherwise, and cfg.rank already carries a --rank CLI
        # override indistinguishably from a config-file value.
        rank = manifest.rank
        if cfg.rank != rank:
            log.warning(
                "train: --resume ignores train.rank/--rank in favor of the run"
                " manifest's rank (a rank change reshapes every LoRA tensor, so it"
                " can't apply mid-resume) - archive output/ and start a fresh run to"
                " actually change rank",
                requested_rank=cfg.rank,
                manifest_rank=rank,
            )
        resume_from = resolve_resume_checkpoint(output_dir)
    else:
        existing = _iter_checkpoint_dirs(output_dir)
        if existing:
            raise SkuaError(
                f"{output_dir} already has checkpoint(s)"
                f" ({', '.join(p.name for p in existing)}) but --resume was not passed -"
                " pass --resume to continue this run, or archive/remove output/ to start"
                " clean. Refusing to silently train over existing state."
            )
        rank = cfg.rank
        manifest = new_run_manifest(
            dataset_manifest_sha256=dataset_sha,
            rank=rank,
            model=cfg.base_model,
            max_train_steps=cfg.max_train_steps,
            instance_prompt=cfg.instance_prompt,
            output_name=cfg.lora_output_name,
            dataset_name=output_dir.parent.name,
            learning_rate=cfg.learning_rate,
            train_text_encoder=cfg.train_text_encoder,
        )
        write_run_manifest(output_dir, manifest)

    attempts = 0
    oom_retried = False
    oom_salvage_dir: Path | None = None
    outcome = RunOutcome(returncode=1, oom=False, tail="")

    while True:
        attempts += 1
        cmd = build_command(
            cfg,
            script=script,
            image_dir=image_dir,
            output_dir=output_dir,
            rank=rank,
            resume_from=resume_from,
        )
        log.info("train: launching", rank=rank, attempt=attempts, output_dir=str(output_dir))
        outcome = runner(cmd, env, log_path)
        if outcome.returncode == 0:
            break
        if not outcome.oom or oom_retried or rank == cfg.oom_fallback_rank:
            break

        # A rank change reshapes every LoRA tensor, so the rank-16 checkpoints cannot be
        # resumed into a rank-8 run - and leaving them in output_dir would let a later
        # resume pick one up. Move them aside (never delete: they are hours of compute)
        # and start clean. The manifest is rewritten to rank=8 BEFORE this attempt
        # launches, so a wrapper process killed mid-fallback still resumes at rank 8.
        stale = _oom_salvage_dir(output_dir, rank)
        shutil.move(str(output_dir), str(stale))
        output_dir.mkdir(parents=True, exist_ok=True)
        oom_salvage_dir = stale
        manifest = replace(manifest, rank=cfg.oom_fallback_rank)
        write_run_manifest(output_dir, manifest)
        log.warning(
            "train: OOM - retrying once at the fallback rank",
            from_rank=rank,
            to_rank=cfg.oom_fallback_rank,
            moved_to=str(stale),
        )
        rank = cfg.oom_fallback_rank
        resume_from = None
        oom_retried = True

    if outcome.returncode == 0:
        _delete_quarantined_checkpoints(output_dir)

    return TrainResult(
        rank=rank,
        returncode=outcome.returncode,
        attempts=attempts,
        output_dir=output_dir,
        log_path=log_path,
        oom_retried=oom_retried,
        tail=outcome.tail,
        oom_salvage_dir=oom_salvage_dir,
    )


# ------------------------------------------------------------------ publishing


def convert_to_kohya(src: Path, dst: Path) -> None:
    """diffusers/peft LoRA weights -> kohya key naming, the four lines the training
    script itself runs for `--output_kohya_format` (it only does so at the final save,
    so per-checkpoint evaluation has to do it here)."""
    # `diffusers.utils`'s __init__ is a lazy-loading module mypy can't statically verify
    # exports from; importing the concrete submodule sidesteps that (behaviourally
    # identical - `diffusers.utils` re-exports the same two functions from here).
    from diffusers.utils.state_dict_utils import (
        convert_all_state_dict_to_peft,
        convert_state_dict_to_kohya,
    )
    from safetensors.torch import load_file, save_file

    state = convert_state_dict_to_kohya(convert_all_state_dict_to_peft(load_file(str(src))))
    save_file(state, str(dst))


def publish_lora(
    output_dir: Path, dest_dir: Path, name: str, *, checkpoint: int | None = None
) -> Path:
    """Copy the trained LoRA into ComfyUI's `models/loras/` as `name`, atomically."""
    dest_dir = Path(dest_dir)
    if not dest_dir.is_dir():
        raise SkuaError(f"train.comfy_loras_dir does not exist: {dest_dir}")

    if checkpoint is None:
        kohya = output_dir / FINAL_KOHYA_WEIGHTS
        diffusers_weights = output_dir / FINAL_DIFFUSERS_WEIGHTS
        if kohya.is_file():
            source, needs_conversion = kohya, False
        elif diffusers_weights.is_file():
            source, needs_conversion = diffusers_weights, True
        else:
            raise SkuaError(f"no trained LoRA in {output_dir} (looked for {FINAL_KOHYA_WEIGHTS})")
    else:
        source = output_dir / f"checkpoint-{checkpoint}" / FINAL_DIFFUSERS_WEIGHTS
        if not source.is_file():
            raise SkuaError(f"no checkpoint-{checkpoint} weights at {source}")
        needs_conversion = True

    final = dest_dir / name
    handle, tmp_name = tempfile.mkstemp(dir=dest_dir, prefix=".lora_", suffix=".tmp")
    os.close(handle)
    tmp_path = Path(tmp_name)
    try:
        if needs_conversion:
            convert_to_kohya(source, tmp_path)
        else:
            shutil.copyfile(source, tmp_path)
        os.replace(tmp_path, final)
    finally:
        tmp_path.unlink(missing_ok=True)
    log.info("train: published LoRA", source=str(source), dest=str(final))
    return final
