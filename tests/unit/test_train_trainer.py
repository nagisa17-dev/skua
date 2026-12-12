from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import httpx
import pytest

from skua.config import TrainConfig
from skua.errors import SkuaError
from skua.train import trainer

CFG = TrainConfig()


def _paths(tmp_path):
    image_dir = tmp_path / "img"
    image_dir.mkdir()
    (image_dir / "a.png").write_bytes(b"\x89PNG")
    return image_dir, tmp_path / "output"


def _dataset_manifest(tmp_path: Path, content: bytes = b'{"count": 1}') -> Path:
    path = tmp_path / "manifest.json"
    path.write_bytes(content)
    return path


def _write_checkpoint(output_dir: Path, step: int, *, complete: bool = True) -> Path:
    """A `checkpoint-<step>` dir with (or, for `complete=False`, without) the three
    files `_is_complete_checkpoint` requires - see trainer.py's module docstring."""
    ckpt = output_dir / f"checkpoint-{step}"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "pytorch_lora_weights.safetensors").write_bytes(b"weights")
    if complete:
        (ckpt / "optimizer.bin").write_bytes(b"opt")
        (ckpt / "random_states_0.pkl").write_bytes(b"rng")
    return ckpt


def _write_manifest(
    output_dir: Path,
    dataset_manifest_path: Path,
    *,
    rank: int = 16,
    model: str = CFG.base_model,
    max_train_steps: int = CFG.max_train_steps,
    instance_prompt: str = CFG.instance_prompt,
    output_name: str = CFG.lora_output_name,
    dataset_name: str = "char01_lora",
    learning_rate: float = CFG.learning_rate,
    train_text_encoder: bool = CFG.train_text_encoder,
) -> trainer.RunManifest:
    manifest = trainer.new_run_manifest(
        dataset_manifest_sha256=trainer.dataset_manifest_sha256(dataset_manifest_path),
        rank=rank,
        model=model,
        max_train_steps=max_train_steps,
        instance_prompt=instance_prompt,
        output_name=output_name,
        dataset_name=dataset_name,
        learning_rate=learning_rate,
        train_text_encoder=train_text_encoder,
    )
    trainer.write_run_manifest(output_dir, manifest)
    return manifest


def test_script_url_and_hash_are_version_locked():
    assert trainer.SCRIPT_VERSION == "0.40.0"
    assert trainer.SCRIPT_URL == (
        "https://raw.githubusercontent.com/huggingface/diffusers/v0.40.0/"
        "examples/dreambooth/train_dreambooth_lora_sdxl.py"
    )
    assert trainer.SCRIPT_SHA256 == (
        "88ffa83ccf7f45fb79fb7fc7fd23bf49ba87a5ba8b011ae295dd0b57fdd5ddfa"
    )
    assert trainer.SCRIPT_SIZE_BYTES == 86928


def test_resolve_script_downloads_verifies_and_caches(tmp_path, monkeypatch):
    payload = b"# fake training script\n" * 100
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(trainer, "SCRIPT_SHA256", digest)
    monkeypatch.setattr(trainer, "SCRIPT_SIZE_BYTES", len(payload))
    monkeypatch.setattr(trainer, "MIN_SCRIPT_BYTES", 10)
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, content=payload)

    monkeypatch.setattr(
        trainer,
        "_build_client",
        lambda: httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True),
    )

    path = trainer.resolve_script(tmp_path)
    assert path == tmp_path / ".cache" / "scripts" / trainer.SCRIPT_FILENAME
    assert path.read_bytes() == payload
    assert len(calls) == 1

    trainer.resolve_script(tmp_path)  # second call is served from cache
    assert len(calls) == 1


def test_resolve_script_rejects_wrong_content_and_leaves_no_file(tmp_path, monkeypatch):
    monkeypatch.setattr(trainer, "MIN_SCRIPT_BYTES", 1)
    monkeypatch.setattr(
        trainer,
        "_build_client",
        lambda: httpx.Client(
            transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"tampered")),
            follow_redirects=True,
        ),
    )
    with pytest.raises(SkuaError, match="sha256"):
        trainer.resolve_script(tmp_path)
    assert not (tmp_path / ".cache" / "scripts" / trainer.SCRIPT_FILENAME).exists()


def test_resolve_script_refetches_a_corrupt_cache(tmp_path, monkeypatch):
    payload = b"# real\n" * 50
    monkeypatch.setattr(trainer, "SCRIPT_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(trainer, "SCRIPT_SIZE_BYTES", len(payload))
    monkeypatch.setattr(trainer, "MIN_SCRIPT_BYTES", 1)
    cache = tmp_path / ".cache" / "scripts"
    cache.mkdir(parents=True)
    (cache / trainer.SCRIPT_FILENAME).write_bytes(b"poisoned")
    monkeypatch.setattr(
        trainer,
        "_build_client",
        lambda: httpx.Client(
            transport=httpx.MockTransport(lambda r: httpx.Response(200, content=payload)),
            follow_redirects=True,
        ),
    )
    assert trainer.resolve_script(tmp_path).read_bytes() == payload


def test_build_command_golden(tmp_path):
    image_dir, output_dir = _paths(tmp_path)
    cmd = trainer.build_command(
        CFG,
        script=tmp_path / "train.py",
        image_dir=image_dir,
        output_dir=output_dir,
        rank=16,
        resume_from=None,
        python="/usr/bin/python3",
    )
    assert cmd == [
        "/usr/bin/python3",
        "-m",
        "accelerate.commands.launch",
        "--num_processes",
        "1",
        "--num_machines",
        "1",
        "--mixed_precision",
        "no",
        "--dynamo_backend",
        "no",
        str(tmp_path / "train.py"),
        "--pretrained_model_name_or_path",
        "stabilityai/stable-diffusion-xl-base-1.0",
        "--instance_data_dir",
        str(image_dir),
        "--output_dir",
        str(output_dir),
        "--instance_prompt",
        "char01, 1girl, long black hair, blue eyes",
        "--resolution",
        "1024",
        "--train_batch_size",
        "1",
        "--gradient_accumulation_steps",
        "1",
        "--gradient_checkpointing",
        "--learning_rate",
        "0.0001",
        "--lr_scheduler",
        "cosine",
        "--lr_warmup_steps",
        "0",
        "--max_train_steps",
        "1800",
        "--checkpointing_steps",
        "300",
        "--rank",
        "16",
        "--seed",
        "424242",
        "--mixed_precision",
        "no",
        "--dataloader_num_workers",
        "0",
        "--report_to",
        "tensorboard",
        "--output_kohya_format",
    ]


def test_build_command_adds_resume_from_an_explicit_checkpoint_path():
    """Never the string "latest" (see the module docstring) - always the specific
    checkpoint directory the caller already resolved."""
    checkpoint = Path("/o/checkpoint-900")
    cmd = trainer.build_command(
        CFG,
        script=Path("/s.py"),
        image_dir=Path("/i"),
        output_dir=Path("/o"),
        rank=16,
        resume_from=checkpoint,
        python="p",
    )
    assert cmd[-2:] == ["--resume_from_checkpoint", str(checkpoint)]


def test_build_command_omits_resume_by_default():
    cmd = trainer.build_command(
        CFG,
        script=Path("/s.py"),
        image_dir=Path("/i"),
        output_dir=Path("/o"),
        rank=16,
        python="p",
    )
    assert "--resume_from_checkpoint" not in cmd


def test_build_command_honours_the_rank_argument():
    cmd = trainer.build_command(
        CFG,
        script=Path("/s.py"),
        image_dir=Path("/i"),
        output_dir=Path("/o"),
        rank=8,
        resume_from=None,
        python="p",
    )
    assert cmd[cmd.index("--rank") + 1] == "8"


def test_mixed_precision_is_passed_to_both_launcher_and_script():
    cmd = trainer.build_command(
        CFG.model_copy(update={"mixed_precision": "fp16"}),
        script=Path("/s.py"),
        image_dir=Path("/i"),
        output_dir=Path("/o"),
        rank=16,
        resume_from=None,
        python="p",
    )
    assert cmd.count("--mixed_precision") == 2
    assert {cmd[i + 1] for i, v in enumerate(cmd) if v == "--mixed_precision"} == {"fp16"}


def test_no_cuda_only_or_bitsandbytes_flags_are_emitted():
    cmd = trainer.build_command(
        CFG,
        script=Path("/s.py"),
        image_dir=Path("/i"),
        output_dir=Path("/o"),
        rank=16,
        resume_from=None,
        python="p",
    )
    for flag in (
        "--allow_tf32",
        "--use_8bit_adam",
        "--enable_xformers_memory_efficient_attention",
        "--train_text_encoder",
    ):
        assert flag not in cmd


def test_build_command_appends_train_text_encoder_when_enabled():
    """Pinned v0.40.0 script argparse: `parser.add_argument("--train_text_encoder",
    action="store_true", ...)` - a plain flag, no value, present iff cfg says so."""
    cmd = trainer.build_command(
        CFG.model_copy(update={"train_text_encoder": True}),
        script=Path("/s.py"),
        image_dir=Path("/i"),
        output_dir=Path("/o"),
        rank=16,
        resume_from=Path("/o/checkpoint-900"),
        python="p",
    )
    assert "--train_text_encoder" in cmd
    # store_true: no value follows it - the next token is the next flag, not an arg.
    assert cmd[cmd.index("--train_text_encoder") + 1].startswith("--")


def test_default_python_is_the_current_interpreter():
    cmd = trainer.build_command(
        CFG,
        script=Path("/s.py"),
        image_dir=Path("/i"),
        output_dir=Path("/o"),
        rank=16,
        resume_from=None,
    )
    assert cmd[0] == sys.executable


def test_training_env_sets_the_mps_flags():
    env = trainer.training_env({"PATH": "/usr/bin"})
    assert env["PATH"] == "/usr/bin"
    assert env["PYTORCH_ENABLE_MPS_FALLBACK"] == "1"
    assert env["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] == "0.9"  # never 0.0 - see I6
    # Never PyTorch's own 1.4 default: that is only valid against an untouched (also
    # 1.4) high watermark. Once high is lowered, low must be lowered with it or MPS
    # raises "invalid low watermark ratio" before step 1 - a real failure this fixes.
    assert env["PYTORCH_MPS_LOW_WATERMARK_RATIO"] == "0.8"
    assert env["TOKENIZERS_PARALLELISM"] == "false"


def test_training_env_threads_a_custom_high_watermark_ratio():
    env = trainer.training_env(mps_high_watermark_ratio=0.75)
    assert env["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] == "0.75"
    assert env["PYTORCH_MPS_LOW_WATERMARK_RATIO"] == "0.65"


@pytest.mark.parametrize("high", [0.1, 0.2, 0.35, 0.5, 0.65, 0.75, 0.8, 0.9, 0.95, 1.0])
def test_training_env_low_watermark_stays_below_high_across_the_config_range(high):
    """train.mps_high_watermark_ratio is validated to [0.1, 1.0] (config.py) - the low
    watermark this derives must satisfy PyTorch's low <= high invariant, and stay
    non-negative, for every value in that whole range."""
    env = trainer.training_env(mps_high_watermark_ratio=high)
    low = float(env["PYTORCH_MPS_LOW_WATERMARK_RATIO"])
    assert 0.0 <= low <= high
    assert low == pytest.approx(max(0.0, high - 0.1))


def test_training_env_low_watermark_floors_at_zero_never_goes_negative():
    env = trainer.training_env(mps_high_watermark_ratio=0.05)
    assert env["PYTORCH_MPS_LOW_WATERMARK_RATIO"] == "0.0"


def test_preflight_accepts_an_images_only_directory(tmp_path):
    image_dir, _ = _paths(tmp_path)
    (image_dir / "b.jpg").write_bytes(b"\xff\xd8")
    assert trainer.preflight_dataset(image_dir) == 2


def test_preflight_rejects_a_stray_text_file(tmp_path):
    """diffusers 0.40.0 does `Image.open(p) for p in Path(dir).iterdir()` with no suffix
    filter - a .txt or .DS_Store here aborts training before step 1."""
    image_dir, _ = _paths(tmp_path)
    (image_dir / "a.txt").write_text("caption")
    with pytest.raises(SkuaError, match=r"a\.txt"):
        trainer.preflight_dataset(image_dir)


def test_preflight_rejects_a_ds_store(tmp_path):
    image_dir, _ = _paths(tmp_path)
    (image_dir / ".DS_Store").write_bytes(b"\x00")
    with pytest.raises(SkuaError, match="DS_Store"):
        trainer.preflight_dataset(image_dir)


def test_preflight_rejects_a_subdirectory(tmp_path):
    image_dir, _ = _paths(tmp_path)
    (image_dir / "nested").mkdir()
    with pytest.raises(SkuaError, match="nested"):
        trainer.preflight_dataset(image_dir)


def test_preflight_rejects_an_empty_directory(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(SkuaError, match="no images"):
        trainer.preflight_dataset(empty)


def test_preflight_rejects_a_missing_directory(tmp_path):
    with pytest.raises(SkuaError, match="does not exist"):
        trainer.preflight_dataset(tmp_path / "nope")


# ---------------------------------------------------------------- progress


def test_parse_progress_reads_a_tqdm_bar():
    line = "Steps:  12%|#1        | 216/1800 [12:34<1:32:11,  3.49s/it, loss=0.08, lr=0.0001]"
    assert trainer.parse_progress(line) == (216, 1800)


def test_parse_progress_ignores_other_output():
    assert trainer.parse_progress("***** Running training *****") is None
    assert trainer.parse_progress("") is None


def test_parse_progress_at_the_start_and_end():
    assert trainer.parse_progress("Steps:   0%|          | 0/1800 [00:00<?, ?it/s]") == (0, 1800)
    assert trainer.parse_progress("Steps: 100%|##########| 1800/1800 [3:01:02<00:00]") == (
        1800,
        1800,
    )


# ---------------------------------------------------------------- oom


@pytest.mark.parametrize(
    "text",
    [
        "RuntimeError: MPS backend out of memory (MPS allocated: 18.00 GB, other"
        " allocations: 1.02 GB, max allowed: 18.13 GB). Tried to allocate 256.00 MB"
        " on private pool.",
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 GiB"
        " (GPU 0; 79.20 GiB total capacity)",
        "RuntimeError: Invalid buffer size: 24.00 GB",
        "Error: failed to allocate 8589934592 bytes",
    ],
)
def test_is_oom_recognises_the_real_messages(text):
    assert trainer.is_oom(text) is True


@pytest.mark.parametrize(
    "text", ["ValueError: Instance images root doesn't exists.", "loss=0.08", ""]
)
def test_is_oom_does_not_fire_on_unrelated_failures(text):
    assert trainer.is_oom(text) is False


def test_is_oom_ignores_a_benign_mid_log_mention_of_the_phrase():
    """A log line that merely mentions "out of memory" in passing - not itself an
    error line, and not the specific MPS phrase - must never trigger a rank-8 retry.
    is_oom() is anchored per-line precisely to rule this out."""
    text = (
        "Steps:  50%|#####     | 900/1800 [30:00<30:00, loss=0.09]\n"
        "accelerate.utils.memory: reducing batch size automatically to avoid running"
        " out of memory\n"
        "Steps:  51%|#####     | 918/1800 [30:30<29:30, loss=0.08]\n"
    )
    assert trainer.is_oom(text) is False


# ---------------------------------------------------------------- run manifest


def test_new_run_manifest_and_round_trip(tmp_path):
    dataset_manifest_path = _dataset_manifest(tmp_path)
    output_dir = tmp_path / "output"
    manifest = trainer.new_run_manifest(
        dataset_manifest_sha256=trainer.dataset_manifest_sha256(dataset_manifest_path),
        rank=16,
        model="stabilityai/stable-diffusion-xl-base-1.0",
        max_train_steps=1800,
        instance_prompt="char01, 1girl, long black hair, blue eyes",
        output_name="char01_lora.safetensors",
        dataset_name="char01_lora",
        learning_rate=1e-4,
        train_text_encoder=False,
    )
    trainer.write_run_manifest(output_dir, manifest)
    loaded = trainer.load_run_manifest(output_dir)
    assert loaded == manifest
    assert (output_dir / trainer.RUN_MANIFEST_FILENAME).is_file()
    assert manifest.instance_prompt == "char01, 1girl, long black hair, blue eyes"
    assert manifest.output_name == "char01_lora.safetensors"
    assert manifest.dataset_name == "char01_lora"
    assert manifest.learning_rate == 1e-4
    assert manifest.train_text_encoder is False


def test_load_run_manifest_accepts_an_older_schema_missing_new_fields(tmp_path):
    """A version-1 manifest (written before instance_prompt/output_name/dataset_name
    existed) must still load - those three fields come back as None, not a hard
    schema-version error."""
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / trainer.RUN_MANIFEST_FILENAME).write_text(
        '{"version": 1, "run_id": "x", "dataset_manifest_sha256": "x", "rank": 16,'
        ' "model": "m", "max_train_steps": 1, "created_at": "now"}',
        encoding="utf-8",
    )
    loaded = trainer.load_run_manifest(output_dir)
    assert loaded is not None
    assert loaded.instance_prompt is None
    assert loaded.output_name is None
    assert loaded.dataset_name is None


def test_load_run_manifest_returns_none_when_absent(tmp_path):
    assert trainer.load_run_manifest(tmp_path / "output") is None


def test_load_run_manifest_rejects_a_future_version(tmp_path):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / trainer.RUN_MANIFEST_FILENAME).write_text(
        '{"version": 999, "run_id": "x", "dataset_manifest_sha256": "x", "rank": 16,'
        ' "model": "m", "max_train_steps": 1, "created_at": "now"}',
        encoding="utf-8",
    )
    with pytest.raises(SkuaError, match="version"):
        trainer.load_run_manifest(output_dir)


def test_load_run_manifest_rejects_corrupt_json(tmp_path):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / trainer.RUN_MANIFEST_FILENAME).write_text("{not json", encoding="utf-8")
    with pytest.raises(SkuaError):
        trainer.load_run_manifest(output_dir)


def test_dataset_manifest_sha256_is_the_bytes_digest(tmp_path):
    path = _dataset_manifest(tmp_path, b"hello")
    assert trainer.dataset_manifest_sha256(path) == hashlib.sha256(b"hello").hexdigest()


def test_dataset_manifest_sha256_raises_a_clear_error_when_missing(tmp_path):
    with pytest.raises(SkuaError, match="manifest"):
        trainer.dataset_manifest_sha256(tmp_path / "nope.json")


# ---------------------------------------------------------------- checkpoint completeness


def test_is_complete_checkpoint_requires_all_three_markers(tmp_path):
    complete = _write_checkpoint(tmp_path, 300, complete=True)
    assert trainer._is_complete_checkpoint(complete) is True


@pytest.mark.parametrize(
    "missing", ["pytorch_lora_weights.safetensors", "optimizer.bin", "random_states_0.pkl"]
)
def test_is_complete_checkpoint_false_if_any_marker_is_missing(tmp_path, missing):
    ckpt = _write_checkpoint(tmp_path, 300, complete=True)
    (ckpt / missing).unlink()
    assert trainer._is_complete_checkpoint(ckpt) is False


def test_is_complete_checkpoint_false_if_a_marker_is_empty(tmp_path):
    ckpt = _write_checkpoint(tmp_path, 300, complete=True)
    (ckpt / "optimizer.bin").write_bytes(b"")
    assert trainer._is_complete_checkpoint(ckpt) is False


def test_newest_complete_checkpoint_is_a_non_mutating_peek(tmp_path):
    output_dir = tmp_path / "output"
    _write_checkpoint(output_dir, 300, complete=True)
    incomplete = _write_checkpoint(output_dir, 600, complete=False)
    assert trainer.newest_complete_checkpoint(output_dir) == output_dir / "checkpoint-300"
    assert incomplete.is_dir()  # nothing was quarantined by the peek


def test_newest_complete_checkpoint_is_none_when_output_dir_is_empty(tmp_path):
    assert trainer.newest_complete_checkpoint(tmp_path / "output") is None


def test_resolve_resume_checkpoint_quarantines_incomplete_and_returns_the_newest_complete(
    tmp_path,
):
    output_dir = tmp_path / "output"
    _write_checkpoint(output_dir, 300, complete=True)
    _write_checkpoint(output_dir, 600, complete=False)
    _write_checkpoint(output_dir, 900, complete=True)

    resolved = trainer.resolve_resume_checkpoint(output_dir)
    assert resolved == output_dir / "checkpoint-900"
    assert not (output_dir / "checkpoint-600").exists()
    assert (output_dir / "checkpoint-600.incomplete").is_dir()
    assert (output_dir / "checkpoint-300").is_dir()  # complete ones are untouched


def test_resolve_resume_checkpoint_raises_when_none_are_complete(tmp_path):
    output_dir = tmp_path / "output"
    _write_checkpoint(output_dir, 300, complete=False)
    with pytest.raises(SkuaError, match="no complete checkpoint"):
        trainer.resolve_resume_checkpoint(output_dir)
    assert (output_dir / "checkpoint-300.incomplete").is_dir()


def test_resolve_resume_checkpoint_raises_on_an_empty_output_dir(tmp_path):
    with pytest.raises(SkuaError, match="no complete checkpoint"):
        trainer.resolve_resume_checkpoint(tmp_path / "output")


def test_quarantine_never_overwrites_an_earlier_quarantine(tmp_path):
    output_dir = tmp_path / "output"
    _write_checkpoint(output_dir, 300, complete=False)
    (output_dir / "checkpoint-300.incomplete").mkdir()
    (output_dir / "checkpoint-300.incomplete" / "sentinel.txt").write_text("earlier")
    with pytest.raises(SkuaError):
        trainer.resolve_resume_checkpoint(output_dir)
    assert (output_dir / "checkpoint-300.incomplete" / "sentinel.txt").read_text() == "earlier"
    assert (output_dir / "checkpoint-300.incomplete-1").is_dir()


# ---------------------------------------------------------------- retry / manifest orchestration


def test_success_on_the_first_attempt_does_not_retry(tmp_path):
    image_dir, output_dir = _paths(tmp_path)
    dataset_manifest_path = _dataset_manifest(tmp_path)
    runner, seen = _fake_runner([trainer.RunOutcome(0, False, "done")])
    result = trainer.run_training(
        CFG,
        script=tmp_path / "s.py",
        image_dir=image_dir,
        output_dir=output_dir,
        dataset_manifest_path=dataset_manifest_path,
        log_path=tmp_path / "t.log",
        resume=False,
        runner=runner,
    )
    assert (result.returncode, result.attempts, result.rank, result.oom_retried) == (
        0,
        1,
        16,
        False,
    )
    assert len(seen) == 1


def test_run_training_writes_a_run_manifest_before_the_first_attempt(tmp_path):
    image_dir, output_dir = _paths(tmp_path)
    dataset_manifest_path = _dataset_manifest(tmp_path)
    runner, _seen = _fake_runner([trainer.RunOutcome(0, False, "done")])
    trainer.run_training(
        CFG,
        script=tmp_path / "s.py",
        image_dir=image_dir,
        output_dir=output_dir,
        dataset_manifest_path=dataset_manifest_path,
        log_path=tmp_path / "t.log",
        resume=False,
        runner=runner,
    )
    manifest = trainer.load_run_manifest(output_dir)
    assert manifest is not None
    assert manifest.rank == 16
    assert manifest.model == CFG.base_model
    assert manifest.max_train_steps == CFG.max_train_steps
    assert manifest.dataset_manifest_sha256 == trainer.dataset_manifest_sha256(
        dataset_manifest_path
    )


def test_run_training_refuses_a_non_resume_launch_over_existing_checkpoints(tmp_path):
    """C1: never silently train over old state - the operator must pass --resume or
    archive output/ themselves."""
    image_dir, output_dir = _paths(tmp_path)
    dataset_manifest_path = _dataset_manifest(tmp_path)
    _write_checkpoint(output_dir, 300, complete=True)
    runner, seen = _fake_runner([trainer.RunOutcome(0, False, "done")])
    with pytest.raises(SkuaError, match="--resume"):
        trainer.run_training(
            CFG,
            script=tmp_path / "s.py",
            image_dir=image_dir,
            output_dir=output_dir,
            dataset_manifest_path=dataset_manifest_path,
            log_path=tmp_path / "t.log",
            resume=False,
            runner=runner,
        )
    assert seen == []


def test_run_training_resume_requires_an_existing_run_manifest(tmp_path):
    image_dir, output_dir = _paths(tmp_path)
    dataset_manifest_path = _dataset_manifest(tmp_path)
    _write_checkpoint(output_dir, 300, complete=True)  # a checkpoint, but no manifest
    runner, seen = _fake_runner([trainer.RunOutcome(0, False, "done")])
    with pytest.raises(SkuaError, match="run_manifest"):
        trainer.run_training(
            CFG,
            script=tmp_path / "s.py",
            image_dir=image_dir,
            output_dir=output_dir,
            dataset_manifest_path=dataset_manifest_path,
            log_path=tmp_path / "t.log",
            resume=True,
            runner=runner,
        )
    assert seen == []


def test_run_training_resume_refuses_a_dataset_hash_mismatch(tmp_path):
    image_dir, output_dir = _paths(tmp_path)
    dataset_manifest_path = _dataset_manifest(tmp_path, b'{"count": 1}')
    _write_checkpoint(output_dir, 300, complete=True)
    _write_manifest(output_dir, dataset_manifest_path)
    dataset_manifest_path.write_bytes(b'{"count": 2}')  # dataset changed after the manifest

    runner, seen = _fake_runner([trainer.RunOutcome(0, False, "done")])
    with pytest.raises(SkuaError, match="dataset_manifest_sha256"):
        trainer.run_training(
            CFG,
            script=tmp_path / "s.py",
            image_dir=image_dir,
            output_dir=output_dir,
            dataset_manifest_path=dataset_manifest_path,
            log_path=tmp_path / "t.log",
            resume=True,
            runner=runner,
        )
    assert seen == []


def test_run_training_resume_refuses_a_base_model_mismatch(tmp_path):
    image_dir, output_dir = _paths(tmp_path)
    dataset_manifest_path = _dataset_manifest(tmp_path)
    _write_checkpoint(output_dir, 300, complete=True)
    _write_manifest(output_dir, dataset_manifest_path, model="a-different/model")

    runner, seen = _fake_runner([trainer.RunOutcome(0, False, "done")])
    with pytest.raises(SkuaError, match="model"):
        trainer.run_training(
            CFG,
            script=tmp_path / "s.py",
            image_dir=image_dir,
            output_dir=output_dir,
            dataset_manifest_path=dataset_manifest_path,
            log_path=tmp_path / "t.log",
            resume=True,
            runner=runner,
        )
    assert seen == []


def test_run_training_resume_refuses_a_max_train_steps_mismatch(tmp_path):
    image_dir, output_dir = _paths(tmp_path)
    dataset_manifest_path = _dataset_manifest(tmp_path)
    _write_checkpoint(output_dir, 300, complete=True)
    _write_manifest(output_dir, dataset_manifest_path, max_train_steps=999)

    runner, seen = _fake_runner([trainer.RunOutcome(0, False, "done")])
    with pytest.raises(SkuaError, match="max_train_steps"):
        trainer.run_training(
            CFG,
            script=tmp_path / "s.py",
            image_dir=image_dir,
            output_dir=output_dir,
            dataset_manifest_path=dataset_manifest_path,
            log_path=tmp_path / "t.log",
            resume=True,
            runner=runner,
        )
    assert seen == []


def test_run_training_resume_refuses_a_learning_rate_mismatch(tmp_path):
    image_dir, output_dir = _paths(tmp_path)
    dataset_manifest_path = _dataset_manifest(tmp_path)
    _write_checkpoint(output_dir, 300, complete=True)
    _write_manifest(output_dir, dataset_manifest_path, learning_rate=5e-5)

    runner, seen = _fake_runner([trainer.RunOutcome(0, False, "done")])
    with pytest.raises(SkuaError, match="learning_rate"):
        trainer.run_training(
            CFG,  # CFG.learning_rate == 1e-4
            script=tmp_path / "s.py",
            image_dir=image_dir,
            output_dir=output_dir,
            dataset_manifest_path=dataset_manifest_path,
            log_path=tmp_path / "t.log",
            resume=True,
            runner=runner,
        )
    assert seen == []


def test_run_training_resume_refuses_a_train_text_encoder_mismatch(tmp_path):
    image_dir, output_dir = _paths(tmp_path)
    dataset_manifest_path = _dataset_manifest(tmp_path)
    _write_checkpoint(output_dir, 300, complete=True)
    _write_manifest(output_dir, dataset_manifest_path, train_text_encoder=True)

    runner, seen = _fake_runner([trainer.RunOutcome(0, False, "done")])
    with pytest.raises(SkuaError, match="train_text_encoder"):
        trainer.run_training(
            CFG,  # CFG.train_text_encoder is False
            script=tmp_path / "s.py",
            image_dir=image_dir,
            output_dir=output_dir,
            dataset_manifest_path=dataset_manifest_path,
            log_path=tmp_path / "t.log",
            resume=True,
            runner=runner,
        )
    assert seen == []


def test_run_training_resume_succeeds_when_learning_rate_and_train_text_encoder_match(
    tmp_path,
):
    image_dir, output_dir = _paths(tmp_path)
    dataset_manifest_path = _dataset_manifest(tmp_path)
    _write_checkpoint(output_dir, 300, complete=True)
    _write_manifest(
        output_dir,
        dataset_manifest_path,
        learning_rate=CFG.learning_rate,
        train_text_encoder=CFG.train_text_encoder,
    )

    runner, seen = _fake_runner([trainer.RunOutcome(0, False, "done")])
    result = trainer.run_training(
        CFG,
        script=tmp_path / "s.py",
        image_dir=image_dir,
        output_dir=output_dir,
        dataset_manifest_path=dataset_manifest_path,
        log_path=tmp_path / "t.log",
        resume=True,
        runner=runner,
    )
    assert result.returncode == 0
    assert len(seen) == 1


def test_run_training_resume_refuses_an_instance_prompt_mismatch(tmp_path):
    image_dir, output_dir = _paths(tmp_path)
    dataset_manifest_path = _dataset_manifest(tmp_path)
    _write_checkpoint(output_dir, 300, complete=True)
    _write_manifest(output_dir, dataset_manifest_path, instance_prompt="a different prompt")

    runner, seen = _fake_runner([trainer.RunOutcome(0, False, "done")])
    with pytest.raises(SkuaError, match="instance_prompt"):
        trainer.run_training(
            CFG,
            script=tmp_path / "s.py",
            image_dir=image_dir,
            output_dir=output_dir,
            dataset_manifest_path=dataset_manifest_path,
            log_path=tmp_path / "t.log",
            resume=True,
            runner=runner,
        )
    assert seen == []


def _write_raw_manifest_json(output_dir: Path, **fields: object) -> None:
    """A hand-built `run_manifest.json` - used to simulate a genuine version-1 file
    that predates `instance_prompt`/`output_name`/`dataset_name` (those keys simply
    absent, not present-and-null), which `new_run_manifest`/`_write_manifest` can no
    longer produce now that every caller always supplies them."""
    import json as _json

    output_dir.mkdir(parents=True, exist_ok=True)
    base = {
        "version": 1,
        "run_id": "x",
        "dataset_manifest_sha256": "x",
        "rank": 16,
        "model": CFG.base_model,
        "max_train_steps": CFG.max_train_steps,
        "created_at": "now",
    }
    base.update(fields)
    (output_dir / trainer.RUN_MANIFEST_FILENAME).write_text(_json.dumps(base), encoding="utf-8")


class _LogSpy:
    """Records `log.warning(event, **kwargs)` calls without touching structlog's own
    (unconfigured-in-tests, stdout-writing) output - there is no existing caplog-style
    integration for structlog in this test suite, so this stands in as one, scoped to
    a single test via `monkeypatch.setattr(trainer, "log", ...)`."""

    def __init__(self) -> None:
        self.warnings: list[tuple[str, dict[str, object]]] = []

    def warning(self, event: str, **kwargs: object) -> None:
        self.warnings.append((event, kwargs))

    def info(self, event: str, **kwargs: object) -> None:
        pass


def test_run_training_resume_with_an_absent_instance_prompt_warns_and_proceeds(
    tmp_path, monkeypatch
):
    """A manifest with `instance_prompt` absent (but `learning_rate`/
    `train_text_encoder` present and matching) is "cannot verify [instance_prompt]",
    not "mismatched" - --resume must still proceed, just with a warning. See
    `test_run_training_resume_refuses_a_genuinely_old_v1_manifest_missing_learning_rate`
    for the contrasting case: an absent learning_rate/train_text_encoder (a REAL
    version-1 manifest, predating schema v3 entirely) hard-refuses instead."""
    image_dir, output_dir = _paths(tmp_path)
    dataset_manifest_path = _dataset_manifest(tmp_path)
    _write_checkpoint(output_dir, 300, complete=True)
    _write_raw_manifest_json(
        output_dir,
        dataset_manifest_sha256=trainer.dataset_manifest_sha256(dataset_manifest_path),
        rank=16,
        learning_rate=CFG.learning_rate,
        train_text_encoder=CFG.train_text_encoder,
    )
    spy = _LogSpy()
    monkeypatch.setattr(trainer, "log", spy)

    runner, seen = _fake_runner([trainer.RunOutcome(0, False, "done")])
    result = trainer.run_training(
        CFG,
        script=tmp_path / "s.py",
        image_dir=image_dir,
        output_dir=output_dir,
        dataset_manifest_path=dataset_manifest_path,
        log_path=tmp_path / "t.log",
        resume=True,
        runner=runner,
    )
    assert result.returncode == 0
    assert len(seen) == 1
    assert any("instance_prompt" in event for event, _ in spy.warnings)


def test_run_training_resume_refuses_a_genuinely_old_v1_manifest_missing_learning_rate(
    tmp_path,
):
    """Unlike `instance_prompt`, an absent `learning_rate` is never treated as
    "unverifiable, proceed anyway" - a genuine version-1 manifest (predating schema v3
    entirely, `learning_rate`/`train_text_encoder` keys simply never written) hard-
    refuses --resume exactly like a real mismatch would."""
    image_dir, output_dir = _paths(tmp_path)
    dataset_manifest_path = _dataset_manifest(tmp_path)
    _write_checkpoint(output_dir, 300, complete=True)
    _write_raw_manifest_json(
        output_dir,
        dataset_manifest_sha256=trainer.dataset_manifest_sha256(dataset_manifest_path),
        rank=16,
    )
    runner, seen = _fake_runner([trainer.RunOutcome(0, False, "done")])
    with pytest.raises(SkuaError, match="learning_rate"):
        trainer.run_training(
            CFG,
            script=tmp_path / "s.py",
            image_dir=image_dir,
            output_dir=output_dir,
            dataset_manifest_path=dataset_manifest_path,
            log_path=tmp_path / "t.log",
            resume=True,
            runner=runner,
        )
    assert seen == []


def test_run_training_resume_rank_comes_from_the_manifest_not_cfg(tmp_path):
    """C2: cfg.rank is 16, but a prior OOM fallback left the manifest (and the only
    complete checkpoint) at rank 8 - the resumed run must launch at 8, not 16."""
    image_dir, output_dir = _paths(tmp_path)
    dataset_manifest_path = _dataset_manifest(tmp_path)
    _write_checkpoint(output_dir, 300, complete=True)
    _write_manifest(output_dir, dataset_manifest_path, rank=8)

    runner, seen = _fake_runner([trainer.RunOutcome(0, False, "done")])
    result = trainer.run_training(
        CFG,
        script=tmp_path / "s.py",
        image_dir=image_dir,
        output_dir=output_dir,
        dataset_manifest_path=dataset_manifest_path,
        log_path=tmp_path / "t.log",
        resume=True,
        runner=runner,
    )
    assert result.rank == 8
    assert seen[0][seen[0].index("--rank") + 1] == "8"


def test_run_training_resume_warns_when_cfg_rank_disagrees_with_the_manifest(tmp_path, monkeypatch):
    """cfg.rank (which already carries a --rank CLI override indistinguishably from a
    config-file value) disagreeing with the manifest's rank on --resume is not refused
    - a rank change can't apply mid-resume - but it must not be silently ignored either.
    """
    image_dir, output_dir = _paths(tmp_path)
    dataset_manifest_path = _dataset_manifest(tmp_path)
    _write_checkpoint(output_dir, 300, complete=True)
    _write_manifest(output_dir, dataset_manifest_path, rank=8)
    spy = _LogSpy()
    monkeypatch.setattr(trainer, "log", spy)

    runner, _seen = _fake_runner([trainer.RunOutcome(0, False, "done")])
    result = trainer.run_training(
        CFG,  # CFG.rank == 16, the manifest says 8
        script=tmp_path / "s.py",
        image_dir=image_dir,
        output_dir=output_dir,
        dataset_manifest_path=dataset_manifest_path,
        log_path=tmp_path / "t.log",
        resume=True,
        runner=runner,
    )
    assert result.rank == 8  # the manifest still wins
    assert any(
        kwargs.get("requested_rank") == 16 and kwargs.get("manifest_rank") == 8
        for _event, kwargs in spy.warnings
    )


def test_run_training_resume_does_not_warn_when_cfg_rank_matches_the_manifest(
    tmp_path, monkeypatch
):
    image_dir, output_dir = _paths(tmp_path)
    dataset_manifest_path = _dataset_manifest(tmp_path)
    _write_checkpoint(output_dir, 300, complete=True)
    _write_manifest(output_dir, dataset_manifest_path, rank=CFG.rank)
    spy = _LogSpy()
    monkeypatch.setattr(trainer, "log", spy)

    runner, _seen = _fake_runner([trainer.RunOutcome(0, False, "done")])
    trainer.run_training(
        CFG,
        script=tmp_path / "s.py",
        image_dir=image_dir,
        output_dir=output_dir,
        dataset_manifest_path=dataset_manifest_path,
        log_path=tmp_path / "t.log",
        resume=True,
        runner=runner,
    )
    assert not any("rank" in event and "resume" in event for event, _ in spy.warnings)


def test_fresh_run_records_instance_prompt_output_name_and_dataset_name(tmp_path):
    """The non-resume manifest-write path (`run_training`'s `else` branch) must
    populate all three new fields from `cfg` - `dataset_name` in particular is
    recovered from `output_dir.parent.name`, matching how the CLI actually builds
    `output_dir` (`dataset_root(data_root, dataset_name) / "output"`)."""
    image_dir = tmp_path / "img"
    image_dir.mkdir()
    (image_dir / "a.png").write_bytes(b"\x89PNG")
    output_dir = tmp_path / "train" / "my_external_style" / "output"
    dataset_manifest_path = _dataset_manifest(tmp_path)

    runner, _seen = _fake_runner([trainer.RunOutcome(0, False, "done")])
    trainer.run_training(
        CFG,
        script=tmp_path / "s.py",
        image_dir=image_dir,
        output_dir=output_dir,
        dataset_manifest_path=dataset_manifest_path,
        log_path=tmp_path / "t.log",
        resume=False,
        runner=runner,
    )
    manifest = trainer.load_run_manifest(output_dir)
    assert manifest is not None
    assert manifest.instance_prompt == CFG.instance_prompt
    assert manifest.output_name == CFG.lora_output_name
    assert manifest.dataset_name == "my_external_style"


def test_run_training_resume_passes_the_newest_complete_checkpoint_explicitly(tmp_path):
    image_dir, output_dir = _paths(tmp_path)
    dataset_manifest_path = _dataset_manifest(tmp_path)
    _write_checkpoint(output_dir, 300, complete=True)
    _write_checkpoint(output_dir, 600, complete=False)
    _write_checkpoint(output_dir, 900, complete=True)
    _write_manifest(output_dir, dataset_manifest_path, rank=16)

    runner, seen = _fake_runner([trainer.RunOutcome(0, False, "done")])
    trainer.run_training(
        CFG,
        script=tmp_path / "s.py",
        image_dir=image_dir,
        output_dir=output_dir,
        dataset_manifest_path=dataset_manifest_path,
        log_path=tmp_path / "t.log",
        resume=True,
        runner=runner,
    )
    idx = seen[0].index("--resume_from_checkpoint")
    assert seen[0][idx + 1] == str(output_dir / "checkpoint-900")
    assert not (output_dir / "checkpoint-600").exists()
    # The quarantined checkpoint is gone too: this run succeeded, so
    # run_training deletes checkpoint-*.incomplete* on the way out (see the
    # "delete quarantines on success" tests below).
    assert not (output_dir / "checkpoint-600.incomplete").exists()


def test_run_training_resume_requires_a_complete_checkpoint(tmp_path):
    image_dir, output_dir = _paths(tmp_path)
    dataset_manifest_path = _dataset_manifest(tmp_path)
    _write_checkpoint(output_dir, 300, complete=False)
    _write_manifest(output_dir, dataset_manifest_path)

    runner, seen = _fake_runner([trainer.RunOutcome(0, False, "done")])
    with pytest.raises(SkuaError, match="no complete checkpoint"):
        trainer.run_training(
            CFG,
            script=tmp_path / "s.py",
            image_dir=image_dir,
            output_dir=output_dir,
            dataset_manifest_path=dataset_manifest_path,
            log_path=tmp_path / "t.log",
            resume=True,
            runner=runner,
        )
    assert seen == []


# ---------------------------------------------------------------- quarantine cleanup


def test_delete_quarantined_checkpoints_removes_incomplete_dirs_and_counts_them(tmp_path):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / "checkpoint-300.incomplete").mkdir()
    (output_dir / "checkpoint-600.incomplete-1").mkdir()
    _write_checkpoint(output_dir, 900, complete=True)  # untouched: complete, not quarantined

    removed = trainer._delete_quarantined_checkpoints(output_dir)

    assert removed == 2
    assert not (output_dir / "checkpoint-300.incomplete").exists()
    assert not (output_dir / "checkpoint-600.incomplete-1").exists()
    assert (output_dir / "checkpoint-900").is_dir()


def test_delete_quarantined_checkpoints_is_a_no_op_when_none_exist(tmp_path):
    output_dir = tmp_path / "output"
    _write_checkpoint(output_dir, 300, complete=True)
    assert trainer._delete_quarantined_checkpoints(output_dir) == 0
    assert (output_dir / "checkpoint-300").is_dir()


def test_delete_quarantined_checkpoints_on_a_missing_dir_is_a_no_op(tmp_path):
    assert trainer._delete_quarantined_checkpoints(tmp_path / "nope") == 0


def test_run_training_deletes_quarantined_checkpoints_after_a_successful_run(tmp_path):
    image_dir, output_dir = _paths(tmp_path)
    dataset_manifest_path = _dataset_manifest(tmp_path)
    _write_checkpoint(output_dir, 300, complete=True)
    _write_checkpoint(output_dir, 600, complete=False)
    _write_manifest(output_dir, dataset_manifest_path, rank=16)

    runner, _seen = _fake_runner([trainer.RunOutcome(0, False, "done")])
    trainer.run_training(
        CFG,
        script=tmp_path / "s.py",
        image_dir=image_dir,
        output_dir=output_dir,
        dataset_manifest_path=dataset_manifest_path,
        log_path=tmp_path / "t.log",
        resume=True,
        runner=runner,
    )
    # checkpoint-600 was quarantined by the resume (only checkpoint-300 was complete),
    # then deleted once the run went on to succeed.
    assert not (output_dir / "checkpoint-600.incomplete").exists()
    assert (output_dir / "checkpoint-300").is_dir()  # the complete one is untouched


def test_run_training_keeps_quarantined_checkpoints_after_a_failed_run(tmp_path):
    """A run that is still failing/retrying might need a postmortem on the checkpoint
    accelerate never finished writing - only success clears them out."""
    image_dir, output_dir = _paths(tmp_path)
    dataset_manifest_path = _dataset_manifest(tmp_path)
    _write_checkpoint(output_dir, 300, complete=True)
    _write_checkpoint(output_dir, 600, complete=False)
    _write_manifest(output_dir, dataset_manifest_path, rank=16)

    runner, _seen = _fake_runner([trainer.RunOutcome(1, False, "ValueError: bad prompt")])
    trainer.run_training(
        CFG,
        script=tmp_path / "s.py",
        image_dir=image_dir,
        output_dir=output_dir,
        dataset_manifest_path=dataset_manifest_path,
        log_path=tmp_path / "t.log",
        resume=True,
        runner=runner,
    )
    assert (output_dir / "checkpoint-600.incomplete").is_dir()


def _fake_runner(outcomes):
    seen: list[list[str]] = []

    def runner(cmd, env, log_path):
        seen.append(list(cmd))
        return outcomes[len(seen) - 1]

    return runner, seen


def test_oom_retries_once_at_the_fallback_rank(tmp_path, monkeypatch):
    monkeypatch.setattr(trainer, "_oom_timestamp", lambda: "20260101000000")
    image_dir, output_dir = _paths(tmp_path)
    dataset_manifest_path = _dataset_manifest(tmp_path)
    _write_checkpoint(output_dir, 300, complete=True)
    _write_manifest(output_dir, dataset_manifest_path, rank=16)

    runner, seen = _fake_runner(
        [
            trainer.RunOutcome(1, True, "MPS backend out of memory"),
            trainer.RunOutcome(0, False, "ok"),
        ]
    )
    result = trainer.run_training(
        CFG,
        script=tmp_path / "s.py",
        image_dir=image_dir,
        output_dir=output_dir,
        dataset_manifest_path=dataset_manifest_path,
        log_path=tmp_path / "t.log",
        resume=True,
        runner=runner,
    )
    assert (result.returncode, result.attempts, result.rank, result.oom_retried) == (0, 2, 8, True)
    assert seen[0][seen[0].index("--rank") + 1] == "16"
    assert seen[1][seen[1].index("--rank") + 1] == "8"
    # A rank change invalidates every checkpoint: the retry must NOT resume, and the
    # rank-16 output must be moved aside rather than mixed into the rank-8 run.
    assert "--resume_from_checkpoint" not in seen[1]
    assert not (output_dir / "checkpoint-300").exists()
    expected_salvage = output_dir.parent / f"{output_dir.name}.oom-rank16-20260101000000"
    assert expected_salvage.is_dir()
    assert result.oom_salvage_dir == expected_salvage
    # I1: the manifest is rewritten to rank=8 BEFORE the fallback attempt launches, so a
    # wrapper process killed mid-fallback still resumes at rank 8 next time.
    fallback_manifest = trainer.load_run_manifest(output_dir)
    assert fallback_manifest is not None
    assert fallback_manifest.rank == 8


def test_oom_salvage_never_deletes_an_earlier_one_and_appends_a_counter_on_collision(
    tmp_path, monkeypatch
):
    """A previous OOM salvage - hours of compute - must never be overwritten or
    deleted, even if this run's timestamp collides with it exactly."""
    monkeypatch.setattr(trainer, "_oom_timestamp", lambda: "20260101000000")
    image_dir, output_dir = _paths(tmp_path)
    dataset_manifest_path = _dataset_manifest(tmp_path)
    output_dir.mkdir()
    existing_salvage = output_dir.parent / f"{output_dir.name}.oom-rank16-20260101000000"
    existing_salvage.mkdir()
    (existing_salvage / "sentinel.txt").write_text("earlier salvage - must survive")

    runner, seen = _fake_runner(
        [
            trainer.RunOutcome(1, True, "MPS backend out of memory"),
            trainer.RunOutcome(0, False, "ok"),
        ]
    )
    result = trainer.run_training(
        CFG,
        script=tmp_path / "s.py",
        image_dir=image_dir,
        output_dir=output_dir,
        dataset_manifest_path=dataset_manifest_path,
        log_path=tmp_path / "t.log",
        resume=False,
        runner=runner,
    )
    assert result.returncode == 0
    assert len(seen) == 2
    assert (existing_salvage / "sentinel.txt").read_text() == "earlier salvage - must survive"
    expected = output_dir.parent / f"{output_dir.name}.oom-rank16-20260101000000-1"
    assert expected.is_dir()
    assert result.oom_salvage_dir == expected


def test_oom_is_not_retried_more_than_once(tmp_path):
    image_dir, output_dir = _paths(tmp_path)
    dataset_manifest_path = _dataset_manifest(tmp_path)
    runner, seen = _fake_runner(
        [trainer.RunOutcome(1, True, "out of memory"), trainer.RunOutcome(1, True, "out of memory")]
    )
    result = trainer.run_training(
        CFG,
        script=tmp_path / "s.py",
        image_dir=image_dir,
        output_dir=output_dir,
        dataset_manifest_path=dataset_manifest_path,
        log_path=tmp_path / "t.log",
        resume=False,
        runner=runner,
    )
    assert (result.returncode, result.attempts, result.rank) == (1, 2, 8)
    assert len(seen) == 2


def test_a_non_oom_failure_is_not_retried(tmp_path):
    image_dir, output_dir = _paths(tmp_path)
    dataset_manifest_path = _dataset_manifest(tmp_path)
    runner, seen = _fake_runner([trainer.RunOutcome(1, False, "ValueError: bad prompt")])
    result = trainer.run_training(
        CFG,
        script=tmp_path / "s.py",
        image_dir=image_dir,
        output_dir=output_dir,
        dataset_manifest_path=dataset_manifest_path,
        log_path=tmp_path / "t.log",
        resume=False,
        runner=runner,
    )
    assert (result.returncode, result.attempts) == (1, 1)
    assert len(seen) == 1


def test_no_retry_when_rank_already_equals_the_fallback(tmp_path):
    image_dir, output_dir = _paths(tmp_path)
    dataset_manifest_path = _dataset_manifest(tmp_path)
    cfg = CFG.model_copy(update={"rank": 8})
    runner, _seen = _fake_runner([trainer.RunOutcome(1, True, "out of memory")])
    result = trainer.run_training(
        cfg,
        script=tmp_path / "s.py",
        image_dir=image_dir,
        output_dir=output_dir,
        dataset_manifest_path=dataset_manifest_path,
        log_path=tmp_path / "t.log",
        resume=False,
        runner=runner,
    )
    assert (result.attempts, result.rank) == (1, 8)


def test_run_training_preflights_before_launching(tmp_path):
    image_dir = tmp_path / "img"
    image_dir.mkdir()
    (image_dir / "a.txt").write_text("x")
    runner, seen = _fake_runner([trainer.RunOutcome(0, False, "")])
    with pytest.raises(SkuaError, match=r"a\.txt"):
        trainer.run_training(
            CFG,
            script=tmp_path / "s.py",
            image_dir=image_dir,
            output_dir=tmp_path / "o",
            dataset_manifest_path=tmp_path / "manifest.json",  # never read: preflight fails first
            log_path=tmp_path / "t.log",
            resume=False,
            runner=runner,
        )
    assert seen == []


# ---------------------------------------------------------------- subprocess runner


def test_subprocess_runner_tees_stdout_and_stderr_and_detects_oom(tmp_path):
    script = tmp_path / "emit.py"
    script.write_text(
        "import sys\n"
        "print('to stdout')\n"
        "sys.stderr.write('Steps:  50%|#####     | 900/1800 [00:01<00:01]\\r')\n"
        "sys.stderr.write('RuntimeError: MPS backend out of memory\\n')\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    log = tmp_path / "train.log"
    seen: list[tuple[int, int]] = []
    outcome = trainer.subprocess_runner(
        [sys.executable, str(script)],
        trainer.training_env(),
        log,
        on_progress=lambda done, total: seen.append((done, total)),
    )
    assert outcome.returncode == 1
    assert outcome.oom is True
    text = log.read_text(encoding="utf-8")
    assert "to stdout" in text and "MPS backend out of memory" in text
    assert (900, 1800) in seen


def test_subprocess_runner_appends_across_runs(tmp_path):
    script = tmp_path / "ok.py"
    script.write_text("print('run')\n", encoding="utf-8")
    log = tmp_path / "train.log"
    trainer.subprocess_runner([sys.executable, str(script)], trainer.training_env(), log)
    trainer.subprocess_runner([sys.executable, str(script)], trainer.training_env(), log)
    assert log.read_text(encoding="utf-8").count("run") == 2


# ---------------------------------------------------------------- publish


def test_publish_prefers_the_kohya_file(tmp_path):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / "pytorch_lora_weights.safetensors").write_bytes(b"diffusers")
    (output_dir / "pytorch_lora_weights_kohya.safetensors").write_bytes(b"kohya")
    dest = tmp_path / "loras"
    dest.mkdir()
    path = trainer.publish_lora(output_dir, dest, "char01_lora.safetensors")
    assert path == dest / "char01_lora.safetensors"
    assert path.read_bytes() == b"kohya"


def test_publish_overwrites_the_existing_placeholder(tmp_path):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / "pytorch_lora_weights_kohya.safetensors").write_bytes(b"kohya")
    dest = tmp_path / "loras"
    dest.mkdir()
    (dest / "char01_lora.safetensors").write_bytes(b"")  # the 0-byte dummy
    path = trainer.publish_lora(output_dir, dest, "char01_lora.safetensors")
    assert path.read_bytes() == b"kohya"


def test_publish_converts_when_only_the_diffusers_file_exists(tmp_path, monkeypatch):
    converted: list[tuple[Path, Path]] = []
    monkeypatch.setattr(
        trainer,
        "convert_to_kohya",
        lambda src, dst: (converted.append((src, dst)), dst.write_bytes(b"converted"))[1],
    )
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / "pytorch_lora_weights.safetensors").write_bytes(b"diffusers")
    dest = tmp_path / "loras"
    dest.mkdir()
    path = trainer.publish_lora(output_dir, dest, "char01_lora.safetensors")
    assert path.read_bytes() == b"converted"
    assert converted[0][0] == output_dir / "pytorch_lora_weights.safetensors"


def test_publish_a_named_checkpoint_converts(tmp_path, monkeypatch):
    monkeypatch.setattr(trainer, "convert_to_kohya", lambda src, dst: dst.write_bytes(b"ckpt"))
    output_dir = tmp_path / "output"
    (output_dir / "checkpoint-600").mkdir(parents=True)
    (output_dir / "checkpoint-600" / "pytorch_lora_weights.safetensors").write_bytes(b"x")
    dest = tmp_path / "loras"
    dest.mkdir()
    path = trainer.publish_lora(output_dir, dest, "char01_ckpt600.safetensors", checkpoint=600)
    assert path.read_bytes() == b"ckpt"


def test_publish_reports_a_missing_checkpoint_clearly(tmp_path):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    dest = tmp_path / "loras"
    dest.mkdir()
    with pytest.raises(SkuaError, match="checkpoint-900"):
        trainer.publish_lora(output_dir, dest, "x.safetensors", checkpoint=900)


def test_publish_reports_a_missing_destination_directory(tmp_path):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / "pytorch_lora_weights_kohya.safetensors").write_bytes(b"k")
    with pytest.raises(SkuaError, match="comfy_loras_dir"):
        trainer.publish_lora(output_dir, tmp_path / "nope", "x.safetensors")


# ---------------------------------------------------------------- cli dry-run


def test_lora_train_dry_run_prints_the_full_command(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from skua.cli import app
    from skua.train import _deps

    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "loras").mkdir(parents=True)
    monkeypatch.setattr(_deps, "TRAIN_MODULES", ())
    root = tmp_path / "data" / "train" / "char01_lora"
    image_dir = root / "current" / "img"
    image_dir.mkdir(parents=True)
    (image_dir / "a.png").write_bytes(b"\x89PNG")
    (root / "current" / "manifest.json").write_text('{"count": 1}', encoding="utf-8")
    monkeypatch.setattr(trainer, "resolve_script", lambda root: Path("/cached/train.py"))

    result = CliRunner().invoke(app, ["lora", "train", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "comfy_loras_dir:" in result.output
    assert "accelerate.commands.launch" in result.output
    assert "--instance_prompt 'char01, 1girl, long black hair, blue eyes'" in result.output
    assert "--rank 16" in result.output
    assert "--output_kohya_format" in result.output
    assert "--resume_from_checkpoint" not in result.output
    assert "PYTORCH_ENABLE_MPS_FALLBACK=1" in result.output
    assert "PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.9" in result.output
    assert "lora_train.log" in result.output


def test_lora_train_dry_run_with_resume(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from skua.cli import app
    from skua.train import _deps

    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "loras").mkdir(parents=True)
    monkeypatch.setattr(_deps, "TRAIN_MODULES", ())
    root = tmp_path / "data" / "train" / "char01_lora"
    image_dir = root / "current" / "img"
    image_dir.mkdir(parents=True)
    (image_dir / "a.png").write_bytes(b"\x89PNG")
    (root / "current" / "manifest.json").write_text('{"count": 1}', encoding="utf-8")
    _write_checkpoint(root / "output", 300, complete=True)
    monkeypatch.setattr(trainer, "resolve_script", lambda root: Path("/cached/train.py"))

    result = CliRunner().invoke(app, ["lora", "train", "--dry-run", "--resume"])
    assert result.exit_code == 0, result.output
    # `paths.data_root` defaults to the relative "./data", so the command (built from
    # cwd, which monkeypatch.chdir set to tmp_path) prints the relative form.
    expected = Path("data") / "train" / "char01_lora" / "output" / "checkpoint-300"
    assert f"--resume_from_checkpoint {expected}" in result.output
    assert "--resume_from_checkpoint latest" not in result.output


def test_lora_train_dry_run_with_resume_and_no_checkpoint_is_a_clear_error(tmp_path, monkeypatch):
    """--dry-run never mutates the filesystem (no quarantining), but it still refuses
    to pretend a resume is possible when there is nothing to resume from."""
    from typer.testing import CliRunner

    from skua.cli import app
    from skua.train import _deps

    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "loras").mkdir(parents=True)
    monkeypatch.setattr(_deps, "TRAIN_MODULES", ())
    root = tmp_path / "data" / "train" / "char01_lora"
    image_dir = root / "current" / "img"
    image_dir.mkdir(parents=True)
    (image_dir / "a.png").write_bytes(b"\x89PNG")
    (root / "current" / "manifest.json").write_text('{"count": 1}', encoding="utf-8")
    monkeypatch.setattr(trainer, "resolve_script", lambda root: Path("/cached/train.py"))

    result = CliRunner().invoke(app, ["lora", "train", "--dry-run", "--resume"])
    assert result.exit_code == 1
    assert "no complete checkpoint" in result.output


def test_lora_train_without_a_dataset_is_a_single_line_error(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from skua.cli import app
    from skua.train import _deps

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(_deps, "TRAIN_MODULES", ())
    result = CliRunner().invoke(app, ["lora", "train", "--dry-run"])
    assert result.exit_code == 1
    assert "does not exist" in result.output
    assert "Traceback" not in result.output


def test_lora_train_without_a_dataset_manifest_is_a_single_line_error(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from skua.cli import app
    from skua.train import _deps

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(_deps, "TRAIN_MODULES", ())
    image_dir = tmp_path / "data" / "train" / "char01_lora" / "current" / "img"
    image_dir.mkdir(parents=True)
    (image_dir / "a.png").write_bytes(b"\x89PNG")
    monkeypatch.setattr(trainer, "resolve_script", lambda root: Path("/cached/train.py"))

    result = CliRunner().invoke(app, ["lora", "train", "--dry-run"])
    assert result.exit_code == 1
    assert "no training manifest" in result.output
    assert "pipeline dataset build" in result.output
    assert "Traceback" not in result.output


def test_lora_train_rejects_a_missing_comfy_loras_dir_before_printing_anything(
    tmp_path, monkeypatch
):
    """A misconfigured publish destination must fail fast, in --dry-run too - not
    twelve hours later when `publish_lora` is the first thing to notice."""
    from typer.testing import CliRunner

    from skua.cli import app
    from skua.train import _deps

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(_deps, "TRAIN_MODULES", ())
    root = tmp_path / "data" / "train" / "char01_lora"
    image_dir = root / "current" / "img"
    image_dir.mkdir(parents=True)
    (image_dir / "a.png").write_bytes(b"\x89PNG")
    (root / "current" / "manifest.json").write_text('{"count": 1}', encoding="utf-8")
    monkeypatch.setattr(trainer, "resolve_script", lambda root: Path("/cached/train.py"))

    config_file = tmp_path / "skua.toml"
    config_file.write_text(
        '[train]\ncomfy_loras_dir = "/definitely/not/a/real/loras/dir"\n', encoding="utf-8"
    )

    result = CliRunner().invoke(app, ["lora", "train", "--dry-run", "--config", str(config_file)])
    assert result.exit_code == 1
    assert "comfy_loras_dir" in result.output
    assert "does not exist" in result.output
    assert "accelerate.commands.launch" not in result.output
    assert "Traceback" not in result.output


def test_lora_train_prints_the_log_tail_and_a_clear_error_on_failure(tmp_path, monkeypatch):
    """On a real failure, an operator staring at a terminal after a long run needs the
    reason on screen, not just "see the log" - the runner's own last few lines."""
    from typer.testing import CliRunner

    from skua.cli import app
    from skua.train import _deps

    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "loras").mkdir(parents=True)
    monkeypatch.setattr(_deps, "TRAIN_MODULES", ())
    root = tmp_path / "data" / "train" / "char01_lora"
    image_dir = root / "current" / "img"
    image_dir.mkdir(parents=True)
    (image_dir / "a.png").write_bytes(b"\x89PNG")
    (root / "current" / "manifest.json").write_text('{"count": 1}', encoding="utf-8")
    monkeypatch.setattr(trainer, "resolve_script", lambda root: Path("/cached/train.py"))

    tail_lines = [f"line{i}" for i in range(1, 8)] + ["ValueError: bad prompt"]

    def fake_subprocess_runner(cmd, env, log_path, *, on_progress=None):
        return trainer.RunOutcome(returncode=1, oom=False, tail="\n".join(tail_lines))

    monkeypatch.setattr(trainer, "subprocess_runner", fake_subprocess_runner)

    result = CliRunner().invoke(app, ["lora", "train"])
    assert result.exit_code == 1
    assert "line1" not in result.output  # only the tail's last 5 lines are shown
    assert "ValueError: bad prompt" in result.output
    assert "training failed" in result.output
    assert "Traceback" not in result.output
