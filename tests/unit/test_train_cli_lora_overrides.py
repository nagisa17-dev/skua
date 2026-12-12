"""`pipeline lora train`'s --dataset-name/--output-name/--base-model/--instance-prompt/
--steps/--rank overrides (see `skua.train.cli._resolve_train_overrides`).

These options are threaded through `trainer.build_command`/`trainer.run_training`
minimally: `_resolve_train_overrides` returns a `TrainConfig` copy with only the
requested fields changed, and every existing call site in `lora_train` already reads
its values off `cfg` - no change to `trainer.py`'s own function signatures was needed.
The regression test below is the load-bearing one: with every override omitted, the
resulting `TrainConfig` must be `==` the un-overridden config, and `build_command(...)`
must reproduce the exact golden argv `test_train_trainer.py::test_build_command_golden`
already pins - i.e. this feature must be undetectable from the default invocation.

`_resolve_train_overrides` also owns two safety nets a bare `cfg.model_copy(update=...)`
would not have caught: an output-name collision guard (a non-default `--dataset-name`
with `--output-name` omitted must never fall through to `train.lora_output_name` and
silently overwrite a different dataset's published LoRA), and full pydantic
re-validation of the merged config (`--rank -3`/`--steps 0`/`--output-name ""` must fail
cleanly here, not deep inside `build_command` or the launched subprocess).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from skua.config import TrainConfig
from skua.errors import SkuaError
from skua.train import trainer
from skua.train.cli import DEFAULT_DATASET_NAME, _resolve_train_overrides, _validate_dataset_name
from skua.train.export_dataset import DATASET_DIRNAME, dataset_root

CFG = TrainConfig()


def _paths(tmp_path: Path) -> tuple[Path, Path]:
    image_dir = tmp_path / "img"
    image_dir.mkdir()
    (image_dir / "a.png").write_bytes(b"\x89PNG")
    return image_dir, tmp_path / "output"


def _dataset_manifest(tmp_path: Path, content: bytes = b'{"count": 1}') -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "manifest.json"
    path.write_bytes(content)
    return path


def _no_overrides(**kwargs: object) -> TrainConfig:
    """`_resolve_train_overrides` called with every override at its no-op default,
    `dataset_name` overridable via `kwargs` (defaults to `DEFAULT_DATASET_NAME`)."""
    return _resolve_train_overrides(
        CFG,
        dataset_name=kwargs.pop("dataset_name", DEFAULT_DATASET_NAME),
        output_name=kwargs.pop("output_name", None),
        base_model=kwargs.pop("base_model", None),
        instance_prompt=kwargs.pop("instance_prompt", None),
        steps=kwargs.pop("steps", None),
        rank=kwargs.pop("rank", None),
        learning_rate=kwargs.pop("learning_rate", None),
        train_text_encoder=kwargs.pop("train_text_encoder", None),
    )


# ------------------------------------------------------------------ arg assembly


def test_no_overrides_is_a_noop():
    assert _no_overrides() == CFG


def test_overrides_apply_only_the_named_fields():
    result = _resolve_train_overrides(
        CFG,
        dataset_name=DEFAULT_DATASET_NAME,
        output_name="my_style.safetensors",
        base_model="cagliostrolab/animagine-xl-4.0",
        instance_prompt="mystyle, 1girl",
        steps=500,
        rank=10,
        learning_rate=5e-5,
        train_text_encoder=True,
    )
    assert result.lora_output_name == "my_style.safetensors"
    assert result.base_model == "cagliostrolab/animagine-xl-4.0"
    assert result.instance_prompt == "mystyle, 1girl"
    assert result.max_train_steps == 500
    assert result.rank == 10
    assert result.learning_rate == 5e-5
    assert result.train_text_encoder is True
    # everything else is untouched
    assert result.checkpoint_every == CFG.checkpoint_every
    assert result.oom_fallback_rank == CFG.oom_fallback_rank


def test_a_single_override_leaves_the_rest_at_cfg_values():
    result = _no_overrides(base_model="cagliostrolab/animagine-xl-4.0")
    assert result.base_model == "cagliostrolab/animagine-xl-4.0"
    assert result.lora_output_name == CFG.lora_output_name
    assert result.instance_prompt == CFG.instance_prompt
    assert result.max_train_steps == CFG.max_train_steps
    assert result.rank == CFG.rank


def test_overridden_config_threads_into_build_command(tmp_path):
    image_dir, output_dir = _paths(tmp_path)
    result = _resolve_train_overrides(
        CFG,
        dataset_name=DEFAULT_DATASET_NAME,
        output_name="my_style.safetensors",
        base_model="cagliostrolab/animagine-xl-4.0",
        instance_prompt="mystyle, 1girl",
        steps=500,
        rank=10,
        learning_rate=5e-5,
        train_text_encoder=True,
    )
    cmd = trainer.build_command(
        result,
        script=tmp_path / "train.py",
        image_dir=image_dir,
        output_dir=output_dir,
        rank=result.rank,
        resume_from=None,
        python="/usr/bin/python3",
    )
    assert cmd[cmd.index("--pretrained_model_name_or_path") + 1] == (
        "cagliostrolab/animagine-xl-4.0"
    )
    assert cmd[cmd.index("--instance_prompt") + 1] == "mystyle, 1girl"
    assert cmd[cmd.index("--max_train_steps") + 1] == "500"
    assert cmd[cmd.index("--rank") + 1] == "10"
    assert cmd[cmd.index("--learning_rate") + 1] == repr(5e-5)
    assert "--train_text_encoder" in cmd


def test_dataset_name_overrides_the_dataset_and_output_paths(tmp_path):
    root = dataset_root(tmp_path, "my-external-style")
    assert root == tmp_path / "train" / "my-external-style"
    assert root / "output" == tmp_path / "train" / "my-external-style" / "output"


def test_default_dataset_name_reproduces_the_char01_lora_path(tmp_path):
    """Verifies the existing char01_lora path is unchanged by defaults (spec:
    "Output dir becomes data/train/<dataset-name>/output - verify existing char01 path
    unchanged by defaults")."""
    root = dataset_root(tmp_path, "char01_lora")
    assert root == dataset_root(tmp_path)  # the old, name-less call still resolves here
    assert root == tmp_path / "train" / DATASET_DIRNAME
    assert DEFAULT_DATASET_NAME == DATASET_DIRNAME


# ------------------------------------------------------------------ output-name collision guard


def test_non_default_dataset_name_without_output_name_derives_dataset_name_dot_safetensors():
    result = _no_overrides(dataset_name="my-external-style")
    assert result.lora_output_name == "my-external-style.safetensors"
    # nothing else about cfg drifted just from the dataset-name-driven output name
    assert result.base_model == CFG.base_model
    assert result.instance_prompt == CFG.instance_prompt


def test_non_default_dataset_name_with_explicit_output_name_is_not_overridden():
    result = _no_overrides(dataset_name="my-external-style", output_name="explicit.safetensors")
    assert result.lora_output_name == "explicit.safetensors"


def test_default_dataset_name_never_derives_an_output_name():
    result = _no_overrides(dataset_name=DEFAULT_DATASET_NAME)
    assert result.lora_output_name == CFG.lora_output_name


# ------------------------------------------------------------------ pydantic re-validation


def test_negative_rank_raises_a_clean_skua_error_not_a_pydantic_traceback():
    with pytest.raises(SkuaError, match="rank"):
        _no_overrides(rank=-3)


def test_zero_steps_raises_a_clean_skua_error():
    with pytest.raises(SkuaError, match="max_train_steps"):
        _no_overrides(steps=0)


def test_empty_output_name_raises_a_clean_skua_error():
    with pytest.raises(SkuaError, match="lora_output_name"):
        _no_overrides(output_name="")


@pytest.mark.parametrize("value", [0.0, -1e-4, -1.0])
def test_non_positive_learning_rate_raises_a_clean_skua_error(value):
    with pytest.raises(SkuaError, match="learning_rate"):
        _no_overrides(learning_rate=value)


def test_learning_rate_above_the_upper_bound_raises_a_clean_skua_error():
    with pytest.raises(SkuaError, match="learning_rate"):
        _no_overrides(learning_rate=0.02)


def test_a_valid_override_does_not_raise():
    result = _no_overrides(rank=10, steps=100)
    assert result.rank == 10
    assert result.max_train_steps == 100


def test_train_text_encoder_flag_overrides_the_default():
    result = _no_overrides(train_text_encoder=True)
    assert result.train_text_encoder is True
    assert _no_overrides(train_text_encoder=False).train_text_encoder is False
    assert _no_overrides().train_text_encoder is CFG.train_text_encoder  # omitted -> cfg's own


# ------------------------------------------------------------------ dataset name validation


@pytest.mark.parametrize("name", ["char01_lora", "my-style", "my_style_01", "a", "a" * 64])
def test_validate_dataset_name_accepts_safe_names(name):
    assert _validate_dataset_name(name, option="--name") == name


@pytest.mark.parametrize(
    "name",
    [
        "../x",
        "a/b",
        "/abs/path",
        "",
        "UPPERCASE",
        "has space",
        "a" * 65,
        ".",
        "..",
    ],
)
def test_validate_dataset_name_rejects_unsafe_names(name):
    with pytest.raises(SkuaError, match="not a valid dataset name"):
        _validate_dataset_name(name, option="--name")


# ------------------------------------------------------------------ run manifest records overrides


def test_run_manifest_records_the_overridden_base_model_and_steps(tmp_path):
    image_dir, output_dir = _paths(tmp_path)
    dataset_manifest = _dataset_manifest(tmp_path)
    cfg = _no_overrides(base_model="cagliostrolab/animagine-xl-4.0", steps=250)

    def fake_runner(cmd, env, log_path):
        return trainer.RunOutcome(returncode=0, oom=False, tail="")

    trainer.run_training(
        cfg,
        script=tmp_path / "train.py",
        image_dir=image_dir,
        output_dir=output_dir,
        dataset_manifest_path=dataset_manifest,
        log_path=tmp_path / "log.txt",
        resume=False,
        runner=fake_runner,
    )
    manifest = trainer.load_run_manifest(output_dir)
    assert manifest is not None
    assert manifest.model == "cagliostrolab/animagine-xl-4.0"
    assert manifest.max_train_steps == 250
    assert manifest.rank == CFG.rank  # not overridden in this test
    assert manifest.instance_prompt == CFG.instance_prompt
    assert manifest.output_name == CFG.lora_output_name


def test_run_manifest_c1_dataset_hash_check_uses_the_chosen_datasets_manifest(tmp_path):
    """A --dataset-name pointed at dataset A must never be checked against a stale
    manifest sha256 recorded for dataset B - `dataset_manifest_path` is always derived
    from the SAME dataset_root(data_root, dataset_name) the run trains on."""
    image_dir, output_dir = _paths(tmp_path)
    manifest_a = _dataset_manifest(tmp_path / "a", content=b'{"count": 1}')
    manifest_b = _dataset_manifest(tmp_path / "b", content=b'{"count": 2}')
    assert trainer.dataset_manifest_sha256(manifest_a) != trainer.dataset_manifest_sha256(
        manifest_b
    )

    def fake_runner(cmd, env, log_path):
        return trainer.RunOutcome(returncode=0, oom=False, tail="")

    trainer.run_training(
        CFG,
        script=tmp_path / "train.py",
        image_dir=image_dir,
        output_dir=output_dir,
        dataset_manifest_path=manifest_a,
        log_path=tmp_path / "log.txt",
        resume=False,
        runner=fake_runner,
    )
    recorded = trainer.load_run_manifest(output_dir)
    assert recorded is not None
    assert recorded.dataset_manifest_sha256 == trainer.dataset_manifest_sha256(manifest_a)


# ------------------------------------------------------------------ regression golden


def test_default_invocation_is_byte_identical_to_the_pre_existing_golden_command(tmp_path):
    """No CLI overrides at all reproduces `test_train_trainer.py::test_build_command_golden`'s
    expected argv exactly - this feature must be undetectable from the default invocation."""
    image_dir, output_dir = _paths(tmp_path)
    cfg = _no_overrides()
    cmd = trainer.build_command(
        cfg,
        script=tmp_path / "train.py",
        image_dir=image_dir,
        output_dir=output_dir,
        rank=cfg.rank,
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
    assert dataset_root(tmp_path, "char01_lora") == dataset_root(tmp_path)
