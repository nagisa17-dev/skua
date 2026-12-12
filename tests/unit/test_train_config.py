from __future__ import annotations

from pathlib import Path

import pytest

from skua.config import load_config
from skua.errors import ConfigError


def test_train_defaults_match_the_spec(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train = load_config().train
    assert train.reference_image == ""
    assert train.identity_min == 0.60
    assert train.dataset_count == 110
    assert train.near_dup_max == 0.92
    assert train.rank == 16
    assert train.learning_rate == 1e-4
    assert train.max_train_steps == 1800
    assert train.checkpoint_every == 300
    assert train.lora_output_name == "char01_lora.safetensors"
    assert train.comfy_loras_dir == Path("./data/loras")


def test_train_mps_defaults(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train = load_config().train
    assert train.mixed_precision == "no"
    assert train.oom_fallback_rank == 8
    assert train.base_model == "stabilityai/stable-diffusion-xl-base-1.0"
    assert train.instance_prompt == "char01, 1girl, long black hair, blue eyes"
    assert train.clip_model == "openai/clip-vit-base-patch32"
    assert train.identity_pass == 0.70
    assert train.eval_strengths == [0.7, 0.8, 0.9]


def test_project_toml_train_section_loads(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("skua.toml").write_text(
        "[train]\nidentity_min = 0.72\ndataset_count = 40\n", encoding="utf-8"
    )
    train = load_config().train
    assert train.identity_min == 0.72
    assert train.dataset_count == 40
    assert train.rank == 16  # untouched keys keep their defaults


def test_unknown_train_key_is_rejected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("skua.toml").write_text("[train]\nnope = 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="nope"):
        load_config()


def test_mixed_precision_is_constrained(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("skua.toml").write_text('[train]\nmixed_precision = "bf16"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="mixed_precision"):
        load_config()


def test_mps_high_watermark_ratio_defaults_to_0_9_never_0(tmp_path, monkeypatch):
    """I6: 0.0 disables the allocator's hard cap outright - see trainer.py's module
    docstring for why that is a real tradeoff, not a free lunch, and must never be the
    silent default."""
    monkeypatch.chdir(tmp_path)
    assert load_config().train.mps_high_watermark_ratio == 0.9


@pytest.mark.parametrize("value", [0.0, 0.05, 1.1, -0.5])
def test_mps_high_watermark_ratio_is_constrained_to_0_1_through_1_0(tmp_path, monkeypatch, value):
    monkeypatch.chdir(tmp_path)
    Path("skua.toml").write_text(f"[train]\nmps_high_watermark_ratio = {value}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mps_high_watermark_ratio"):
        load_config()


@pytest.mark.parametrize("value", [0.1, 1.0])
def test_mps_high_watermark_ratio_accepts_its_boundaries(tmp_path, monkeypatch, value):
    monkeypatch.chdir(tmp_path)
    Path("skua.toml").write_text(f"[train]\nmps_high_watermark_ratio = {value}\n", encoding="utf-8")
    assert load_config().train.mps_high_watermark_ratio == value


# ---------------------------------------------------------------- M1: validators


@pytest.mark.parametrize("key", ["identity_min", "near_dup_max", "identity_pass"])
@pytest.mark.parametrize("value", [-0.1, 1.1])
def test_similarity_fields_are_constrained_to_the_unit_range(tmp_path, monkeypatch, key, value):
    monkeypatch.chdir(tmp_path)
    Path("skua.toml").write_text(f"[train]\n{key} = {value}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=key):
        load_config()


@pytest.mark.parametrize("key", ["identity_min", "near_dup_max", "identity_pass"])
@pytest.mark.parametrize("value", [0.0, 1.0])
def test_similarity_fields_accept_the_unit_range_boundaries(tmp_path, monkeypatch, key, value):
    monkeypatch.chdir(tmp_path)
    Path("skua.toml").write_text(f"[train]\n{key} = {value}\n", encoding="utf-8")
    assert getattr(load_config().train, key) == value


@pytest.mark.parametrize(
    "key", ["dataset_count", "max_train_steps", "checkpoint_every", "rank", "oom_fallback_rank"]
)
@pytest.mark.parametrize("value", [0, -1])
def test_count_step_rank_fields_must_be_positive(tmp_path, monkeypatch, key, value):
    monkeypatch.chdir(tmp_path)
    # rank/oom_fallback_rank both default such that either alone at 0 would also trip
    # the oom_fallback_rank <= rank cross-check; the positive-int message still fires
    # first since pydantic runs field validators before the model_validator.
    Path("skua.toml").write_text(f"[train]\n{key} = {value}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=key):
        load_config()


def test_oom_fallback_rank_above_rank_is_rejected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("skua.toml").write_text("[train]\nrank = 8\noom_fallback_rank = 16\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="oom_fallback_rank"):
        load_config()


def test_oom_fallback_rank_equal_to_rank_is_accepted(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("skua.toml").write_text("[train]\nrank = 8\noom_fallback_rank = 8\n", encoding="utf-8")
    train = load_config().train
    assert (train.rank, train.oom_fallback_rank) == (8, 8)


@pytest.mark.parametrize(
    "key",
    ["lora_output_name", "base_model", "instance_prompt", "clip_model", "lr_scheduler"],
)
def test_nonempty_string_fields_reject_the_empty_string(tmp_path, monkeypatch, key):
    monkeypatch.chdir(tmp_path)
    Path("skua.toml").write_text(f'[train]\n{key} = ""\n', encoding="utf-8")
    with pytest.raises(ConfigError, match=key):
        load_config()


def test_reference_image_is_exempt_from_the_nonempty_constraint(tmp_path, monkeypatch):
    """The one string field allowed to be empty: empty means "auto-select"."""
    monkeypatch.chdir(tmp_path)
    Path("skua.toml").write_text('[train]\nreference_image = ""\n', encoding="utf-8")
    assert load_config().train.reference_image == ""


# ---------------------------------------------------------------- learning_rate / text encoder


def test_train_text_encoder_defaults_to_false(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert load_config().train.train_text_encoder is False


@pytest.mark.parametrize("value", [0.0, -1e-4, -1.0])
def test_learning_rate_rejects_non_positive_values(tmp_path, monkeypatch, value):
    monkeypatch.chdir(tmp_path)
    Path("skua.toml").write_text(f"[train]\nlearning_rate = {value}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="learning_rate"):
        load_config()


def test_learning_rate_rejects_values_above_the_upper_bound(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("skua.toml").write_text("[train]\nlearning_rate = 0.02\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="learning_rate"):
        load_config()


def test_learning_rate_accepts_its_upper_bound(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("skua.toml").write_text("[train]\nlearning_rate = 0.01\n", encoding="utf-8")
    assert load_config().train.learning_rate == 0.01
