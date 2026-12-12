from __future__ import annotations

from pathlib import Path

from PIL import Image as PILImage
from typer.testing import CliRunner

from skua.cli import app

runner = CliRunner()


def _write_config(tmp_path: Path) -> tuple[Path, Path]:
    """A minimal `--config` file pointing `paths.data_root`/`paths.db_path` at a fresh
    tmp location - same idiom as `test_cli_config_propagation.py`'s own `_write_config`."""
    data_root = tmp_path / "custom-data-root"
    db_path = data_root / "skua.db"
    config_file = tmp_path / "skua.toml"
    config_file.write_text(
        f'[paths]\ndata_root = "{data_root}"\ndb_path = "{db_path}"\n', encoding="utf-8"
    )
    return config_file, data_root


def test_root_help_lists_the_new_sub_apps():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "dataset" in result.stdout
    assert "lora" in result.stdout


def test_dataset_build_help():
    result = runner.invoke(app, ["dataset", "build", "--help"])
    assert result.exit_code == 0
    assert "--batches" in result.stdout
    assert "--dry-run" in result.stdout


def test_dataset_import_help():
    result = runner.invoke(app, ["dataset", "import", "--help"])
    assert result.exit_code == 0
    assert "--name" in result.stdout
    assert "--trigger" in result.stdout
    assert "--min-edge" in result.stdout
    assert "--dry-run" in result.stdout


def test_lora_train_help():
    result = runner.invoke(app, ["lora", "train", "--help"])
    assert result.exit_code == 0
    assert "--resume" in result.stdout
    assert "--dry-run" in result.stdout
    assert "--dataset-name" in result.stdout
    assert "--output-name" in result.stdout
    assert "--base-model" in result.stdout
    assert "--instance-prompt" in result.stdout
    assert "--steps" in result.stdout
    assert "--rank" in result.stdout
    assert "--learning-rate" in result.stdout
    assert "--train-text-encoder" in result.stdout
    # rich truncates the long "--train-text-encoder/--no-train-text-encoder" option
    # name column with an ellipsis - "--no-train-text-en" is what survives that.
    assert "--no-train-text-en" in result.stdout


def test_lora_test_help():
    result = runner.invoke(app, ["lora", "test", "--help"])
    assert result.exit_code == 0
    assert "--checkpoint" in result.stdout


def test_commands_report_the_missing_extra_instead_of_an_importerror(monkeypatch, tmp_path):
    """With the extra absent (the default dev environment) every command must fail with
    one actionable line on stderr and exit 1 - never a traceback."""
    monkeypatch.chdir(tmp_path)
    from skua.train import _deps

    monkeypatch.setattr(_deps, "TRAIN_MODULES", ("definitely_not_installed_xyz",))
    result = runner.invoke(app, ["dataset", "build", "--batches", "a"])
    assert result.exit_code == 1
    assert "uv sync --extra train" in result.output
    assert "Traceback" not in result.output


def test_dataset_import_reports_the_missing_extra_instead_of_an_importerror(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    from skua.train import _deps

    monkeypatch.setattr(_deps, "TRAIN_MODULES", ("definitely_not_installed_xyz",))
    result = runner.invoke(
        app, ["dataset", "import", str(tmp_path), "--name", "x", "--trigger", "t"]
    )
    assert result.exit_code == 1
    assert "uv sync --extra train" in result.output
    assert "Traceback" not in result.output


def _with_train_extra_present(monkeypatch) -> None:
    """`require_train_extra`'s guard passes for a module list of cheap stdlib modules -
    lets these tests reach real `dataset import`/`lora train` logic without the
    [train] extra actually installed."""
    from skua.train import _deps

    monkeypatch.setattr(_deps, "TRAIN_MODULES", ("sys", "json"))


def test_dataset_import_rejects_a_path_traversal_shaped_name(tmp_path, monkeypatch):
    _with_train_extra_present(monkeypatch)
    config_file, data_root = _write_config(tmp_path)
    src = tmp_path / "src"
    src.mkdir()
    PILImage.new("RGB", (8, 8)).save(src / "a.png")

    result = runner.invoke(
        app,
        [
            "dataset",
            "import",
            str(src),
            "--name",
            "../escape",
            "--trigger",
            "t",
            "--config",
            str(config_file),
        ],
    )
    assert result.exit_code == 1
    assert "not a valid dataset name" in result.output
    assert "Traceback" not in result.output
    assert not (data_root / "train").exists()


def test_lora_train_rejects_a_path_traversal_shaped_dataset_name(tmp_path, monkeypatch):
    _with_train_extra_present(monkeypatch)
    config_file, _data_root = _write_config(tmp_path)

    result = runner.invoke(
        app, ["lora", "train", "--dataset-name", "../escape", "--config", str(config_file)]
    )
    assert result.exit_code == 1
    assert "not a valid dataset name" in result.output
    assert "Traceback" not in result.output


def test_dataset_import_dry_run_leaves_the_filesystem_untouched(tmp_path, monkeypatch):
    _with_train_extra_present(monkeypatch)
    config_file, data_root = _write_config(tmp_path)
    src = tmp_path / "src"
    src.mkdir()
    PILImage.new("RGB", (8, 8), (10, 20, 30)).save(src / "a.png")

    result = runner.invoke(
        app,
        [
            "dataset",
            "import",
            str(src),
            "--name",
            "mystyle",
            "--trigger",
            "t",
            "--min-edge",
            "4",
            "--dry-run",
            "--config",
            str(config_file),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "nothing written" in result.output
    # open_runtime() itself creates data_root/the sqlite db (unrelated to this command);
    # what --dry-run must never do is create anything under train/.
    assert not (data_root / "train").exists()


def test_lora_train_missing_manifest_mentions_both_dataset_commands(tmp_path, monkeypatch):
    """The dataset behind --dataset-name could have come from either `dataset build`
    (the default char01_lora dataset) or `dataset import` (any other name) - the error
    must not send an operator chasing only the wrong one of the two."""
    _with_train_extra_present(monkeypatch)
    config_file, data_root = _write_config(tmp_path)
    image_dir = data_root / "train" / "mystyle" / "current" / "img"
    image_dir.mkdir(parents=True)
    PILImage.new("RGB", (8, 8)).save(image_dir / "mystyle_0001.png")
    # deliberately no manifest.json alongside it

    result = runner.invoke(
        app, ["lora", "train", "--dataset-name", "mystyle", "--config", str(config_file)]
    )
    assert result.exit_code == 1
    assert "dataset import" in result.output
    assert "dataset build" in result.output
    assert "mystyle" in result.output
    assert "Traceback" not in result.output
