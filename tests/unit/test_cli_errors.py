"""Every CLI command that reaches the DB/storage/ComfyUI must turn a `SkuaError` into
one line on stderr and exit 1 - never a raw Python traceback. `cli_utils.handle_errors`
is the shared decorator that guarantees that; these tests exercise it end to end
through a handful of representative commands (one export, one qc, one storage/config
path) rather than unit-testing the decorator in isolation.
"""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from skua.cli import app

runner = CliRunner()


def _assert_single_line_error(result, expected_substring: str) -> None:
    assert result.exit_code == 1, result.output
    stderr = result.stderr.strip()
    assert stderr, "expected a one-line error on stderr"
    assert len(stderr.splitlines()) == 1, f"expected exactly one line, got: {stderr!r}"
    assert "Traceback" not in result.output
    assert expected_substring in stderr


def test_export_unknown_batch_exits_1_with_a_single_line_stderr_no_traceback(
    tmp_path: Path,
) -> None:
    config_file = tmp_path / "skua.toml"
    data_root = tmp_path / "data"
    config_file.write_text(
        f'[paths]\ndata_root = "{data_root}"\ndb_path = "{data_root / "skua.db"}"\n',
        encoding="utf-8",
    )
    result = runner.invoke(app, ["--config", str(config_file), "export", "--batch", "nonexistent"])
    _assert_single_line_error(result, "nonexistent")


def test_qc_review_unknown_batch_exits_1_with_a_single_line_stderr_no_traceback(
    tmp_path: Path,
) -> None:
    config_file = tmp_path / "skua.toml"
    data_root = tmp_path / "data"
    config_file.write_text(
        f'[paths]\ndata_root = "{data_root}"\ndb_path = "{data_root / "skua.db"}"\n',
        encoding="utf-8",
    )
    result = runner.invoke(
        app, ["--config", str(config_file), "qc", "review", "--batch", "nonexistent"]
    )
    _assert_single_line_error(result, "nonexistent")


def test_storage_sync_bad_config_file_exits_1_with_a_single_line_stderr_no_traceback() -> None:
    """`storage sync` has no batch argument (it walks every qc_pass/qc_reject row), so
    its "would-otherwise-traceback" case is a bad root `--config` (`ConfigError`, also
    a `SkuaError`) - the same decorator, a different SkuaError subclass."""
    result = runner.invoke(app, ["--config", "/nonexistent/skua.toml", "storage", "sync"])
    _assert_single_line_error(result, "/nonexistent/skua.toml")


def test_admin_set_status_illegal_transition_exits_1_with_a_single_line_stderr_no_traceback(
    tmp_path: Path,
) -> None:
    from skua.db.engine import connect
    from skua.db.repo import Repo

    data_root = tmp_path / "data"
    db_path = data_root / "skua.db"
    config_file = tmp_path / "skua.toml"
    config_file.write_text(
        f'[paths]\ndata_root = "{data_root}"\ndb_path = "{db_path}"\n', encoding="utf-8"
    )
    conn = connect(db_path)
    repo = Repo(conn)
    batch = repo.create_batch(
        name="demo-batch",
        spec_path=None,
        spec_json="{}",
        spec_hash="a" * 64,
        workflow_template="sdxl_txt2img",
        planned_count=1,
    )
    repo.insert_planned_images(
        [
            {
                "id": "01IMAGE00000000000000000001",
                "batch_id": batch.id,
                "seq": 1,
                "character": "char01",
                "style": "photorealistic",
                "content_grade": "general",
                "model": "juggernautXL_v9.safetensors",
                "lora_json": "[]",
                "prompt": "a photo",
                "negative_prompt": "blurry",
                "vars_json": "{}",
                "seed": 1,
                "cfg": 6.0,
                "steps": 28,
                "sampler": "dpmpp_2m",
                "scheduler": "karras",
                "width": 1024,
                "height": 1024,
                "created_at": "2026-08-20T00:00:00Z",
                "updated_at": "2026-08-20T00:00:00Z",
            }
        ]
    )
    conn.close()

    result = runner.invoke(
        app,
        [
            "--config",
            str(config_file),
            "admin",
            "set-status",
            "01IMAGE00000000000000000001",
            "not-a-real-status",
        ],
    )
    _assert_single_line_error(result, "not-a-real-status")
