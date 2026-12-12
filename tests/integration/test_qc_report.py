from __future__ import annotations

import json
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner
from ulid import ULID

from skua.qc.base import CheckOutcome, Severity
from skua.qc.cli import DIRECTIONS, qc_app
from skua.runtime import Runtime, open_runtime

SHARPNESS_SCORES = [40.0, 90.0, 130.0, 260.0]
PHASH_SCORES = [0.10, 0.30, 0.55, 0.95]


@pytest.fixture()
def seeded(tmp_path: Path) -> tuple[Runtime, str, Path]:
    (tmp_path / "data").mkdir()
    config_file = tmp_path / "skua.toml"
    config_file.write_text(
        "[paths]\n"
        f'data_root = "{tmp_path / "data"}"\n'
        f'db_path = "{tmp_path / "data" / "skua.db"}"\n',
        encoding="utf-8",
    )
    rt = open_runtime(config_file)
    batch = rt.repo.create_batch(
        name="report-batch",
        spec_path=None,
        spec_json=json.dumps({"spec": {"qc": {}}}),
        spec_hash=str(ULID()),
        workflow_template="sdxl_txt2img",
        planned_count=len(SHARPNESS_SCORES),
    )
    rt.repo.insert_planned_images(
        [
            {
                "id": str(ULID()),
                "batch_id": batch.id,
                "seq": seq,
                "parent_image_id": None,
                "character": "char01",
                "style": None,
                "content_grade": "general",
                "model": "m.safetensors",
                "lora_json": "[]",
                "prompt": "p",
                "negative_prompt": "n",
                "vars_json": "{}",
                "seed": seq,
                "cfg": 6.0,
                "steps": 20,
                "sampler": "dpmpp_2m",
                "scheduler": "karras",
                "width": 1024,
                "height": 1024,
                "file_key": f"generated/2026/08/{batch.id}/{seq:04d}.png",
            }
            for seq in range(1, len(SHARPNESS_SCORES) + 1)
        ]
    )
    run_id = str(ULID())
    rows = sorted(rt.repo.images(batch_id=batch.id), key=lambda r: r.seq)
    for row, sharp, phash in zip(rows, SHARPNESS_SCORES, PHASH_SCORES, strict=True):
        rt.repo.record_qc_results(
            row.id,
            run_id,
            [
                CheckOutcome(
                    "sharpness",
                    sharp >= 100.0,
                    Severity.INFO if sharp >= 100.0 else Severity.FAIL,
                    sharp,
                    100.0,
                    {},
                    3,
                ),
                CheckOutcome(
                    "phash",
                    phash < 0.90,
                    Severity.INFO if phash < 0.90 else Severity.FAIL,
                    phash,
                    0.90,
                    {},
                    2,
                ),
            ],
        )
    return rt, batch.id, config_file


def invoke(args: list[str]) -> object:
    app = typer.Typer()
    app.add_typer(qc_app, name="qc")
    return CliRunner().invoke(app, args, env={"COLUMNS": "200"})


def test_report_shows_pass_rates_and_distribution(seeded: tuple[Runtime, str, Path]) -> None:
    _, batch_id, config_file = seeded
    result = invoke(["qc", "report", "--batch", batch_id, "--config", str(config_file)])

    assert result.exit_code == 0, result.output
    assert "sharpness" in result.output and "phash" in result.output
    assert "50%" in result.output  # 2 of 4 sharpness scores clear 100.0
    assert "75%" in result.output  # 3 of 4 phash scores stay under 0.90
    assert "260" in result.output  # max sharpness


def test_calibrate_shows_quantiles_and_would_fail_counts(seeded: tuple[Runtime, str, Path]) -> None:
    _, batch_id, config_file = seeded
    result = invoke(["qc", "calibrate", "--batch", batch_id, "--config", str(config_file)])

    assert result.exit_code == 0, result.output
    assert "fail@0.5x" in result.output and "fail@1.5x" in result.output
    assert "dir=min fails below the threshold" in result.output
    for token in ("sharpness", "phash", "100", "0.9"):
        assert token in result.output


def test_report_and_calibrate_need_a_run(tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    config_file = tmp_path / "skua.toml"
    config_file.write_text(
        "[paths]\n"
        f'data_root = "{tmp_path / "data"}"\n'
        f'db_path = "{tmp_path / "data" / "skua.db"}"\n',
        encoding="utf-8",
    )
    rt = open_runtime(config_file)
    batch = rt.repo.create_batch(
        name="empty",
        spec_path=None,
        spec_json="{}",
        spec_hash=str(ULID()),
        workflow_template="sdxl_txt2img",
        planned_count=0,
    )
    for command in ("report", "calibrate"):
        result = invoke(["qc", command, "--batch", batch.id, "--config", str(config_file)])
        assert result.exit_code == 1
        assert "run `pipeline qc auto` first" in result.output


def test_direction_table_covers_every_shipped_check() -> None:
    import skua.qc.checks  # noqa: F401
    from skua.qc.base import CHECK_REGISTRY

    assert set(DIRECTIONS) == set(CHECK_REGISTRY)


def test_would_fail_respects_direction() -> None:
    from skua.qc.cli import _would_fail

    assert _would_fail(SHARPNESS_SCORES, 100.0, "min") == 2
    assert _would_fail(SHARPNESS_SCORES, 50.0, "min") == 1
    assert _would_fail(PHASH_SCORES, 0.90, "max") == 1
    assert _would_fail(PHASH_SCORES, 0.45, "max") == 2
