from __future__ import annotations

import json
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from skua.comfy.http_client import RealComfyClient
from skua.generate.runner import plan_batch, run_batch
from skua.generate.spec import load_spec
from skua.qc.cli import qc_app
from skua.runtime import Runtime, open_runtime

SPEC_YAML = """
name: qc-cli
model: m.safetensors
prompt_template: "{character}, {hair}"
variables:
  character: ["char01"]
  hair: ["long black hair", "ponytail"]
params: {steps: 4, cfg: 6.0, sampler: dpmpp_2m, scheduler: karras, width: 1024, height: 1024}
seeds: {policy: incrementing, base: 300, per_variant: 2}
"""


def write_config(tmp_path: Path, base_url: str, *, face_enabled: bool) -> Path:
    (tmp_path / "data").mkdir(exist_ok=True)
    config_file = tmp_path / "skua.toml"
    config_file.write_text(
        "[paths]\n"
        f'data_root = "{tmp_path / "data"}"\n'
        f'db_path = "{tmp_path / "data" / "skua.db"}"\n'
        "[comfy]\n"
        f'base_url = "{base_url}"\n'
        "[qc]\n"
        "workers = 2\n"
        "[qc.filesize]\n"
        # the mock's PNGs are small; the real 80KB floor would fire before sharpness/phash
        # and short-circuit the check we are exercising.
        "min_bytes = 512\n"
        "[qc.face]\n"
        f"enabled = {'true' if face_enabled else 'false'}\n",
        encoding="utf-8",
    )
    (tmp_path / "spec.yaml").write_text(SPEC_YAML, encoding="utf-8")
    return config_file


def generate(rt: Runtime, tmp_path: Path) -> str:
    batch = plan_batch(rt.repo, load_spec(tmp_path / "spec.yaml"), rt.config)
    run_batch(
        rt.repo,
        rt.storage,
        RealComfyClient(rt.config.comfy.base_url, rt.config.comfy),
        batch.id,
        rt.config,
    )
    return batch.id


def invoke(args: list[str]) -> object:
    app = typer.Typer()
    app.add_typer(qc_app, name="qc")
    return CliRunner().invoke(app, args, env={"COLUMNS": "200"})


def test_blurry_batch_fails_on_sharpness(
    tmp_path: Path, mock_comfy_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOCK_BLURRY_RATE", "1.0")
    config_file = write_config(tmp_path, mock_comfy_url, face_enabled=False)
    rt = open_runtime(config_file)
    batch_id = generate(rt, tmp_path)

    result = invoke(["qc", "auto", "--batch", batch_id, "--config", str(config_file)])
    assert result.exit_code == 1, result.output
    assert "sharpness" in result.output
    assert "pass 0" in result.output and "fail 4" in result.output

    rt = open_runtime(config_file)
    rows = sorted(rt.repo.images(batch_id=batch_id), key=lambda r: r.seq)
    assert [r.status for r in rows] == ["qc_auto_fail"] * 4
    for row in rows:
        summary = json.loads(row.qc_auto_json)
        assert summary["failed"] == ["sharpness"]
        assert summary["short_circuited_at"] == "sharpness"
        assert summary["scores"]["sharpness"] < 100.0


def test_duplicate_renders_fail_phash_on_later_seqs(
    tmp_path: Path, mock_comfy_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOCK_DUP_RATE", "1.0")
    config_file = write_config(tmp_path, mock_comfy_url, face_enabled=False)
    rt = open_runtime(config_file)
    batch_id = generate(rt, tmp_path)

    result = invoke(["qc", "auto", "--batch", batch_id, "--config", str(config_file)])
    assert result.exit_code == 1, result.output
    assert "phash" in result.output

    rt = open_runtime(config_file)
    rows = sorted(rt.repo.images(batch_id=batch_id), key=lambda r: r.seq)
    assert rows[0].status == "qc_auto_pass"
    assert [r.status for r in rows[1:]] == ["qc_auto_fail"] * 3
    for row in rows[1:]:
        summary = json.loads(row.qc_auto_json)
        assert summary["failed"] == ["phash"]
    assert all(r.phash for r in rows)
    later = json.loads(rows[1].qc_auto_json)
    assert later["scores"]["phash"] >= 0.90


def test_clean_batch_passes_and_reports_counts(tmp_path: Path, mock_comfy_url: str) -> None:
    config_file = write_config(tmp_path, mock_comfy_url, face_enabled=False)
    rt = open_runtime(config_file)
    batch_id = generate(rt, tmp_path)

    result = invoke(["qc", "auto", "--batch", batch_id, "--config", str(config_file)])
    assert result.exit_code == 0, result.output
    assert "pass 4" in result.output and "fail 0" in result.output

    rt = open_runtime(config_file)
    assert rt.repo.counts_by_status(batch_id) == {"qc_auto_pass": 4}
    # 4 images x resolution/filesize/sharpness/phash
    assert len(rt.repo.qc_results(batch_id)) == 4 * 4


def test_unknown_batch_exits_with_an_error(tmp_path: Path, mock_comfy_url: str) -> None:
    config_file = write_config(tmp_path, mock_comfy_url, face_enabled=False)
    open_runtime(config_file)
    result = invoke(["qc", "auto", "--batch", "nope", "--config", str(config_file)])
    assert result.exit_code == 1
    assert "nope" in result.output
