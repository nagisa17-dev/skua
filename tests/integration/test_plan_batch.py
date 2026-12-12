from __future__ import annotations

import json
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from skua.generate.cli import generate_command
from skua.generate.runner import plan_batch
from skua.generate.spec import load_spec, spec_hash
from skua.runtime import open_runtime

SPEC_YAML = """
name: plan-test
model: m.safetensors
prompt_template: "{character}, {hair}"
negative_prompt: "blurry"
variables:
  character: ["char01"]
  hair: ["long black hair", "ponytail"]
params: {steps: 20, cfg: 6.0, sampler: dpmpp_2m, scheduler: karras, width: 1024, height: 1024}
expand: matrix
seeds: {policy: incrementing, base: 500, per_variant: 2}
qc:
  sharpness: {min_laplacian_var: 55.0}
"""


@pytest.fixture()
def workspace(tmp_path: Path) -> Path:
    (tmp_path / "data").mkdir()
    (tmp_path / "skua.toml").write_text(
        "[paths]\n"
        f'data_root = "{tmp_path / "data"}"\n'
        f'db_path = "{tmp_path / "data" / "skua.db"}"\n',
        encoding="utf-8",
    )
    (tmp_path / "spec.yaml").write_text(SPEC_YAML, encoding="utf-8")
    return tmp_path


def test_plan_inserts_rows_with_precomputed_keys(workspace: Path) -> None:
    rt = open_runtime(workspace / "skua.toml")
    spec = load_spec(workspace / "spec.yaml")
    batch = plan_batch(rt.repo, spec, rt.config, spec_path=str(workspace / "spec.yaml"))

    assert batch.spec_hash == spec_hash(spec)
    assert batch.planned_count == 4
    assert batch.workflow_template == "sdxl_txt2img"
    assert batch.status == "pending"

    rows = sorted(rt.repo.images(batch_id=batch.id), key=lambda r: r.seq)
    assert [r.seq for r in rows] == [1, 2, 3, 4]
    assert [r.seed for r in rows] == [500, 501, 502, 503]
    assert all(r.status == "planned" for r in rows)
    assert all(r.character == "char01" for r in rows)
    assert all(r.model == "m.safetensors" for r in rows)
    assert all(r.width == 1024 and r.height == 1024 for r in rows)
    assert json.loads(rows[0].vars_json)["hair"] == "long black hair"
    assert json.loads(rows[2].vars_json)["hair"] == "ponytail"
    assert rows[0].prompt == "char01, long black hair"
    assert rows[0].negative_prompt == "blurry"
    assert json.loads(rows[0].lora_json) == []

    day = batch.created_at[:10].replace("-", "")
    short = batch.id[-6:].lower()
    assert rows[0].file_key == (
        f"generated/{batch.created_at[:4]}/{batch.created_at[5:7]}/{batch.id}/"
        f"char01_{day}_{short}_0001_500.png"
    )
    assert all(r.file_key is not None and r.sha256 is None for r in rows)

    snapshot = json.loads(batch.spec_json)
    assert snapshot["spec"]["name"] == "plan-test"
    assert snapshot["effective_qc"]["sharpness"]["min_laplacian_var"] == 55.0
    assert snapshot["config"]["generate"]["max_attempts"] >= 1


def test_plan_twice_is_a_no_op(workspace: Path) -> None:
    rt = open_runtime(workspace / "skua.toml")
    spec = load_spec(workspace / "spec.yaml")
    first = plan_batch(rt.repo, spec, rt.config)
    second = plan_batch(rt.repo, spec, rt.config)

    assert second.id == first.id
    assert len(rt.repo.images(batch_id=first.id)) == 4
    assert rt.repo.counts_by_status()["planned"] == 4


def test_new_batch_renames_and_forks(workspace: Path) -> None:
    rt = open_runtime(workspace / "skua.toml")
    spec = load_spec(workspace / "spec.yaml")
    first = plan_batch(rt.repo, spec, rt.config)
    second = plan_batch(rt.repo, spec, rt.config, new_batch=True)
    third = plan_batch(rt.repo, spec, rt.config, new_batch=True)

    assert (first.name, second.name, third.name) == ("plan-test", "plan-test#2", "plan-test#3")
    assert len({first.spec_hash, second.spec_hash, third.spec_hash}) == 3
    assert len({first.id, second.id, third.id}) == 3
    assert json.loads(second.spec_json)["spec"]["name"] == "plan-test#2"
    assert rt.repo.counts_by_status()["planned"] == 12
    # plain re-plan still resolves to the original batch
    assert plan_batch(rt.repo, spec, rt.config).id == first.id


def test_dry_run_writes_nothing(workspace: Path) -> None:
    app = typer.Typer()
    app.command("generate")(generate_command)
    result = CliRunner().invoke(
        app,
        [str(workspace / "spec.yaml"), "--dry-run", "--config", str(workspace / "skua.toml")],
    )
    assert result.exit_code == 0, result.output
    assert "4 image(s)" in result.output
    assert "0001" in result.output
    assert "ponytail" in result.output
    assert "503" in result.output

    rt = open_runtime(workspace / "skua.toml")
    assert rt.repo.counts_by_status() == {}
    assert rt.repo.images() == []


def test_plan_via_cli_creates_batch_once(workspace: Path) -> None:
    app = typer.Typer()
    app.command("generate")(generate_command)
    runner = CliRunner()
    args = [str(workspace / "spec.yaml"), "--plan-only", "--config", str(workspace / "skua.toml")]

    first = runner.invoke(app, args)
    second = runner.invoke(app, args)
    assert first.exit_code == 0 and second.exit_code == 0, first.output + second.output

    rt = open_runtime(workspace / "skua.toml")
    assert len(rt.repo.images()) == 4
