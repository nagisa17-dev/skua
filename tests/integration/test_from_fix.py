from __future__ import annotations

import json
from pathlib import Path

import pytest

from skua.comfy.http_client import RealComfyClient
from skua.errors import SkuaError
from skua.generate.runner import plan_batch, plan_from_fix, run_batch
from skua.generate.spec import load_spec
from skua.runtime import open_runtime

SPEC_YAML = """
name: fix-source
model: m.safetensors
prompt_template: "{character}, {hair}"
variables:
  character: ["char01"]
  hair: ["long black hair", "ponytail"]
params: {steps: 4, cfg: 6.0, sampler: dpmpp_2m, scheduler: karras, width: 1024, height: 1024}
seeds: {policy: incrementing, base: 700, per_variant: 1}
"""


@pytest.fixture()
def workspace(tmp_path: Path, mock_comfy_url: str) -> Path:
    (tmp_path / "data").mkdir()
    (tmp_path / "skua.toml").write_text(
        "[paths]\n"
        f'data_root = "{tmp_path / "data"}"\n'
        f'db_path = "{tmp_path / "data" / "skua.db"}"\n'
        "[comfy]\n"
        f'base_url = "{mock_comfy_url}"\n',
        encoding="utf-8",
    )
    (tmp_path / "spec.yaml").write_text(SPEC_YAML, encoding="utf-8")
    return tmp_path


def test_from_fix_forks_a_new_batch_with_derived_seeds(workspace: Path) -> None:
    rt = open_runtime(workspace / "skua.toml")
    source = plan_batch(rt.repo, load_spec(workspace / "spec.yaml"), rt.config)
    run_batch(
        rt.repo,
        rt.storage,
        RealComfyClient(rt.config.comfy.base_url, rt.config.comfy),
        source.id,
        rt.config,
    )

    rows = sorted(rt.repo.images(batch_id=source.id), key=lambda r: r.seq)
    for row in rows:
        rt.repo.transition(row.id, allowed_from={"generated"}, to="qc_auto_fail", actor="qc.auto")
    rt.repo.transition(rows[1].id, allowed_from={"qc_auto_fail"}, to="qc_fix", actor="qc.review")

    fixed = plan_from_fix(rt.repo, source.name, rt.config)

    assert fixed.id != source.id
    assert fixed.name == "fix-source#fix1"
    assert fixed.spec_hash != source.spec_hash
    assert fixed.workflow_template == source.workflow_template
    assert fixed.planned_count == 1

    new_rows = rt.repo.images(batch_id=fixed.id)
    assert len(new_rows) == 1
    child, parent = new_rows[0], rows[1]
    assert child.seq == 1
    assert child.status == "planned"
    assert child.parent_image_id == parent.id
    assert child.seed == parent.seed + 1_000_000
    assert child.prompt == parent.prompt
    assert child.character == parent.character
    assert json.loads(child.vars_json) == json.loads(parent.vars_json)
    assert (child.steps, child.cfg, child.sampler, child.width) == (
        parent.steps,
        parent.cfg,
        parent.sampler,
        parent.width,
    )
    assert child.file_key is not None
    assert fixed.id in child.file_key
    assert child.file_key.endswith(f"_0001_{parent.seed + 1_000_000}.png")

    # a second fork of the same source gets its own batch, and its own seed range -
    # the fork ordinal (2) multiplies the offset, so #fix2 never collides with #fix1
    again = plan_from_fix(rt.repo, source.name, rt.config)
    assert again.name == "fix-source#fix2"
    assert again.id not in {source.id, fixed.id}
    again_child = rt.repo.images(batch_id=again.id)[0]
    assert again_child.seed == parent.seed + 2_000_000
    assert again_child.seed != child.seed


def test_from_fix_requires_fix_images(workspace: Path) -> None:
    rt = open_runtime(workspace / "skua.toml")
    source = plan_batch(rt.repo, load_spec(workspace / "spec.yaml"), rt.config)
    with pytest.raises(SkuaError, match="no qc_fix images"):
        plan_from_fix(rt.repo, source.id, rt.config)


def test_from_fix_children_generate(workspace: Path) -> None:
    rt = open_runtime(workspace / "skua.toml")
    client = RealComfyClient(rt.config.comfy.base_url, rt.config.comfy)
    source = plan_batch(rt.repo, load_spec(workspace / "spec.yaml"), rt.config)
    run_batch(rt.repo, rt.storage, client, source.id, rt.config)

    for row in rt.repo.images(batch_id=source.id):
        rt.repo.transition(row.id, allowed_from={"generated"}, to="qc_auto_fail", actor="qc.auto")
        rt.repo.transition(row.id, allowed_from={"qc_auto_fail"}, to="qc_fix", actor="qc.review")

    fixed = plan_from_fix(rt.repo, source.id, rt.config)
    report = run_batch(rt.repo, rt.storage, client, fixed.id, rt.config)

    assert (report.generated, report.failed) == (2, 0)
    for row in rt.repo.images(batch_id=fixed.id):
        assert row.status == "generated"
        assert row.file_key is not None and rt.storage.local_path(row.file_key).exists()
