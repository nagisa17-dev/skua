"""`pipeline --config X <subcommand>` must reach every subcommand, not just the ones
that remembered to plumb their own `--config` flag through by hand. `generate`,
`qc auto`/`report`/`calibrate` keep their own `--config` (for direct/scripted
invocation without the root command) but now fall back to the root callback's value
when their own flag isn't given; `qc review`/`export`/`storage sync` never had their
own flag and now read the root value unconditionally. These tests exercise that
fallback through the root `pipeline` command, passing `--config` only at the root.
"""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from skua.cli import app
from skua.db.engine import connect
from skua.db.repo import Repo

runner = CliRunner()

SPEC_YAML = """
name: propagation-demo
model: m.safetensors
prompt_template: "{character}, {hair}"
variables:
  character: ["char01"]
  hair: ["long black hair"]
params: {steps: 4, cfg: 6.0, sampler: dpmpp_2m, scheduler: karras, width: 1024, height: 1024}
seeds: {policy: incrementing, base: 300, per_variant: 2}
"""


def _write_config(tmp_path: Path) -> tuple[Path, Path, Path]:
    data_root = tmp_path / "custom-data-root"
    db_path = data_root / "skua.db"
    config_file = tmp_path / "skua.toml"
    config_file.write_text(
        f'[paths]\ndata_root = "{data_root}"\ndb_path = "{db_path}"\n', encoding="utf-8"
    )
    return config_file, data_root, db_path


def test_root_config_reaches_generate_without_its_own_config_flag(tmp_path: Path) -> None:
    config_file, _data_root, db_path = _write_config(tmp_path)
    spec_file = tmp_path / "spec.yaml"
    spec_file.write_text(SPEC_YAML, encoding="utf-8")

    assert not db_path.exists()
    result = runner.invoke(
        app, ["--config", str(config_file), "generate", str(spec_file), "--plan-only"]
    )
    assert result.exit_code == 0, result.output

    # The batch was planned into the root --config's data_root/db_path, not the
    # default ./data/skua.db - proof the root flag reached `generate`'s own
    # `open_runtime` call even though `generate` was not given its own `--config`.
    assert db_path.exists()
    conn = connect(db_path)
    try:
        repo = Repo(conn)
        batch = repo.find_batch("propagation-demo")
        assert batch.planned_count == 2
    finally:
        conn.close()


def test_root_config_reaches_qc_report_without_its_own_config_flag(tmp_path: Path) -> None:
    config_file, _data_root, _db_path = _write_config(tmp_path)
    spec_file = tmp_path / "spec.yaml"
    spec_file.write_text(SPEC_YAML, encoding="utf-8")

    plan = runner.invoke(
        app, ["--config", str(config_file), "generate", str(spec_file), "--plan-only"]
    )
    assert plan.exit_code == 0, plan.output

    result = runner.invoke(
        app, ["--config", str(config_file), "qc", "report", "--batch", "propagation-demo"]
    )
    # The batch is found (it lives under the root --config's db) but has no QC
    # results yet - a "no batch matches" error would mean qc report fell back to the
    # default ./data/skua.db instead of honouring the root --config.
    assert "no batch matches" not in result.output
    assert "no qc results" in result.output
    assert result.exit_code == 1
