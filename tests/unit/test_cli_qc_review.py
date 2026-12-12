from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from skua.cli import app
from skua.db.engine import connect
from skua.db.repo import Repo

runner = CliRunner()


def test_qc_review_boots_uvicorn_with_resolved_batch(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "skua.db"
    data_root = tmp_path / "data"
    conn = connect(db_path)
    repo = Repo(conn)
    batch = repo.create_batch(
        name="demo-batch",
        spec_path=None,
        spec_json="{}",
        spec_hash="hash123",
        workflow_template="sdxl_txt2img",
        planned_count=0,
    )
    conn.close()

    monkeypatch.setenv("SKUA__PATHS__DB_PATH", str(db_path))
    monkeypatch.setenv("SKUA__PATHS__DATA_ROOT", str(data_root))

    calls = {}

    def fake_run(app_obj, host, port):
        calls["app_obj"] = app_obj
        calls["host"] = host
        calls["port"] = port

    opened = {}

    def fake_open(url):
        opened["url"] = url

    monkeypatch.setattr("skua.cli.uvicorn.run", fake_run)
    monkeypatch.setattr("skua.cli.webbrowser.open", fake_open)

    result = runner.invoke(
        app, ["qc", "review", "--batch", "demo-batch", "--port", "9999", "--open"]
    )

    assert result.exit_code == 0, result.output
    assert calls["port"] == 9999
    assert calls["app_obj"] is not None
    assert batch.id in opened["url"]
    assert "9999" in opened["url"]
