from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from skua.cli import app
from skua.comfy.http_client import RealComfyClient
from skua.config import load_config
from skua.db.engine import connect
from skua.db.repo import Repo
from skua.generate.runner import plan_batch, run_batch
from skua.generate.spec import load_spec
from skua.qc.engine import run_qc
from skua.storage.local import LocalStorage
from skua.train import embed

runner = CliRunner()

SPEC = {
    "version": 1,
    "name": "dataset-char01-test",
    "workflow": "sdxl_txt2img",
    "model": "sd_xl_base_1.0.safetensors",
    "content_grade": "general",
    "loras": [],
    "prompt_template": "{character}, 1girl, solo, {hair}, {outfit}, {setting}, {style}",
    "negative_prompt": "lowres",
    "variables": {
        "character": ["char01, blue eyes"],
        "hair": ["long black hair"],
        "outfit": ["white blouse", "black turtleneck", "beige trench coat", "burgundy dress"],
        "setting": ["plain seamless studio backdrop"],
        "style": ["photorealistic"],
    },
    "params": {
        "steps": 4,
        "cfg": 6.0,
        "sampler": "dpmpp_2m",
        "scheduler": "karras",
        "width": 1024,
        "height": 1024,
    },
    "expand": "matrix",
    "count": None,
    "seeds": {"policy": "incrementing", "base": 5000000, "per_variant": 1},
    "qc": {"phash": {"max_similarity": 0.98, "blocking": False}, "face": {"enabled": False}},
}


class StubEmbedder:
    """Mean-RGB embedding: deterministic, no [train] extra, and different mock renders
    genuinely produce different vectors, so the ordering under test is real."""

    dimension = 3

    def embed_images(self, images):
        out = []
        for image in images:
            arr = np.asarray(image.convert("RGB"), dtype=np.float64)
            vec = arr.reshape(-1, 3).mean(axis=0)
            norm = float(np.linalg.norm(vec)) or 1.0
            out.append(tuple(float(v / norm) for v in vec))
        return out


@pytest.fixture
def project(tmp_path, mock_comfy_url, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    Path("skua.toml").write_text(
        "[paths]\n"
        'data_root = "./data"\n'
        'db_path = "./data/skua.db"\n'
        "[comfy]\n"
        f'base_url = "{mock_comfy_url}"\n'
        "[train]\n"
        "identity_min = 0.0\n"
        "near_dup_max = 0.999\n"
        "dataset_count = 3\n",
        encoding="utf-8",
    )
    Path("spec.yaml").write_text(yaml.safe_dump(SPEC, sort_keys=False), encoding="utf-8")
    return tmp_path


def _generate_and_qc(project) -> str:
    cfg = load_config()
    conn = connect(Path(cfg.paths.db_path))
    try:
        repo = Repo(conn)
        storage = LocalStorage(Path(cfg.paths.data_root))
        batch = plan_batch(repo, load_spec(Path("spec.yaml")), cfg, spec_path="spec.yaml")
        client = RealComfyClient(cfg.comfy.base_url, cfg.comfy)
        run_batch(repo, storage, client, batch.id, cfg)
        run_qc(repo, storage, batch.id, cfg)
        passed = repo.images(batch_id=batch.id, status="qc_auto_pass")
        assert len(passed) >= 3, f"only {len(passed)} candidates passed QC"
        return batch.id
    finally:
        conn.close()


@pytest.fixture
def stub_clip(monkeypatch):
    monkeypatch.setattr(embed, "load_clip_embedder", lambda *a, **k: StubEmbedder())
    monkeypatch.setattr(embed, "open_face_detector", lambda *a, **k: None)
    from skua.train import _deps

    monkeypatch.setattr(_deps, "TRAIN_MODULES", ())  # pretend the extra is installed


def test_dataset_build_produces_a_trainable_layout(project, stub_clip):
    batch_id = _generate_and_qc(project)
    result = runner.invoke(app, ["dataset", "build", "--batches", batch_id])
    assert result.exit_code == 0, result.output

    root = project / "data" / "train" / "char01_lora" / "current"
    images = sorted((root / "img").iterdir())
    captions = sorted((root / "captions").iterdir())
    assert len(images) == 3
    assert [p.suffix for p in images] == [".png"] * 3
    assert {p.stem for p in captions} == {p.stem for p in images}
    for path in captions:
        text = path.read_text(encoding="utf-8")
        assert text.startswith("char01, 1girl, long black hair, blue eyes, ")
        assert text.endswith(", photorealistic")


def test_manifest_is_reproducible_and_complete(project, stub_clip):
    batch_id = _generate_and_qc(project)
    runner.invoke(app, ["dataset", "build", "--batches", batch_id])
    manifest = json.loads(
        (project / "data" / "train" / "char01_lora" / "current" / "manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest["count"] == 3
    assert manifest["caption_mode"] == "instance_prompt"
    names = {row["file_name"] for row in manifest["images"]}
    assert names == {
        p.name for p in (project / "data" / "train" / "char01_lora" / "current" / "img").iterdir()
    }
    assert all(row["seed"] >= 5000000 for row in manifest["images"])


def _without_selected_at(images):
    """`selected_at` is the export timestamp, not a curation output - it is expected to
    differ between two separate `dataset build` invocations even over the same pool."""
    return [{k: v for k, v in row.items() if k != "selected_at"} for row in images]


def test_build_is_deterministic_across_runs(project, stub_clip):
    batch_id = _generate_and_qc(project)
    runner.invoke(app, ["dataset", "build", "--batches", batch_id])
    first = (project / "data" / "train" / "char01_lora" / "current" / "manifest.json").read_text()
    runner.invoke(app, ["dataset", "build", "--batches", batch_id])
    second = (project / "data" / "train" / "char01_lora" / "current" / "manifest.json").read_text()
    first_images = json.loads(first)["images"]
    second_images = json.loads(second)["images"]
    assert _without_selected_at(first_images) == _without_selected_at(second_images)
    assert all(row["selected_at"] for row in first_images)


def test_dry_run_writes_nothing(project, stub_clip):
    batch_id = _generate_and_qc(project)
    result = runner.invoke(app, ["dataset", "build", "--batches", batch_id, "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "nothing written" in result.output
    assert not (project / "data" / "train").exists()


def test_shortfall_exits_1_and_advises(project, stub_clip):
    batch_id = _generate_and_qc(project)
    result = runner.invoke(app, ["dataset", "build", "--batches", batch_id, "--count", "99"])
    assert result.exit_code == 1
    assert "short by" in result.output


def test_unknown_batch_is_a_single_line_error(project, stub_clip):
    result = runner.invoke(app, ["dataset", "build", "--batches", "nope"])
    assert result.exit_code == 1
    assert "Traceback" not in result.output


# --------------------------------------------------------------------------- --favorites


def test_batches_and_favorites_together_is_rejected(project, stub_clip):
    batch_id = _generate_and_qc(project)
    result = runner.invoke(app, ["dataset", "build", "--batches", batch_id, "--favorites"])
    assert result.exit_code == 1
    assert "exactly one of --batches or --favorites" in result.output
    assert "Traceback" not in result.output


def test_neither_batches_nor_favorites_is_rejected(project, stub_clip):
    result = runner.invoke(app, ["dataset", "build"])
    assert result.exit_code == 1
    assert "exactly one of --batches or --favorites" in result.output


def test_favorites_with_none_marked_is_a_single_line_error(project, stub_clip):
    _generate_and_qc(project)
    result = runner.invoke(app, ["dataset", "build", "--favorites"])
    assert result.exit_code == 1
    assert "no favourited" in result.output
    assert "Traceback" not in result.output


def test_favorites_sources_regardless_of_qc_status_and_reports_the_shortfall_in_qc(
    project, stub_clip
):
    """--favorites must pull in a favourited image even when it never passed (or never
    ran through) automatic QC -- an explicit human 재학습 후보 mark outranks auto-QC --
    and the curation report must say how many of the favourited pool are like that."""
    batch_id = _generate_and_qc(project)
    cfg = load_config()
    conn = connect(Path(cfg.paths.db_path))
    try:
        repo = Repo(conn)
        passed = repo.images(batch_id=batch_id, status="qc_auto_pass")
        assert len(passed) >= 3
        for image in passed[:2]:
            repo.set_favorite(image.id, True)
        # Force one favourited image out of qc_auto_pass, without going through QC again,
        # to stand in for "favourited but not (or not yet) auto-QC-passed".
        demoted = passed[2]
        repo.force_status(demoted.id, "qc_reject", actor="test")
        repo.set_favorite(demoted.id, True)
    finally:
        conn.close()

    result = runner.invoke(app, ["dataset", "build", "--favorites", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "candidate pool" in result.output
    assert "3" in result.output  # all 3 favourited images sourced, regardless of status
    assert "favorites without qc_auto_pass" in result.output


def _favorite_one_of_each_character() -> None:
    """Favourite `passed[0]` (its own char01 identity) and `passed[1]` (relabelled
    char02) -- both drawn from early in `seq`/`id` order so neither is a plausible pick
    for `_resolve_reference`'s "newest qc_auto_pass char01 row" fallback (ids are
    ULIDs assigned in seq order within one batch, so the tie-break skews toward the
    last-seq row) -- keeping these tests independent of which row ends up as the
    reference image."""
    cfg = load_config()
    conn = connect(Path(cfg.paths.db_path))
    try:
        repo = Repo(conn)
        batch = repo.batches(limit=1)[0]
        passed = repo.images(batch_id=batch.id, status="qc_auto_pass")
        assert len(passed) >= 3
        repo.set_favorite(passed[0].id, True)  # char01 (default images.character)
        conn.execute("UPDATE images SET character = 'char02' WHERE id = ?", (passed[1].id,))
        repo.set_favorite(passed[1].id, True)  # char02
    finally:
        conn.close()


def test_favorites_default_character_scope_excludes_other_characters(project, stub_clip):
    """`--character` defaults to the pipeline's `CHARACTER` constant -- today's
    char01-only behavior, unchanged -- so a favourited char02 image must not be sourced."""
    _generate_and_qc(project)
    _favorite_one_of_each_character()

    result = runner.invoke(app, ["dataset", "build", "--favorites"])
    assert "Traceback" not in result.output
    images = list((project / "data" / "train" / "char01_lora" / "current" / "img").iterdir())
    assert len(images) == 1


def test_favorites_empty_character_is_character_agnostic(project, stub_clip):
    """`--character ""` drops the character filter entirely -- both the char01 and the
    char02 favourite are sourced."""
    _generate_and_qc(project)
    _favorite_one_of_each_character()

    result = runner.invoke(app, ["dataset", "build", "--favorites", "--character", ""])
    assert "Traceback" not in result.output
    images = list((project / "data" / "train" / "char01_lora" / "current" / "img").iterdir())
    assert len(images) == 2


# --------------------------------------------------------------------------- excluded (✕)


def test_batches_sourcing_drops_an_excluded_image_and_reports_the_count(project, stub_clip):
    """A reviewer's ✕ outranks auto-QC the same way ★ does, just in the other direction:
    `--batches` must not source an excluded image even though it is qc_auto_pass, and the
    curation table must say how many were dropped that way (mirrors "favorites without
    qc_auto_pass")."""
    batch_id = _generate_and_qc(project)
    cfg = load_config()
    conn = connect(Path(cfg.paths.db_path))
    try:
        repo = Repo(conn)
        passed = repo.images(batch_id=batch_id, status="qc_auto_pass")
        assert len(passed) >= 3
        repo.set_excluded(passed[0].id, True)
    finally:
        conn.close()

    result = runner.invoke(app, ["dataset", "build", "--batches", batch_id, "--count", "2"])
    assert result.exit_code == 0, result.output
    assert "excluded (제외)" in result.output
    images = list((project / "data" / "train" / "char01_lora" / "current" / "img").iterdir())
    assert len(images) == 2
    manifest = json.loads(
        (project / "data" / "train" / "char01_lora" / "current" / "manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert passed[0].id not in {row["image_id"] for row in manifest["images"]}


def test_favorites_sourcing_drops_a_legacy_row_marked_both_favorite_and_excluded(
    project, stub_clip
):
    """Codex directive (a): `favorite=1 AND excluded=1` is a state Repo itself never
    writes (set_favorite/set_excluded each clear the other), but a pre-0004/pre-invariant
    row edited directly could carry it. The resolution --favorites commits to is ✕ wins:
    such a row must not be sourced, exactly as if only `excluded` had been set."""
    batch_id = _generate_and_qc(project)
    cfg = load_config()
    conn = connect(Path(cfg.paths.db_path))
    try:
        repo = Repo(conn)
        passed = repo.images(batch_id=batch_id, status="qc_auto_pass")
        assert len(passed) >= 1
        repo.set_favorite(passed[0].id, True)
        conn.execute("UPDATE images SET excluded = 1 WHERE id = ?", (passed[0].id,))
        conn.commit()
    finally:
        conn.close()

    result = runner.invoke(app, ["dataset", "build", "--favorites"])
    assert result.exit_code == 1
    assert "no favourited" in result.output
    assert "Traceback" not in result.output
