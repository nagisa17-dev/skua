from __future__ import annotations

import json

import pytest

from skua.generate.matrix import expand
from skua.generate.spec import parse_spec
from skua.train import evaluate
from skua.train.evaluate import EVAL_PROMPTS, ImageScore, build_report, strength_slug


def score(test_id: str, identity: float, qc_passed: bool = True) -> ImageScore:
    return ImageScore(
        image_id=f"IMG-{test_id}",
        test_id=test_id,
        identity=identity,
        qc_passed=qc_passed,
        file_key=f"generated/{test_id}.png",
    )


# ------------------------------------------------------------------ prompts


def test_there_are_exactly_three_pinned_prompts():
    assert [test_id for test_id, _ in EVAL_PROMPTS] == ["T1", "T2", "T3"]


def test_every_prompt_leads_with_the_trigger_and_the_canonical_descriptor():
    for _, prompt in EVAL_PROMPTS:
        assert prompt.startswith("char01, 1girl, solo, long black hair, blue eyes, ")


def test_prompts_are_distinct():
    assert len({prompt for _, prompt in EVAL_PROMPTS}) == 3


# ------------------------------------------------------------------ spec generation


@pytest.mark.parametrize(
    ("strength", "slug"), [(0.7, "s070"), (0.8, "s080"), (0.9, "s090"), (1.0, "s100")]
)
def test_strength_slug(strength, slug):
    assert strength_slug(strength) == slug


def test_eval_spec_is_a_valid_batch_spec_producing_three_images():
    raw = evaluate.build_eval_spec(
        strength=0.8, lora_name="char01_lora.safetensors", model="sd_xl_base_1.0.safetensors"
    )
    spec = parse_spec(raw)
    planned = expand(spec)
    assert len(planned) == 3
    assert [item.prompt for item in planned] == [prompt for _, prompt in EVAL_PROMPTS]


def test_eval_spec_carries_exactly_one_lora_at_the_requested_strength():
    spec = parse_spec(
        evaluate.build_eval_spec(
            strength=0.7, lora_name="char01_lora.safetensors", model="m.safetensors"
        )
    )
    assert len(spec.loras) == 1
    assert spec.loras[0].name == "char01_lora.safetensors"
    assert spec.loras[0].strength == 0.7


def test_eval_spec_names_and_seeds_are_disjoint_per_strength():
    seeds: list[int] = []
    names: set[str] = set()
    for strength in (0.7, 0.8, 0.9):
        spec = parse_spec(
            evaluate.build_eval_spec(
                strength=strength, lora_name="l.safetensors", model="m.safetensors"
            )
        )
        names.add(spec.name)
        seeds.extend(item.seed for item in expand(spec))
    assert len(names) == 3
    assert len(seeds) == len(set(seeds)) == 9


def test_eval_spec_keeps_the_character_variable_for_the_filename_slug():
    spec = parse_spec(
        evaluate.build_eval_spec(strength=0.8, lora_name="l.safetensors", model="m.safetensors")
    )
    assert spec.variables["character"] == ["char01, blue eyes"]
    assert [item.vars["character"] for item in expand(spec)] == ["char01, blue eyes"] * 3


def test_eval_spec_golden(golden):
    golden(
        "train/eval_spec_s080.json",
        evaluate.build_eval_spec(
            strength=0.8, lora_name="char01_lora.safetensors", model="sd_xl_base_1.0.safetensors"
        ),
    )


def test_write_eval_specs_writes_one_file_per_strength(tmp_path):
    written = evaluate.write_eval_specs(
        tmp_path, lora_name="l.safetensors", model="m.safetensors", strengths=[0.7, 0.8, 0.9]
    )
    assert [strength for strength, _ in written] == [0.7, 0.8, 0.9]
    assert [path.name for _, path in written] == [
        "eval_char01_s070.yaml",
        "eval_char01_s080.yaml",
        "eval_char01_s090.yaml",
    ]
    from skua.generate.spec import load_spec

    assert load_spec(written[1][1]).loras[0].strength == 0.8


def test_test_id_lookup_from_generation_vars():
    assert evaluate.test_id_for({"scene": EVAL_PROMPTS[1][1]}) == "T2"
    assert evaluate.test_id_for({"scene": "something else"}) == "?"
    assert evaluate.test_id_for({}) == "?"


# ------------------------------------------------------------------ report math


def test_mean_identity_and_qc_pass_rate():
    report = build_report(
        {0.8: [score("T1", 0.80), score("T2", 0.70), score("T3", 0.60, qc_passed=False)]},
        dataset_count=110,
        checkpoint=None,
    )
    strength = report.strengths[0]
    assert strength.mean_identity == pytest.approx(0.70)
    assert strength.qc_pass_rate == pytest.approx(2 / 3)


def test_verdict_pass_needs_both_identity_and_qc():
    passing = build_report(
        {0.8: [score("T1", 0.75), score("T2", 0.72), score("T3", 0.71)]},
        dataset_count=110,
        checkpoint=None,
    ).strengths[0]
    assert passing.verdict == "PASS"


def test_verdict_is_borderline_between_the_two_thresholds():
    report = build_report(
        {0.8: [score("T1", 0.66), score("T2", 0.65), score("T3", 0.64)]},
        dataset_count=110,
        checkpoint=None,
    ).strengths[0]
    assert report.verdict == "BORDERLINE"


def test_verdict_fails_below_the_borderline_threshold():
    report = build_report(
        {0.8: [score("T1", 0.50), score("T2", 0.55), score("T3", 0.52)]},
        dataset_count=110,
        checkpoint=None,
    ).strengths[0]
    assert report.verdict == "FAIL"


def test_good_identity_but_failing_qc_is_not_a_pass():
    report = build_report(
        {0.8: [score("T1", 0.90, False), score("T2", 0.90, False), score("T3", 0.90)]},
        dataset_count=110,
        checkpoint=None,
    ).strengths[0]
    assert report.mean_identity == pytest.approx(0.90)
    assert report.verdict == "BORDERLINE"


def _full_set(identity: float) -> list[ImageScore]:
    """One T1, one T2, one T3, all at the same identity score - satisfies I2's
    exactly-one-of-each-test-id requirement so `mean_identity` equals `identity`."""
    return [score("T1", identity), score("T2", identity), score("T3", identity)]


def test_best_strength_is_the_highest_mean_identity():
    report = build_report(
        {
            0.7: _full_set(0.60),
            0.8: _full_set(0.80),
            0.9: _full_set(0.70),
        },
        dataset_count=110,
        checkpoint=None,
    )
    assert report.best is not None
    assert report.best.strength == 0.8
    assert report.overall_verdict == "PASS"
    assert [s.strength for s in report.strengths] == [0.7, 0.8, 0.9]  # ascending, not by score


def test_overall_verdict_is_the_best_strengths_verdict():
    report = build_report(
        {0.7: _full_set(0.30), 0.8: _full_set(0.65)},
        dataset_count=110,
        checkpoint=None,
    )
    assert report.overall_verdict == "BORDERLINE"


def test_an_empty_strength_scores_zero_and_fails():
    report = build_report({0.8: []}, dataset_count=110, checkpoint=None).strengths[0]
    assert report.mean_identity == 0.0
    assert report.qc_pass_rate == 0.0
    assert report.verdict == "FAIL"
    assert report.integrity_error is not None  # missing all of T1/T2/T3


def test_report_with_no_strengths_has_no_best():
    report = build_report({}, dataset_count=110, checkpoint=None)
    assert report.best is None
    assert report.overall_verdict == "FAIL"


def test_best_skips_a_strength_with_an_integrity_error_even_at_a_higher_identity():
    """A strength missing T3 (integrity error) must never be picked as "best" just
    because its raw mean_identity over T1+T2 alone looks high - that number was never
    computed over the required T1/T2/T3 set."""
    report = build_report(
        {
            0.7: _full_set(0.75),
            0.8: [score("T1", 0.99), score("T2", 0.99)],  # missing T3
        },
        dataset_count=110,
        checkpoint=None,
    )
    assert report.best is not None
    assert report.best.strength == 0.7
    assert report.overall_verdict == "PASS"


def test_best_is_none_when_every_strength_has_an_integrity_error():
    report = build_report(
        {
            0.7: [score("T1", 0.95)],
            0.8: [score("T1", 0.95), score("T1", 0.95), score("T2", 0.95), score("T3", 0.95)],
        },
        dataset_count=110,
        checkpoint=None,
    )
    assert report.best is None
    assert report.overall_verdict == "FAIL"
    assert all(s.integrity_error is not None for s in report.strengths)


# ------------------------------------------------------------------ I2: test-id integrity


def test_exactly_one_of_each_test_id_has_no_integrity_error():
    report = build_report(
        {0.8: [score("T1", 0.9), score("T2", 0.9), score("T3", 0.9)]},
        dataset_count=110,
        checkpoint=None,
    ).strengths[0]
    assert report.integrity_error is None
    assert report.verdict == "PASS"


def test_missing_test_id_fails_even_with_high_identity():
    """Two out of three T-ids, both near 1.0 identity, must still FAIL - averaging a
    partial set would silently hide that a whole test prompt never got scored."""
    report = build_report(
        {0.8: [score("T1", 0.95), score("T2", 0.95)]}, dataset_count=110, checkpoint=None
    ).strengths[0]
    assert report.verdict == "FAIL"
    assert report.integrity_error is not None
    assert "T3" in report.integrity_error


def test_duplicate_test_id_fails_even_with_all_three_present():
    report = build_report(
        {
            0.8: [
                score("T1", 0.95),
                score("T1", 0.95),
                score("T2", 0.95),
                score("T3", 0.95),
            ]
        },
        dataset_count=110,
        checkpoint=None,
    ).strengths[0]
    assert report.verdict == "FAIL"
    assert report.integrity_error is not None
    assert "T1" in report.integrity_error


def test_unrecognised_test_id_fails():
    report = build_report(
        {0.8: [score("T1", 0.95), score("T2", 0.95), score("?", 0.95)]},
        dataset_count=110,
        checkpoint=None,
    ).strengths[0]
    assert report.verdict == "FAIL"
    assert report.integrity_error is not None


# ------------------------------------------------------------------ I5: identity_pass threading


def test_build_report_threads_a_custom_identity_pass_threshold():
    report = build_report(
        {0.8: [score("T1", 0.65), score("T2", 0.65), score("T3", 0.65)]},
        dataset_count=110,
        checkpoint=None,
        identity_pass=0.60,
    ).strengths[0]
    assert report.identity_pass == 0.60
    assert report.verdict == "PASS"  # would be BORDERLINE at the 0.70 module default


def test_build_report_defaults_identity_pass_to_the_module_constant():
    report = build_report(
        {0.8: [score("T1", 0.75), score("T2", 0.75), score("T3", 0.75)]},
        dataset_count=110,
        checkpoint=None,
    ).strengths[0]
    assert report.identity_pass == evaluate.IDENTITY_PASS


# ------------------------------------------------------------------ C3: lora_digest identity


def test_lora_digest_changes_the_spec_name_and_therefore_the_hash():
    from skua.generate.spec import parse_spec
    from skua.generate.spec import spec_hash as compute_spec_hash

    plain = parse_spec(
        evaluate.build_eval_spec(strength=0.8, lora_name="l.safetensors", model="m.safetensors")
    )
    digested = parse_spec(
        evaluate.build_eval_spec(
            strength=0.8,
            lora_name="l.safetensors",
            model="m.safetensors",
            lora_digest="deadbeef1234",
        )
    )
    assert plain.name != digested.name
    assert "deadbeef1234" in digested.name
    assert compute_spec_hash(plain) != compute_spec_hash(digested)


def test_lora_digest_does_not_change_the_seeds():
    from skua.generate.matrix import expand
    from skua.generate.spec import parse_spec

    plain = expand(
        parse_spec(
            evaluate.build_eval_spec(strength=0.8, lora_name="l.safetensors", model="m.safetensors")
        )
    )
    digested = expand(
        parse_spec(
            evaluate.build_eval_spec(
                strength=0.8, lora_name="l.safetensors", model="m.safetensors", lora_digest="abc123"
            )
        )
    )
    assert [item.seed for item in plain] == [item.seed for item in digested]


def test_write_eval_specs_folds_the_digest_into_every_strength(tmp_path):
    written = evaluate.write_eval_specs(
        tmp_path,
        lora_name="l.safetensors",
        model="m.safetensors",
        strengths=[0.7, 0.8],
        lora_digest="cafef00dbeef",
    )
    from skua.generate.spec import load_spec

    for _, path in written:
        assert "cafef00dbeef" in load_spec(path).name


# ------------------------------------------------------------------ centroid


class StubEmbedder:
    dimension = 2

    def __init__(self, vectors) -> None:
        self._vectors = list(vectors)
        self.calls = 0

    def embed_images(self, images):
        start = self.calls
        self.calls += len(images)
        return self._vectors[start : self.calls]


def _manifest(tmp_path, names):
    image_dir = tmp_path / "img"
    image_dir.mkdir()
    from PIL import Image as PILImage

    for name in names:
        PILImage.new("RGB", (16, 16), (10, 20, 30)).save(image_dir / name)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {"version": 1, "count": len(names), "images": [{"file_name": n} for n in names]}
        ),
        encoding="utf-8",
    )
    return manifest, image_dir


def test_centroid_is_the_normalised_mean_of_the_dataset(tmp_path):
    manifest, image_dir = _manifest(tmp_path, ["a.png", "b.png"])
    embedder = StubEmbedder([(1.0, 0.0), (0.0, 1.0)])
    vector = evaluate.load_dataset_centroid(manifest, image_dir, embedder)
    assert vector == pytest.approx((0.7071067811865475, 0.7071067811865475))


def test_centroid_is_cached_and_reused(tmp_path):
    manifest, image_dir = _manifest(tmp_path, ["a.png"])
    cache = tmp_path / "centroid.json"
    first = evaluate.load_dataset_centroid(
        manifest, image_dir, StubEmbedder([(1.0, 0.0)]), cache_path=cache
    )
    assert cache.is_file()
    # A stub with no vectors left would raise if it were called again.
    second = evaluate.load_dataset_centroid(manifest, image_dir, StubEmbedder([]), cache_path=cache)
    assert first == second


def test_a_stale_cache_is_recomputed(tmp_path):
    manifest, image_dir = _manifest(tmp_path, ["a.png"])
    cache = tmp_path / "centroid.json"
    cache.write_text(json.dumps({"manifest_sha256": "stale", "vector": [9.0, 9.0]}), "utf-8")
    vector = evaluate.load_dataset_centroid(
        manifest, image_dir, StubEmbedder([(1.0, 0.0)]), cache_path=cache
    )
    assert vector == pytest.approx((1.0, 0.0))


def test_a_manifest_naming_a_missing_image_is_a_clear_error(tmp_path):
    manifest, image_dir = _manifest(tmp_path, ["a.png"])
    (image_dir / "a.png").unlink()
    from skua.errors import SkuaError

    with pytest.raises(SkuaError, match=r"a\.png"):
        evaluate.load_dataset_centroid(manifest, image_dir, StubEmbedder([(1.0, 0.0)]))


# ------------------------------------------------------------------ CLI


def test_lora_test_without_a_dataset_is_a_single_line_error(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from skua.cli import app
    from skua.train import _deps

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(_deps, "TRAIN_MODULES", ())
    result = CliRunner().invoke(app, ["lora", "test"])
    assert result.exit_code == 1
    assert "pipeline dataset build" in result.output
    assert "Traceback" not in result.output


def test_lora_test_reports_a_missing_lora_file(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from skua.cli import app
    from skua.train import _deps

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(_deps, "TRAIN_MODULES", ())
    content_dir = tmp_path / "data" / "train" / "char01_lora" / "current"
    content_dir.mkdir(parents=True)
    (content_dir / "manifest.json").write_text('{"version": 1, "count": 0, "images": []}', "utf-8")
    (tmp_path / "loras").mkdir()
    (tmp_path / "skua.toml").write_text(
        f'[train]\ncomfy_loras_dir = "{tmp_path / "loras"}"\n', encoding="utf-8"
    )
    result = CliRunner().invoke(app, ["lora", "test"])
    assert result.exit_code == 1
    assert "pipeline lora train" in result.output
