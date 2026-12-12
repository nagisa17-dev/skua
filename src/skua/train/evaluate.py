"""LoRA evaluation: T1-T3 x strength, scored against the training set's identity centroid.

Why one spec per strength: `BatchSpec.loras` is a fixed list on the spec, not a variable
axis - `skua.generate.matrix.expand` only varies `variables` and list-valued `params`.
LoRA strength therefore cannot be a matrix axis, and {0.7, 0.8, 0.9} x 3 prompts = 9
images means three 3-image batches, not one 9-image batch. That is also the better
shape: each strength gets its own batch id, its own QC run and its own row in the report.

Prompts: the design spec cites "the original document §7.3" for T1-T3. That document is
not in this repository, so the three prompts are pinned here instead of being reinvented
per run - they are the golden contract in tests/unit/test_train_evaluate.py. Each probes
a different way an identity LoRA fails: T1 recalls the training distribution, T2 has to
generalise to an outfit and a setting that appear nowhere in the training set, and T3
fills the frame with the face, where identity drift is most visible.

Scoring: `identity_score` is the cosine similarity between the output's face-cropped CLIP
embedding and the centroid of the training set's embeddings - the same embed.py path the
dataset was curated with, so the two numbers are directly comparable. The pass threshold
is 0.70, the design spec's stated approximation of "face match 4/5" from §7.4.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from skua.errors import SkuaError
from skua.train import embed
from skua.train.captions import CHARACTER
from skua.train.embed import Vector

# Pinned here; see the module docstring. Every prompt leads with the trigger and the
# canonical char01 descriptor (design spec §0 row 8), because that is what training bound.
EVAL_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "T1",
        "char01, 1girl, solo, long black hair, blue eyes, "
        "white blouse and navy pleated skirt, plain seamless studio backdrop, "
        "standing, looking at camera, soft key light with gentle fill, "
        "waist-up framing, eye level, photorealistic, detailed skin",
    ),
    (
        "T2",
        "char01, 1girl, solo, long black hair, blue eyes, "
        "red silk evening gown, hotel ballroom with chandeliers, "
        "standing, three-quarter view, looking at camera, warm tungsten light, "
        "full body framing, eye level, photorealistic, detailed skin",
    ),
    (
        "T3",
        "char01, 1girl, solo, long black hair, blue eyes, "
        "black turtleneck, softly blurred neutral background, "
        "head and shoulders, looking at camera, neutral expression, "
        "soft beauty light with catchlights, close-up portrait, eye level, "
        "photorealistic, detailed skin",
    ),
)

EVAL_SEED_BASE = 7_000_000
# Every strength gets its own 1000-wide seed window so nine images never share a seed.
EVAL_SEED_STRIDE = 1_000
EVAL_NEGATIVE_PROMPT = (
    "lowres, bad anatomy, bad hands, extra fingers, blurry, watermark, text, logo,"
    " multiple people, cropped head"
)

# Design spec §3: "original §7.4 criterion (face match 4/5 ~= identity_score 0.70)".
IDENTITY_PASS = 0.70
IDENTITY_BORDERLINE = 0.60
# Two of three test prompts must survive automatic QC. One QC failure out of three is a
# bad draw; two is the LoRA damaging the base model.
QC_PASS_MIN = 2.0 / 3.0


def strength_slug(strength: float) -> str:
    """`0.8 -> "s080"` - filename- and batch-name-safe, sorts correctly."""
    return f"s{round(strength * 100):03d}"


def test_id_for(variables: Mapping[str, str]) -> str:
    """Map a generated image's `scene` variable back to its T-id; `"?"` if unrecognised."""
    scene = str(variables.get("scene", ""))
    for test_id, prompt in EVAL_PROMPTS:
        if prompt == scene:
            return test_id
    return "?"


def build_eval_spec(
    *,
    strength: float,
    lora_name: str,
    model: str,
    lora_digest: str = "",
    negative_prompt: str = EVAL_NEGATIVE_PROMPT,
) -> dict[str, Any]:
    """A `BatchSpec` mapping generating T1-T3 at one LoRA strength.

    `character` is declared but not referenced by the template: `BatchSpec` requires it
    (images.character is NOT NULL and drives the filename slug) while the prompt itself
    is the pinned T-prompt verbatim, which already carries the trigger. As a single-value
    axis it multiplies the matrix by one, so the expansion is exactly the three scenes.

    `lora_digest` (first 12 hex chars of the evaluated weights file's sha256, from
    `train/cli.py`) is folded into `name`, and therefore into `spec_hash` (see
    `skua.generate.spec`'s module docstring: any semantic field, `name` included,
    changes the hash). Without it, retraining a LoRA under the same
    `train.lora_output_name` produces byte-different weights behind an *identical*
    spec, so `plan_batch` would pick up the previous run's stale batch/images instead of
    evaluating the new artifact. Seeds are unaffected: they are derived from `strength`
    alone, so the same strength always renders from the same seed regardless of which
    artifact is under test.
    """
    name = f"eval-char01-{strength_slug(strength)}"
    if lora_digest:
        name = f"eval-char01-{lora_digest}-{strength_slug(strength)}"
    return {
        "version": 1,
        "name": name,
        "workflow": "sdxl_txt2img",
        "model": model,
        "content_grade": "general",
        "loras": [{"name": lora_name, "strength": strength}],
        "prompt_template": "{scene}",
        "negative_prompt": negative_prompt,
        "variables": {
            "character": [CHARACTER],
            "scene": [prompt for _, prompt in EVAL_PROMPTS],
        },
        "params": {
            "steps": 28,
            "cfg": 6.0,
            "sampler": "dpmpp_2m",
            "scheduler": "karras",
            "width": 1024,
            "height": 1024,
        },
        "expand": "matrix",
        "count": None,
        "seeds": {
            "policy": "incrementing",
            "base": EVAL_SEED_BASE + round(strength * 100) * EVAL_SEED_STRIDE,
            "per_variant": 1,
        },
        # T3 is a deliberate close-up; the 0.60 default ceiling would fail it on size.
        "qc": {"face": {"max_face_area_ratio": 0.85}},
    }


def write_eval_specs(
    dest_dir: Path,
    *,
    lora_name: str,
    model: str,
    strengths: Sequence[float],
    lora_digest: str = "",
) -> list[tuple[float, Path]]:
    """Write one `eval_char01_<slug>.yaml` per strength. Returns them in input order."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    written: list[tuple[float, Path]] = []
    for strength in strengths:
        path = dest_dir / f"eval_char01_{strength_slug(strength)}.yaml"
        spec = build_eval_spec(
            strength=strength, lora_name=lora_name, model=model, lora_digest=lora_digest
        )
        path.write_text(yaml.safe_dump(spec, sort_keys=False, allow_unicode=True), encoding="utf-8")
        written.append((strength, path))
    return written


# ------------------------------------------------------------------ scoring


@dataclass(frozen=True)
class ImageScore:
    image_id: str
    test_id: str
    identity: float
    qc_passed: bool
    file_key: str


_REQUIRED_TEST_IDS = frozenset(test_id for test_id, _ in EVAL_PROMPTS)


def _test_id_integrity_error(scores: Sequence[ImageScore]) -> str | None:
    """`None` iff `scores` holds exactly one of each T1/T2/T3 - otherwise the reason
    this strength must FAIL outright. A missing, duplicated or unrecognised test id
    means the identity average would be computed over the wrong set of images (or a
    partial one), and averaging a subset silently is exactly what this guards against."""
    ids = [item.test_id for item in scores]
    unknown = sorted(set(ids) - _REQUIRED_TEST_IDS)
    if unknown:
        return f"unrecognised test id(s) {unknown} among the scored images"
    missing = sorted(_REQUIRED_TEST_IDS - set(ids))
    if missing:
        return f"missing test id(s) {missing} - only {sorted(ids)} were scored"
    duplicated = sorted(test_id for test_id, count in Counter(ids).items() if count > 1)
    if duplicated:
        return f"duplicate test id(s) {duplicated} among the scored images"
    return None


@dataclass(frozen=True)
class StrengthReport:
    strength: float
    scores: tuple[ImageScore, ...]
    # Threaded from `TrainConfig.identity_pass` (I5): no default here, deliberately -
    # `IDENTITY_PASS` below documents what that config field itself defaults to, but a
    # `StrengthReport` must always be told the value that actually applied, not silently
    # fall back to the module constant.
    identity_pass: float

    @property
    def mean_identity(self) -> float:
        if not self.scores:
            return 0.0
        return sum(item.identity for item in self.scores) / len(self.scores)

    @property
    def qc_pass_rate(self) -> float:
        if not self.scores:
            return 0.0
        return sum(1 for item in self.scores if item.qc_passed) / len(self.scores)

    @property
    def integrity_error(self) -> str | None:
        """`None` iff exactly one T1, one T2 and one T3 were scored (spec §3)."""
        return _test_id_integrity_error(self.scores)

    @property
    def verdict(self) -> str:
        """Design spec §3 / original §7.4. Identity alone is not enough: a LoRA that
        nails the face while wrecking anatomy is not a shippable LoRA. An integrity
        error (missing/duplicate/unrecognised test id) FAILs outright, ahead of the
        identity/QC thresholds - never average whatever subset happens to be present."""
        if self.integrity_error is not None:
            return "FAIL"
        if self.mean_identity >= self.identity_pass and self.qc_pass_rate >= QC_PASS_MIN:
            return "PASS"
        if self.mean_identity >= IDENTITY_BORDERLINE:
            return "BORDERLINE"
        return "FAIL"


@dataclass(frozen=True)
class EvalReport:
    strengths: tuple[StrengthReport, ...]
    dataset_count: int
    checkpoint: int | None

    @property
    def best(self) -> StrengthReport | None:
        """Highest mean identity among strengths with no integrity_error (I2), ties
        going to the lower strength (less base-model damage). A strength that FAILed on
        integrity (missing/duplicate/unrecognised test id, see
        `StrengthReport.integrity_error`) is never eligible to be "best", however high
        its raw `mean_identity` looks - that number was computed over the wrong set of
        images, so ranking on it would let a broken strength win by accident. `None`
        when every strength has an integrity error - `overall_verdict` then reports
        FAIL, and `train/cli.py` prints each strength's reason.
        """
        eligible = [item for item in self.strengths if item.integrity_error is None]
        if not eligible:
            return None
        return max(eligible, key=lambda item: (item.mean_identity, -item.strength))

    @property
    def overall_verdict(self) -> str:
        best = self.best
        return "FAIL" if best is None else best.verdict


def build_report(
    per_strength: Mapping[float, Sequence[ImageScore]],
    *,
    dataset_count: int,
    checkpoint: int | None,
    # `IDENTITY_PASS` here is "the config default" only - the real call site
    # (`train/cli.py`'s `lora_test`) always passes `cfg.train.identity_pass` explicitly
    # (I5); this default exists so a caller that hasn't opted into a custom threshold
    # gets the same number `TrainConfig.identity_pass` itself defaults to.
    identity_pass: float = IDENTITY_PASS,
) -> EvalReport:
    """Assemble the report, strengths ascending regardless of insertion order."""
    strengths = tuple(
        StrengthReport(
            strength=strength, scores=tuple(per_strength[strength]), identity_pass=identity_pass
        )
        for strength in sorted(per_strength)
    )
    return EvalReport(strengths=strengths, dataset_count=dataset_count, checkpoint=checkpoint)


# ------------------------------------------------------------------ centroid


def _manifest_digest(manifest_path: Path) -> str:
    return hashlib.sha256(manifest_path.read_bytes()).hexdigest()


def load_dataset_centroid(
    manifest_path: Path,
    image_dir: Path,
    embedder: embed.ImageEmbedder,
    *,
    detector: Any | None = None,
    margin: float = 0.35,
    cache_path: Path | None = None,
) -> Vector:
    """The training set's identity anchor: the normalised mean of its face embeddings.

    Cached against the manifest's sha256, so re-running `lora test` after a training run
    is instant while a re-curated dataset invalidates it automatically.
    """
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SkuaError(f"cannot read training manifest {manifest_path}: {exc}") from exc

    digest = _manifest_digest(manifest_path)
    if cache_path is not None and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("manifest_sha256") == digest:
                return tuple(float(value) for value in cached["vector"])
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            pass  # a broken cache is a cache miss, never an error

    paths: list[Path] = []
    for row in manifest.get("images", []):
        path = image_dir / str(row["file_name"])
        if not path.is_file():
            raise SkuaError(f"manifest names a missing training image: {path}")
        paths.append(path)
    if not paths:
        raise SkuaError(f"training manifest {manifest_path} lists no images")

    vector = embed.centroid(embed.embed_files(paths, embedder, detector=detector, margin=margin))
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {"manifest_sha256": digest, "count": len(paths), "vector": list(vector)},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return vector
