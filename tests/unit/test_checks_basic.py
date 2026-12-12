from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image as PILImage
from PIL import ImageFilter

from skua.qc.base import Severity
from skua.qc.checks.filesize import FilesizeCheck
from skua.qc.checks.resolution import ResolutionCheck
from skua.qc.checks.sharpness import SharpnessCheck
from tests.support.images import make_ctx


def checkerboard(size: int = 1024, cell: int = 16) -> PILImage.Image:
    grid = np.indices((size, size)).sum(axis=0) // cell % 2
    return PILImage.fromarray((grid * 255).astype(np.uint8)).convert("RGB")


def noise(width: int = 1024, height: int = 1024, seed: int = 7) -> PILImage.Image:
    rng = np.random.default_rng(seed)
    return PILImage.fromarray(rng.integers(0, 256, (height, width, 3), dtype=np.uint8))


def test_resolution_passes_at_the_minimum(tmp_path: Path) -> None:
    check = ResolutionCheck()
    check.configure({"min_width": 1024, "min_height": 1024})
    outcome = check.run(make_ctx(noise(1024, 1536), tmp_path, width=1024, height=1536))

    assert outcome.passed is True
    assert outcome.severity is Severity.INFO
    assert outcome.score == 1024.0
    assert outcome.threshold == 1024.0
    assert outcome.detail["width"] == 1024 and outcome.detail["height"] == 1536


def test_resolution_fails_on_a_tiny_image(tmp_path: Path) -> None:
    check = ResolutionCheck()
    check.configure({"min_width": 1024, "min_height": 1024})
    outcome = check.run(make_ctx(noise(256, 256), tmp_path, width=256, height=256))

    assert outcome.passed is False
    assert outcome.severity is Severity.FAIL
    assert outcome.score == 256.0
    assert outcome.threshold == 1024.0
    assert "below minimum" in outcome.detail["reason"]


def test_resolution_fails_when_aspect_drifts_from_the_declared_ratio(tmp_path: Path) -> None:
    check = ResolutionCheck()
    check.configure({"min_width": 1024, "min_height": 1024})
    # declared 1024x1536 (0.667) but delivered 1024x1024 (1.0)
    outcome = check.run(make_ctx(noise(1024, 1024), tmp_path, width=1024, height=1536))

    assert outcome.passed is False
    assert outcome.detail["declared_aspect"] > 0
    assert outcome.detail["aspect_error"] > 0.02
    assert "aspect" in outcome.detail["reason"]


def test_resolution_tolerates_aspect_within_two_percent(tmp_path: Path) -> None:
    check = ResolutionCheck()
    check.configure({"min_width": 1024, "min_height": 1024})
    outcome = check.run(make_ctx(noise(1024, 1032), tmp_path, width=1024, height=1024))

    assert outcome.passed is True
    assert outcome.detail["aspect_error"] < 0.02


def test_filesize_band(tmp_path: Path) -> None:
    check = FilesizeCheck()
    check.configure({"min_bytes": 81920, "max_bytes": 26214400})

    big = check.run(make_ctx(noise(1024, 1024), tmp_path, file_key="generated/a/big.png"))
    assert big.passed is True
    assert big.score is not None and big.score > 81920

    tiny = check.run(
        make_ctx(
            PILImage.new("RGB", (1024, 1024), (0, 0, 0)), tmp_path, file_key="generated/a/black.png"
        )
    )
    assert tiny.passed is False
    assert tiny.threshold == 81920.0
    assert tiny.detail["reason"] == "below min_bytes"

    check.configure({"min_bytes": 10, "max_bytes": 100})
    over = check.run(make_ctx(noise(256, 256), tmp_path, file_key="generated/a/over.png"))
    assert over.passed is False
    assert over.detail["reason"] == "above max_bytes"
    assert over.detail["max_bytes"] == 100


def test_sharpness_passes_on_a_checkerboard_and_fails_when_blurred(tmp_path: Path) -> None:
    check = SharpnessCheck()
    check.configure({"min_laplacian_var": 100.0, "normalize_long_edge": 1024})

    sharp = check.run(make_ctx(checkerboard(), tmp_path, file_key="generated/a/sharp.png"))
    assert sharp.passed is True
    assert sharp.score is not None and sharp.score >= 100.0
    assert sharp.threshold == 100.0
    assert sharp.detail["measured_on"] == [1024, 1024]

    blurred = checkerboard().filter(ImageFilter.GaussianBlur(radius=6))
    soft = check.run(make_ctx(blurred, tmp_path, file_key="generated/a/soft.png"))
    assert soft.passed is False
    assert soft.severity is Severity.FAIL
    assert soft.score is not None and soft.score < 100.0
    assert soft.score < sharp.score


def test_sharpness_is_resolution_normalised(tmp_path: Path) -> None:
    check = SharpnessCheck()
    check.configure({"min_laplacian_var": 100.0, "normalize_long_edge": 512})

    small = check.run(make_ctx(checkerboard(1024, 16), tmp_path, file_key="generated/a/s1.png"))
    assert small.detail["measured_on"] == [512, 512]
    assert small.detail["scale"] < 1.0


def test_checks_are_registered_under_their_config_keys() -> None:
    import skua.qc.checks  # noqa: F401 - import populates the registry
    from skua.qc.base import CHECK_REGISTRY

    assert CHECK_REGISTRY["resolution"] is ResolutionCheck
    assert CHECK_REGISTRY["filesize"] is FilesizeCheck
    assert CHECK_REGISTRY["sharpness"] is SharpnessCheck
