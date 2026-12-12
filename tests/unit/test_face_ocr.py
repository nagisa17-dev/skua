from __future__ import annotations

import hashlib
import os
import shutil
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PILImage

from skua.comfy.mock.render import render_png
from skua.qc.base import Severity
from skua.qc.checks.face import DEFAULT_CACHE_DIR, MODEL_FILENAME
from skua.qc.checks.ocr import OcrCheck
from tests.support.images import make_ctx

FACE_CFG = {
    "min_confidence": 0.6,
    "min_faces": 1,
    "max_faces": 2,
    "min_face_area_ratio": 0.01,
    "max_face_area_ratio": 0.60,
}

# The two "real detector" groups below need the actual YuNet `.onnx` on disk. If it's
# already cached (a prior run downloaded it) they use that; otherwise they fall back to
# a live download unless SKUA_TEST_NO_NET=1 asks for a fully offline run. YuNet is a
# CPU ONNX model (fast, no crash risk), so - unlike the old MediaPipe-backed check -
# these are no longer `@pytest.mark.slow`.
_FACE_MODEL_CACHED = (DEFAULT_CACHE_DIR / MODEL_FILENAME).exists()
_NET_DISABLED = os.environ.get("SKUA_TEST_NO_NET") == "1"
_SKIP_REAL_DETECTOR = not _FACE_MODEL_CACHED and _NET_DISABLED
_SKIP_REASON = "face model not cached and SKUA_TEST_NO_NET=1 disables the fallback download"

# A real SDXL render (not synthetic mock art) with a single, clear, forward-facing
# subject. `data/` is gitignored - this file is a machine-local artifact from a prior
# generate run, not something the repo carries - so this test is opportunistic: it
# runs when a checkout happens to have one lying around, and skips cleanly otherwise.
_REAL_SAMPLE_IMAGE = next(
    Path("data/generated").glob("**/char01-blue-eyes_20260825_8fxtaj_0001_424242.png"), None
)


def mock_image(*, no_face: bool = False, seed: int = 42) -> PILImage.Image:
    return PILImage.open(BytesIO(render_png(seed, 1024, 1024, no_face=no_face))).convert("RGB")


def _dummy_model_path(tmp_path: Path) -> str:
    """A file that exists but is not a real model - good enough for tests that stub
    the detector itself (`cv2.FaceDetectorYN.create`) and only need `_ensure_model()`
    to succeed via the explicit-`model_path` branch, which is trusted as-is once it
    exists (no size/hash gate - see `resolve_model`'s docstring)."""
    path = tmp_path / "dummy-yunet.onnx"
    path.write_bytes(b"not-a-real-model")
    return str(path)


def _face_cfg(tmp_path: Path, **overrides: object) -> dict[str, object]:
    return {**FACE_CFG, "model_path": _dummy_model_path(tmp_path), **overrides}


class _FakeYuNetDetector:
    """Stand-in for `cv2.FaceDetectorYN` - `prepare()` calls `setInputSize()` then
    `detect()` once per image, in context order. `script` supplies one scripted result
    per call: a numpy rows array, `None` for "no faces", or an exception instance to
    raise (simulating a per-image detection failure)."""

    def __init__(self, script: list) -> None:
        self._script = list(script)
        self._calls = 0

    def setInputSize(self, size: tuple[int, int]) -> None:  # noqa: N802 (matches cv2's API)
        pass

    def detect(self, bgr: np.ndarray) -> tuple[int, np.ndarray | None]:
        item = self._script[self._calls]
        self._calls += 1
        if isinstance(item, BaseException):
            raise item
        return (1, item)


def _stub_detector(monkeypatch, face_module, script: list) -> None:
    """Replace `checks/face.py`'s one shared detector with a scripted fake, standing
    in for `cv2.FaceDetectorYN.create(...)` without ever loading a real model."""
    fake = _FakeYuNetDetector(script)
    monkeypatch.setattr(face_module.cv2.FaceDetectorYN, "create", lambda *a, **k: fake)


def _face_row(x: float, y: float, w: float, h: float, score: float) -> np.ndarray:
    """One YuNet detection row: `[x, y, w, h, ...5 landmark pairs (unused)..., score]`
    - score last, matching `cv2.FaceDetectorYN.detect()`'s actual output shape."""
    return np.array([[x, y, w, h, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, score]])


def test_face_check_passes_with_one_well_placed_face(tmp_path: Path, monkeypatch) -> None:
    import skua.qc.checks.face as face_module

    ctx = make_ctx(mock_image(), tmp_path, file_key="generated/a/pass.png")
    _stub_detector(monkeypatch, face_module, [_face_row(307.2, 307.2, 204.8, 256.0, 0.92)])

    check = face_module.FaceCheck()
    check.configure(_face_cfg(tmp_path))
    check.prepare([ctx], None)
    outcome = check.run(ctx)

    assert outcome.passed is True
    assert outcome.severity is Severity.INFO
    assert outcome.detail["face_count"] == 1
    assert outcome.score == pytest.approx(0.92)
    assert outcome.detail["largest_area_ratio"] == pytest.approx(0.2 * 0.25, rel=1e-3)


def test_face_check_fails_when_face_count_is_out_of_range(tmp_path: Path, monkeypatch) -> None:
    import skua.qc.checks.face as face_module

    ctx = make_ctx(mock_image(), tmp_path, file_key="generated/a/nofaces.png")
    _stub_detector(monkeypatch, face_module, [None])

    check = face_module.FaceCheck()
    check.configure(_face_cfg(tmp_path))
    check.prepare([ctx], None)
    outcome = check.run(ctx)

    assert outcome.passed is False
    assert outcome.severity is Severity.FAIL
    assert outcome.detail["face_count"] == 0
    assert outcome.detail["reason"] == "face count 0 outside [1, 2]"


def test_face_check_fails_when_the_largest_face_is_too_small(tmp_path: Path, monkeypatch) -> None:
    import skua.qc.checks.face as face_module

    ctx = make_ctx(mock_image(), tmp_path, file_key="generated/a/tiny.png")
    _stub_detector(monkeypatch, face_module, [_face_row(512.0, 512.0, 20.48, 20.48, 0.9)])

    check = face_module.FaceCheck()
    check.configure(_face_cfg(tmp_path))
    check.prepare([ctx], None)
    outcome = check.run(ctx)

    assert outcome.passed is False
    assert outcome.severity is Severity.FAIL
    assert "largest face area ratio" in outcome.detail["reason"]


def test_face_check_warns_when_a_face_touches_the_border(tmp_path: Path, monkeypatch) -> None:
    import skua.qc.checks.face as face_module

    ctx = make_ctx(mock_image(), tmp_path, file_key="generated/a/edge.png")
    _stub_detector(monkeypatch, face_module, [_face_row(0.0, 409.6, 204.8, 204.8, 0.9)])

    check = face_module.FaceCheck()
    check.configure(_face_cfg(tmp_path))
    check.prepare([ctx], None)
    outcome = check.run(ctx)

    assert outcome.passed is False
    assert outcome.severity is Severity.WARN
    assert outcome.detail["touches_edge"] is True
    assert outcome.detail["reason"] == "a face touches the frame border (composition, not a defect)"


def test_face_check_filters_faces_below_min_confidence(tmp_path: Path, monkeypatch) -> None:
    """YuNet's `score_threshold` at detector construction already filters low scores,
    but `_parse_faces` re-applies `min_confidence` "for consistency" regardless of how
    a record was produced - exercised directly here via a sub-threshold score."""
    import skua.qc.checks.face as face_module

    ctx = make_ctx(mock_image(), tmp_path, file_key="generated/a/lowscore.png")
    check = face_module.FaceCheck()
    check.configure(FACE_CFG)
    check._detector_unavailable = None
    check._results = {
        ctx.meta.id: {
            "faces": [{"bbox_px": [300.0, 300.0, 200.0, 200.0], "score": 0.3}],
            "width": 1024,
            "height": 1024,
            "error": None,
        }
    }
    outcome = check.run(ctx)

    assert outcome.detail["face_count"] == 0


def test_face_check_isolates_a_per_image_detection_error(tmp_path: Path, monkeypatch) -> None:
    """A single image failing detection (a corrupt/undecodable file, an OpenCV
    exception) is only that image's problem - `prepare()` records it in that image's
    own `error` field, and `run()` maps that to an INFO skip for the bad image only,
    while every other image in the same batch is checked normally."""
    import skua.qc.checks.face as face_module

    good = make_ctx(mock_image(), tmp_path, seq=1, file_key="generated/a/good.png")
    bad = make_ctx(mock_image(), tmp_path, seq=2, file_key="generated/a/bad.png")
    _stub_detector(
        monkeypatch,
        face_module,
        [
            _face_row(300.0, 300.0, 200.0, 200.0, 0.9),
            ValueError("OpenCV could not decode the image"),
        ],
    )

    check = face_module.FaceCheck()
    check.configure(_face_cfg(tmp_path))
    check.prepare([good, bad], None)

    good_outcome = check.run(good)
    bad_outcome = check.run(bad)

    assert good_outcome.passed is True
    assert good_outcome.detail["face_count"] == 1

    assert bad_outcome.passed is True
    assert bad_outcome.severity is Severity.INFO
    assert "detector unavailable" in bad_outcome.detail["skipped"]
    assert "could not decode" in bad_outcome.detail["skipped"]


def test_face_check_skips_the_batch_when_the_detector_fails_to_construct(
    tmp_path: Path, monkeypatch
) -> None:
    """A bad/corrupt model file failing at `cv2.FaceDetectorYN.create()` is a
    batch-level problem (unlike a single bad image) - WARN, never a raised exception,
    same degrade as an unresolvable model."""
    import skua.qc.checks.face as face_module

    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("bad onnx file")

    monkeypatch.setattr(face_module.cv2.FaceDetectorYN, "create", boom)

    ctx = make_ctx(mock_image(), tmp_path, file_key="generated/a/x.png")
    check = face_module.FaceCheck()
    check.configure(_face_cfg(tmp_path))
    check.prepare([ctx], None)
    outcome = check.run(ctx)

    assert outcome.passed is False
    assert outcome.severity is Severity.WARN
    assert "detector unavailable" in outcome.detail["skipped"]
    assert "bad onnx file" in outcome.detail["skipped"]


def test_face_check_skips_on_a_malformed_detection_record(tmp_path: Path) -> None:
    """A malformed record (wrong shape, missing keys, non-numeric values) must
    degrade to an INFO skip, never raise - an uncaught exception here would surface to
    the engine as an `engine` FAIL, inverting the never-block contract this check
    exists to honor. `prepare()` is the only producer of `_results` today, but the
    parser stays defensive regardless - poked directly here rather than through a
    detector, since this is about the parser, not detection."""
    import skua.qc.checks.face as face_module

    ctx = make_ctx(mock_image(), tmp_path, file_key="generated/a/malformed.png")
    check = face_module.FaceCheck()
    check.configure(FACE_CFG)
    check._detector_unavailable = None
    check._results = {
        ctx.meta.id: {
            "faces": [{"score": "not-a-number", "bbox_px": [0.1, 0.1, 0.2]}],
            "width": 1024,
            "height": 1024,
            "error": None,
        }
    }
    outcome = check.run(ctx)

    assert outcome.passed is True
    assert outcome.severity is Severity.INFO
    assert "malformed detection record" in outcome.detail["skipped"]


def test_face_check_skips_when_faces_field_is_the_wrong_shape(tmp_path: Path) -> None:
    import skua.qc.checks.face as face_module

    ctx = make_ctx(mock_image(), tmp_path, file_key="generated/a/wrongshape.png")
    check = face_module.FaceCheck()
    check.configure(FACE_CFG)
    check._detector_unavailable = None
    check._results = {
        ctx.meta.id: {"faces": "not-a-list", "width": 1024, "height": 1024, "error": None}
    }
    outcome = check.run(ctx)

    assert outcome.passed is True
    assert outcome.severity is Severity.INFO
    assert "malformed detection record" in outcome.detail["skipped"]


def test_face_check_skips_when_dimensions_are_missing_or_invalid(tmp_path: Path) -> None:
    import skua.qc.checks.face as face_module

    ctx = make_ctx(mock_image(), tmp_path, file_key="generated/a/nodims.png")
    check = face_module.FaceCheck()
    check.configure(FACE_CFG)
    check._detector_unavailable = None
    check._results = {ctx.meta.id: {"faces": [], "width": 0, "height": 1024, "error": None}}
    outcome = check.run(ctx)

    assert outcome.passed is True
    assert outcome.severity is Severity.INFO
    assert "malformed detection record" in outcome.detail["skipped"]


def test_face_check_skips_when_no_result_recorded_for_the_image(tmp_path: Path) -> None:
    import skua.qc.checks.face as face_module

    ctx = make_ctx(mock_image(), tmp_path, file_key="generated/a/missing.png")
    check = face_module.FaceCheck()
    check.configure(FACE_CFG)
    check._detector_unavailable = None
    check._results = {}
    outcome = check.run(ctx)

    assert outcome.passed is True
    assert outcome.severity is Severity.INFO
    assert "no result for image" in outcome.detail["skipped"]


def test_face_model_resolution_missing_explicit_path_is_unavailable(tmp_path: Path) -> None:
    import skua.qc.checks.face as face_module

    missing = tmp_path / "nonexistent.onnx"
    check = face_module.FaceCheck()
    check.configure({**FACE_CFG, "model_path": str(missing)})

    assert check._ensure_model() is None
    assert check._model_unavailable_reason is not None
    assert "does not exist" in check._model_unavailable_reason


def test_face_check_skips_gracefully_when_the_explicit_model_path_is_missing(
    tmp_path: Path,
) -> None:
    import skua.qc.checks.face as face_module

    ctx = make_ctx(mock_image(), tmp_path, file_key="generated/a/nomodel.png")
    check = face_module.FaceCheck()
    check.configure({**FACE_CFG, "model_path": str(tmp_path / "nonexistent.onnx")})
    check.prepare([ctx], None)
    outcome = check.run(ctx)

    assert outcome.passed is False
    assert outcome.severity is Severity.WARN
    assert "model unavailable" in outcome.detail["skipped"]
    assert "does not exist" in outcome.detail["skipped"]


def test_face_model_resolution_uses_the_cache_when_valid(tmp_path: Path, monkeypatch) -> None:
    import skua.qc.checks.face as face_module

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    content = b"fake-model-bytes" * (face_module.MIN_MODEL_BYTES // 16 + 1)
    cached = cache_dir / face_module.MODEL_FILENAME
    cached.write_bytes(content)
    monkeypatch.setattr(face_module, "DEFAULT_CACHE_DIR", cache_dir)
    monkeypatch.setattr(face_module, "MODEL_SHA256", hashlib.sha256(content).hexdigest())

    def boom(dest: Path) -> None:
        raise AssertionError("should not download when the cache is already valid")

    monkeypatch.setattr(face_module, "_download_model", boom)

    check = face_module.FaceCheck()
    check.configure(FACE_CFG)

    assert check._ensure_model() == cached


def test_face_model_resolution_refetches_an_invalid_cache_file(tmp_path: Path, monkeypatch) -> None:
    """Covers the size/sha-mismatch cache-poisoning case (0-byte, truncated, or a
    stale file left over from before the pinned model changed): an invalid cached file
    is treated as absent and re-fetched exactly once."""
    import skua.qc.checks.face as face_module

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    poisoned = cache_dir / face_module.MODEL_FILENAME
    poisoned.write_bytes(b"")  # 0 bytes
    monkeypatch.setattr(face_module, "DEFAULT_CACHE_DIR", cache_dir)

    valid_content = b"\x00" * face_module.MIN_MODEL_BYTES
    monkeypatch.setattr(face_module, "MODEL_SHA256", hashlib.sha256(valid_content).hexdigest())
    calls: list[Path] = []

    def fake_download(dest: Path) -> None:
        calls.append(dest)
        dest.write_bytes(valid_content)

    monkeypatch.setattr(face_module, "_download_model", fake_download)

    check = face_module.FaceCheck()
    check.configure(FACE_CFG)

    resolved = check._ensure_model()

    assert resolved == poisoned
    assert calls == [poisoned]


def test_face_model_resolution_gives_up_after_one_failed_redownload(
    tmp_path: Path, monkeypatch
) -> None:
    import skua.qc.checks.face as face_module

    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(face_module, "DEFAULT_CACHE_DIR", cache_dir)

    def fake_download(dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"still-wrong-bytes" * 10_000)  # big enough, still the wrong sha256

    monkeypatch.setattr(face_module, "_download_model", fake_download)

    check = face_module.FaceCheck()
    check.configure(FACE_CFG)

    assert check._ensure_model() is None
    assert check._model_unavailable_reason is not None
    assert "verification" in check._model_unavailable_reason


def test_face_check_skips_gracefully_when_the_model_cannot_be_downloaded(
    tmp_path: Path, monkeypatch
) -> None:
    import skua.qc.checks.face as face_module

    monkeypatch.setattr(face_module, "DEFAULT_CACHE_DIR", tmp_path / "empty-cache")

    def fail(dest: Path) -> None:
        raise RuntimeError("network unreachable")

    monkeypatch.setattr(face_module, "_download_model", fail)

    ctx = make_ctx(mock_image(), tmp_path, file_key="generated/a/nomodel.png")
    check = face_module.FaceCheck()
    check.configure(FACE_CFG)
    check.prepare([ctx], None)
    outcome = check.run(ctx)

    assert outcome.passed is False
    assert outcome.severity is Severity.WARN
    assert "model unavailable" in outcome.detail["skipped"]
    assert "network unreachable" in outcome.detail["skipped"]


def _mock_client_factory(handler) -> object:
    """An `httpx.Client` wired to an `httpx.MockTransport`, standing in for
    `face_module._build_client()` so `_download_model()`'s real HTTP logic (headers,
    redirect-following, response handling) runs against a scripted response instead of
    the network."""
    import httpx

    def factory() -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)

    return factory


def test_download_model_writes_atomically_and_passes_the_sha_check(
    tmp_path: Path, monkeypatch
) -> None:
    import httpx

    import skua.qc.checks.face as face_module

    content = b"\x00" * (face_module.MIN_MODEL_BYTES + 500)
    monkeypatch.setattr(face_module, "MODEL_SHA256", hashlib.sha256(content).hexdigest())

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == face_module.MODEL_URL
        return httpx.Response(200, content=content)

    monkeypatch.setattr(face_module, "_build_client", _mock_client_factory(handler))

    dest = tmp_path / "model.onnx"
    face_module._download_model(dest)

    assert dest.read_bytes() == content
    # atomic temp-file-then-rename: nothing but the final file is left behind
    assert list(tmp_path.iterdir()) == [dest]


def test_download_model_rejects_wrong_content_and_leaves_no_file_behind(
    tmp_path: Path, monkeypatch
) -> None:
    import httpx

    import skua.qc.checks.face as face_module

    # Big enough to pass the size floor, but its sha256 won't match MODEL_SHA256 -
    # nothing patches that constant in this test.
    content = b"\x00" * (face_module.MIN_MODEL_BYTES + 500)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=content)

    monkeypatch.setattr(face_module, "_build_client", _mock_client_factory(handler))

    dest = tmp_path / "model.onnx"
    with pytest.raises(ValueError, match="sha256 mismatch"):
        face_module._download_model(dest)

    assert not dest.exists()
    assert list(tmp_path.iterdir()) == []


def test_download_model_follows_a_redirect(tmp_path: Path, monkeypatch) -> None:
    import httpx

    import skua.qc.checks.face as face_module

    content = b"\x00" * (face_module.MIN_MODEL_BYTES + 500)
    monkeypatch.setattr(face_module, "MODEL_SHA256", hashlib.sha256(content).hexdigest())
    redirect_target = "https://media.githubusercontent.com/media/fake/yunet.onnx"

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == face_module.MODEL_URL:
            return httpx.Response(302, headers={"location": redirect_target})
        assert str(request.url) == redirect_target
        return httpx.Response(200, content=content)

    monkeypatch.setattr(face_module, "_build_client", _mock_client_factory(handler))

    dest = tmp_path / "model.onnx"
    face_module._download_model(dest)

    assert dest.read_bytes() == content


def test_face_worker_selftest_ok_when_the_detector_builds_and_runs(monkeypatch, capsys) -> None:
    import cv2

    import skua.qc.face_worker as worker_module

    monkeypatch.setattr(
        "skua.qc.checks.face.resolve_model", lambda model_path="": Path("/fake/model.onnx")
    )
    fake = _FakeYuNetDetector([_face_row(1.0, 1.0, 2.0, 2.0, 0.9)])
    monkeypatch.setattr(cv2.FaceDetectorYN, "create", lambda *a, **k: fake)

    assert worker_module.selftest() == 0
    assert capsys.readouterr().out.strip() == "selftest ok (1 faces)"


def test_face_worker_selftest_fails_when_the_model_cannot_be_resolved(monkeypatch, capsys) -> None:
    import skua.qc.face_worker as worker_module

    def fail(model_path: str = "") -> Path:
        raise RuntimeError("network unreachable")

    monkeypatch.setattr("skua.qc.checks.face.resolve_model", fail)

    assert worker_module.selftest() == 1
    out = capsys.readouterr().out
    assert out.startswith("fail:")
    assert "network unreachable" in out


def test_face_worker_selftest_fails_when_the_detector_itself_errors(monkeypatch, capsys) -> None:
    import cv2

    import skua.qc.face_worker as worker_module

    monkeypatch.setattr(
        "skua.qc.checks.face.resolve_model", lambda model_path="": Path("/fake/model.onnx")
    )

    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("detector build failed")

    monkeypatch.setattr(cv2.FaceDetectorYN, "create", boom)

    assert worker_module.selftest() == 1
    out = capsys.readouterr().out
    assert out.startswith("fail:")
    assert "detector build failed" in out


def test_face_worker_main_dispatches_to_selftest(monkeypatch) -> None:
    import sys

    import skua.qc.face_worker as worker_module

    monkeypatch.setattr(sys, "argv", ["skua.qc.face_worker", "--selftest"])
    monkeypatch.setattr(worker_module, "selftest", lambda: 0)

    assert worker_module.main() == 0


def test_face_worker_main_rejects_anything_other_than_selftest(monkeypatch, capsys) -> None:
    import sys

    import skua.qc.face_worker as worker_module

    def boom() -> int:
        raise AssertionError("selftest() must not run without --selftest")

    monkeypatch.setattr(worker_module, "selftest", boom)

    for argv in (["skua.qc.face_worker"], ["skua.qc.face_worker", "--bogus"]):
        monkeypatch.setattr(sys, "argv", argv)
        assert worker_module.main() == 2
        assert "usage:" in capsys.readouterr().err


@pytest.mark.skipif(_SKIP_REAL_DETECTOR, reason=_SKIP_REASON)
def test_face_check_runs_on_synthetic_mock_art_without_crashing(tmp_path: Path) -> None:
    """The real model resolving and the real detector running without raising is what
    this verifies - whether the mock's ellipse-primitive face actually fools a real
    detector is not asserted (synthetic art has no obligation to fool a real model)."""
    from skua.qc.checks.face import FaceCheck

    image = PILImage.open(BytesIO(render_png(1, 512, 512))).convert("RGB")
    ctx = make_ctx(image, tmp_path, file_key="generated/a/mock512.png")
    check = FaceCheck()
    check.configure(FACE_CFG)
    check.prepare([ctx], None)
    outcome = check.run(ctx)

    assert "skipped" not in outcome.detail
    assert outcome.detail["face_count"] >= 0
    assert isinstance(outcome.detail["faces"], list)


@pytest.mark.skipif(
    _SKIP_REAL_DETECTOR or _REAL_SAMPLE_IMAGE is None,
    reason=f"{_SKIP_REASON}, or real SDXL sample image not present in this checkout",
)
def test_face_check_detects_exactly_one_face_in_the_real_sample_image(tmp_path: Path) -> None:
    """A real SDXL render with a single, clear, forward-facing subject - unlike the
    mock-art test above, this *does* assert detection success: if YuNet can't find a
    face in a real photographic-quality image, something is wrong with model
    resolution or the detection call, not with the fixture. Needs the same real
    detector as the mock-art test above, so it honors the same offline guard
    (`_SKIP_REAL_DETECTOR`) in addition to the sample image simply existing."""
    from skua.qc.base import ImageContext
    from skua.qc.checks.face import FaceCheck
    from skua.storage.local import LocalStorage
    from tests.support.images import make_image_row

    key = "generated/a/real-sample.png"
    target = tmp_path / key
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(_REAL_SAMPLE_IMAGE, target)
    meta = make_image_row(file_key=key)
    ctx = ImageContext(meta, LocalStorage(tmp_path), peers=[meta])

    check = FaceCheck()
    check.configure(FACE_CFG)
    check.prepare([ctx], None)
    outcome = check.run(ctx)

    assert outcome.detail["face_count"] == 1
    assert outcome.score is not None and outcome.score >= 0.6


def test_ocr_skips_with_info_when_the_extra_is_absent(tmp_path: Path, monkeypatch) -> None:
    import skua.qc.checks.ocr as ocr_module

    monkeypatch.setattr(ocr_module, "RapidOCR", None)
    check = OcrCheck()
    check.configure({"min_confidence": 0.5, "border_ratio": 0.15})
    outcome = check.run(make_ctx(mock_image(), tmp_path, file_key="generated/a/ocr.png"))

    assert outcome.passed is True
    assert outcome.severity is Severity.INFO
    assert outcome.detail["skipped"] == "rapidocr-onnxruntime not installed"


def test_ocr_fails_on_a_watermark_in_the_border_band(tmp_path: Path, monkeypatch) -> None:
    import skua.qc.checks.ocr as ocr_module

    class FakeOcr:
        def __call__(self, image) -> tuple[list[tuple[list[list[float]], str, float]], None]:
            # box in the bottom-right corner: 200x60 px of a 1024x1024 frame = 1.1%
            box = [[820.0, 950.0], [1020.0, 950.0], [1020.0, 1010.0], [820.0, 1010.0]]
            return [(box, "@studio_watermark", 0.93)], None

    monkeypatch.setattr(ocr_module, "RapidOCR", lambda: FakeOcr())
    check = OcrCheck()
    check.configure({"min_confidence": 0.5, "border_ratio": 0.15})
    outcome = check.run(make_ctx(mock_image(), tmp_path, file_key="generated/a/wm.png"))

    assert outcome.passed is False
    assert outcome.score is not None and outcome.score > 0.005
    assert outcome.threshold == 0.005
    assert outcome.detail["border_boxes"][0]["text"] == "@studio_watermark"


def test_ocr_ignores_center_text_and_low_confidence(tmp_path: Path, monkeypatch) -> None:
    import skua.qc.checks.ocr as ocr_module

    class FakeOcr:
        def __call__(self, image) -> tuple[list[tuple[list[list[float]], str, float]], None]:
            center = [[400.0, 400.0], [700.0, 400.0], [700.0, 500.0], [400.0, 500.0]]
            faint = [[0.0, 0.0], [900.0, 0.0], [900.0, 120.0], [0.0, 120.0]]
            return [(center, "printed tee", 0.91), (faint, "noise", 0.20)], None

    monkeypatch.setattr(ocr_module, "RapidOCR", lambda: FakeOcr())
    check = OcrCheck()
    check.configure({"min_confidence": 0.5, "border_ratio": 0.15})
    outcome = check.run(make_ctx(mock_image(), tmp_path, file_key="generated/a/center.png"))

    assert outcome.passed is True
    assert outcome.score == 0.0
    assert outcome.detail["border_boxes"] == []


def test_ocr_min_area_ratio_is_configurable(tmp_path: Path, monkeypatch) -> None:
    import skua.qc.checks.ocr as ocr_module

    monkeypatch.setattr(ocr_module, "RapidOCR", lambda: lambda image: ([], None))
    check = OcrCheck()
    check.configure({"min_confidence": 0.5, "border_ratio": 0.15, "min_area_ratio": 0.02})
    outcome = check.run(make_ctx(mock_image(), tmp_path, file_key="generated/a/threshold.png"))

    assert outcome.threshold == 0.02


def test_ocr_run_is_serialized_by_a_lock(tmp_path: Path, monkeypatch) -> None:
    """`OcrCheck` keeps one shared RapidOCR engine across worker threads (per-call
    construction would dominate the check's cost - see the module docstring), so
    `run()` must serialize access to it with a lock rather than racing a session
    that isn't guaranteed thread-safe. A `SlowFakeOcr` that records how many callers
    are inside its `__call__` at once proves the lock is actually held."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    import skua.qc.checks.ocr as ocr_module

    active = 0
    max_active = 0
    guard = threading.Lock()

    class SlowFakeOcr:
        def __call__(self, image) -> tuple[list[tuple[list[list[float]], str, float]], None]:
            nonlocal active, max_active
            with guard:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.05)
            with guard:
                active -= 1
            return [], None

    monkeypatch.setattr(ocr_module, "RapidOCR", lambda: SlowFakeOcr())
    check = ocr_module.OcrCheck()
    check.configure({"min_confidence": 0.5, "border_ratio": 0.15})

    contexts = [
        make_ctx(mock_image(seed=s), tmp_path, seq=s, file_key=f"generated/a/ocr{s}.png")
        for s in range(4)
    ]

    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(check.run, contexts))

    assert all(o.passed for o in outcomes)
    assert max_active == 1
