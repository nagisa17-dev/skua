"""Face presence/count/size via OpenCV's `FaceDetectorYN` (YuNet, ONNX, pure CPU).

Replaces the earlier MediaPipe Tasks API backend: `mediapipe==1.0`'s
`FaceDetector.create_from_options()` could abort the whole process with a native,
uncatchable `SIGABRT` on at least one macOS sandbox this repo was developed against,
which forced detection out into a short-lived subprocess (see git history's
`skua/qc/face_worker.py`) just to survive a crash the parent process could never see
coming. `cv2.FaceDetectorYN` (`opencv-python-headless`, already a dependency for every
other check in this package) is pure CPU ONNX inference with no native-crash risk, so
that whole subprocess/JSON-protocol layer is gone: detection now runs directly on the
main thread, in `prepare()`, like `PhashCheck`'s hashing pre-pass.

The detector needs an external `.onnx` model asset. Resolution order for that asset:

  1. `qc.face.model_path` from config, if set - trusted as-is (an explicit path is a
     deliberate operator/test choice), but it must actually exist on disk or the
     check degrades with a clear "model unavailable" reason instead of letting
     `cv2.FaceDetectorYN.create()` fail with an opaque OpenCV error.
  2. The on-disk cache at `<data_root>/.cache/models/face_detection_yunet_2023mar.onnx`
     (default `data_root` is `./data`, matching `PathsConfig`), if it holds a file
     that still matches the pinned size and `MODEL_SHA256` - checked on every `prepare()`
     call, not just once, so a corrupted or stale cache is never silently trusted.
  3. A one-time download of OpenCV Zoo's official YuNet 2023mar asset - Apache-2.0,
     ~232KB - written atomically (temp file + `os.replace`) so concurrent workers never
     observe a partially-written file. The download is verified against `MODEL_SHA256`
     before it's ever renamed into place; if the freshly-downloaded file *still* fails
     verification, resolution gives up rather than looping (a re-fetch is attempted at
     most once per `prepare()` call).

Any failure anywhere in that chain (no config, no cache, download error, hash
mismatch, timeout, corrupt file) degrades to a non-blocking `WARN` batch-skip instead
of raising - a QC check must never fail a batch because it could not fetch an optional
model asset, the same graceful-degrade contract `checks/ocr.py` uses for its own
optional dependency.

`prepare()` (called once, on the main thread, before any worker thread starts - see
`SupportsPrepare` in `qc/base.py`) resolves the model, builds **one** `FaceDetectorYN`
instance, and runs it sequentially over every image via `ctx.bgr` - releasing each
`ImageContext` right after so a long batch doesn't pin every decoded image in memory
(mirrors `PhashCheck.prepare()`'s own release-after-hash pattern). Results land in
`self._results`, keyed by image id, written exactly once from `prepare()` and only
ever *read* from `run()` afterwards - that read-only-after-`prepare()` split is what
satisfies the `Check` protocol's concurrency contract without any locking in `run()`
itself. A single image that fails to detect (a corrupt/undecodable file, an OpenCV
exception) gets an `error` entry instead of taking the rest of the batch down with it;
`run()` maps that to a per-image INFO skip, never a raised exception.

`run()` itself is pure lookup-and-threshold logic against the precomputed per-image
detections: face count in `[min_faces, max_faces]`, largest bbox area ratio in
`[min_face_area_ratio, max_face_area_ratio]`, and a face touching the frame border is a
`WARN` (a composition judgement for the human reviewer), not a `FAIL`. YuNet's raw rows
are pixel coordinates in the analyzed image (`[x, y, w, h, ...5 landmark pairs...,
score]`, score last); `run()` converts those to 0-1 ratios of the frame using the image
dimensions `prepare()` recorded alongside each detection, the same shape the old
MediaPipe-backed check's threshold logic was originally written against.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import cv2
import httpx
import numpy as np

from skua.logging import get_logger
from skua.qc.base import CheckOutcome, ImageContext, Severity, register_check

if TYPE_CHECKING:  # pragma: no cover - typing only
    from skua.db.repo import Repo

log = get_logger(__name__)

EDGE_EPSILON = 0.005
MODEL_FILENAME = "face_detection_yunet_2023mar.onnx"
# Pinned to the commit that last touched this asset - not `main` - so the URL itself
# can never silently start serving different bytes underfoot; MODEL_SHA256 below
# (verified on every load, not just at download time) is still the actual trust
# anchor, this is defense in depth on top of it.
#
# `raw.githubusercontent.com/.../<ref>/...` does NOT work here: this file is tracked
# via Git LFS in opencv_zoo, and that host serves LFS-tracked paths as their ~130-byte
# LFS pointer text (confirmed by fetching it directly), not the real binary. Only
# `github.com/<repo>/raw/<ref>/...` triggers GitHub's LFS resolution, which 302s to a
# signed `media.githubusercontent.com` URL - hence `follow_redirects=True` below.
MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/f12e12798e8314f7c074a6656816c048dcc95b7a/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
# Downloaded from the URL above during development (2026-08-25) and hashed; the commit
# pinned into that URL is https://github.com/opencv/opencv_zoo/commit/f12e12798e8314f7c074a6656816c048dcc95b7a
# (2023-06-06), the last commit to touch this file as of this writing.
MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
MODEL_SIZE_BYTES = 232589
# Floor used to reject an obviously-truncated download or a 0-byte/poisoned cache file
# before even bothering to hash it.
MIN_MODEL_BYTES = 100_000
# Mirrors `PathsConfig.data_root`'s own default ("./data") the same way
# `PathsConfig.db_path` does - a literal, not a cross-field reference (checks are
# configured from `qc.face` alone and have no view of `PathsConfig`).
DEFAULT_CACHE_DIR = Path("data") / ".cache" / "models"
DOWNLOAD_TIMEOUT_S = 30.0
NOT_PREPARED_REASON = "prepare() was not called before run()"
# Detector construction/detection parameters (design-pinned, not user-configurable):
# 320x320 is YuNet's own reference input size (overridden per-image via
# `setInputSize()` before every `detect()` call); nms_threshold/top_k are YuNet's
# published defaults.
_CREATE_INPUT_SIZE = (320, 320)
_NMS_THRESHOLD = 0.3
_TOP_K = 50


def _is_valid_cache(path: Path) -> bool:
    """Whether the cached model file at `path` matches the pinned size+sha256 - the
    file this code itself downloaded and is responsible for keeping valid. Checked on
    every resolution (not memoized across process runs) so a corrupted or stale cache
    is never silently trusted; a mismatch means "re-fetch", not "fail"."""
    try:
        if path.stat().st_size < MIN_MODEL_BYTES:
            return False
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return False
    return digest == MODEL_SHA256


def _build_client() -> httpx.Client:
    """Factory seam for `_download_model()`'s HTTP client - tests monkeypatch this to
    swap in an `httpx.MockTransport` instead of hitting the network, without touching
    `_download_model()`'s own logic."""
    return httpx.Client(timeout=DOWNLOAD_TIMEOUT_S, follow_redirects=True)


def _download_model(dest: Path) -> None:
    """Fetch the model once, verify it, then atomic temp-file-then-rename so racing
    workers never see a partial file - and whichever worker's rename lands last simply
    wins, since both independently verified the same bytes before writing."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with _build_client() as client:
        response = client.get(MODEL_URL)
        response.raise_for_status()
        content = response.content

    if len(content) < MIN_MODEL_BYTES:
        raise ValueError(
            f"downloaded model is {len(content)} bytes, expected at least {MIN_MODEL_BYTES}"
        )
    if len(content) != MODEL_SIZE_BYTES:
        log.warning(
            "face: downloaded model size does not match the pinned reference size - "
            "the asset at MODEL_URL may have changed; relying on the sha256 check below",
            downloaded_bytes=len(content),
            expected_bytes=MODEL_SIZE_BYTES,
        )
    digest = hashlib.sha256(content).hexdigest()
    if digest != MODEL_SHA256:
        raise ValueError(f"downloaded model sha256 mismatch: got {digest}, expected {MODEL_SHA256}")

    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=".yunet_", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
        os.replace(tmp_name, dest)
    finally:
        Path(tmp_name).unlink(missing_ok=True)


def resolve_model(model_path: str = "") -> Path:
    """Resolve the on-disk YuNet model, downloading into the default cache once if
    needed. Raises on any failure - `FaceCheck._ensure_model()` (which must never
    raise) catches here; `face_worker.selftest()` calls this directly and reports the
    exception message as its failure reason."""
    if model_path:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"configured model_path does not exist: {path}")
        return path

    path = DEFAULT_CACHE_DIR / MODEL_FILENAME
    if not _is_valid_cache(path):
        _download_model(path)
        if not _is_valid_cache(path):
            raise ValueError("downloaded model failed post-download verification")
    return path


@register_check
class FaceCheck:
    name: ClassVar[str] = "face"

    def __init__(self) -> None:
        self.min_confidence = 0.6
        self.min_faces = 1
        self.max_faces = 2
        self.min_face_area_ratio = 0.01
        self.max_face_area_ratio = 0.60
        self.model_path = ""
        self._lock = threading.Lock()
        self._resolved_model: Path | None = None
        self._model_unavailable_reason: str | None = None
        # Populated once by `prepare()` on the main thread; `run()` only ever reads
        # these afterwards - see the module docstring's concurrency note.
        self._results: dict[str, dict[str, Any]] = {}
        self._detector_unavailable: str | None = NOT_PREPARED_REASON

    def configure(self, cfg: Mapping[str, Any]) -> None:
        self.min_confidence = float(cfg.get("min_confidence", 0.6))
        self.min_faces = int(cfg.get("min_faces", 1))
        self.max_faces = int(cfg.get("max_faces", 2))
        self.min_face_area_ratio = float(cfg.get("min_face_area_ratio", 0.01))
        self.max_face_area_ratio = float(cfg.get("max_face_area_ratio", 0.60))
        self.model_path = str(cfg.get("model_path", "") or "")
        self._resolved_model = None
        self._model_unavailable_reason = None
        self._results = {}
        self._detector_unavailable = NOT_PREPARED_REASON

    def _ensure_model(self) -> Path | None:
        """Resolve the model file once per `configure()`; memoize the outcome.

        Guarded by a lock purely for defensive symmetry with the resolve-once memoize
        pattern - `prepare()` (the only caller) already runs on the main thread before
        any worker starts, so there is no real concurrent caller today.
        """
        with self._lock:
            if self._resolved_model is not None or self._model_unavailable_reason is not None:
                return self._resolved_model
            try:
                path = resolve_model(self.model_path)
            except Exception as exc:
                self._model_unavailable_reason = f"{type(exc).__name__}: {exc}"
                return None
            self._resolved_model = path
            return path

    def _detect_record(self, detector: Any, bgr: np.ndarray) -> dict[str, Any]:
        """Run one detection pass and shape YuNet's raw rows into this check's own
        record: pixel bboxes + score, plus the frame dims `run()` needs to convert
        them to ratios. Never raises - the caller wraps this per-image."""
        height, width = bgr.shape[:2]
        detector.setInputSize((width, height))
        _, faces = detector.detect(bgr)
        face_list: list[dict[str, Any]] = []
        for row in [] if faces is None else faces:
            x, y, w, h = (float(v) for v in row[0:4])
            score = float(row[-1])
            face_list.append({"bbox_px": [x, y, w, h], "score": round(score, 4)})
        return {"faces": face_list, "width": width, "height": height, "error": None}

    def prepare(self, contexts: Sequence[ImageContext], repo: Repo) -> None:
        """Resolve the model, build one detector, and run every image through it on
        the main thread (see `SupportsPrepare`). `self._results` /
        `self._detector_unavailable` are written here exactly once and only read from
        `run()` afterwards - `run()` never touches the filesystem, the model, or
        OpenCV's detector itself.
        """
        self._results = {}
        self._detector_unavailable = None

        model_path = self._ensure_model()
        if model_path is None:
            self._detector_unavailable = f"model unavailable: {self._model_unavailable_reason}"
            return
        if not contexts:
            return

        try:
            detector = cv2.FaceDetectorYN.create(
                str(model_path),
                "",
                _CREATE_INPUT_SIZE,
                score_threshold=self.min_confidence,
                nms_threshold=_NMS_THRESHOLD,
                top_k=_TOP_K,
            )
        except Exception as exc:  # a bad/corrupt model must not crash the whole batch
            self._detector_unavailable = f"detector unavailable: {type(exc).__name__}: {exc}"
            return

        for ctx in contexts:
            try:
                self._results[ctx.meta.id] = self._detect_record(detector, ctx.bgr)
            except Exception as exc:  # a single bad image must not sink its siblings
                self._results[ctx.meta.id] = {
                    "faces": [],
                    "width": 0,
                    "height": 0,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                log.warning(
                    "face: detection failed for one image; skipping this image only",
                    image_id=ctx.meta.id,
                    error=str(exc),
                )
            finally:
                ctx.release()

    def _skip(self, reason: str) -> CheckOutcome:
        return CheckOutcome.ok(
            self.name,
            score=None,
            threshold=self.min_confidence,
            detail={"skipped": reason},
        )

    def _detector_skip(self, reason: str) -> CheckOutcome:
        """The detector never ran for the *whole batch* (bad/missing model, detector
        construction failure) - unlike a single bad image (`_skip`, still INFO), that
        must not be silent. WARN + `passed=False` surfaces it in `qc auto`'s per-check
        counts and its own `face: skipped (N)` line (see `qc/cli.py:qc_auto`), while
        still never blocking the batch: WARN never short-circuits and is never
        promoted to FAIL."""
        return CheckOutcome.failure(
            self.name,
            severity=Severity.WARN,
            score=None,
            threshold=self.min_confidence,
            detail={"skipped": reason},
        )

    def _parse_faces(self, record: Mapping[str, Any]) -> list[dict[str, Any]] | None:
        """Convert one image's raw per-face dicts (pixel bbox + score) into ratio-based
        faces this check's threshold logic understands; `None` if the record doesn't
        look like what `prepare()` is supposed to produce.

        Defensive by design even though `prepare()` is the only producer today: a
        malformed record must degrade to an INFO skip here, never raise - an uncaught
        exception in `run()` would surface to the engine as an `engine` FAIL (see
        `qc/engine.py`'s `_evaluate`), exactly the "must never block a batch on a
        missing/broken detector" contract this whole check exists to honor, inverted.
        """
        faces_raw = record.get("faces")
        width = record.get("width")
        height = record.get("height")
        if not isinstance(faces_raw, list):
            return None
        if not isinstance(width, int | float) or not isinstance(height, int | float):
            return None
        if width <= 0 or height <= 0:
            return None

        faces: list[dict[str, Any]] = []
        for raw in faces_raw:
            if not isinstance(raw, dict):
                return None
            bbox_px = raw.get("bbox_px")
            score = raw.get("score")
            if not isinstance(bbox_px, list | tuple) or len(bbox_px) != 4 or score is None:
                return None
            try:
                x0_px, y0_px, bw_px, bh_px = (float(v) for v in bbox_px)
                score_f = float(score)
            except (TypeError, ValueError):
                return None
            # YuNet already filters by score_threshold at detector construction time;
            # re-applying `min_confidence` here too keeps this check's own threshold
            # authoritative regardless of how a record was produced.
            if score_f < self.min_confidence:
                continue
            x0 = max(0.0, x0_px) / width
            y0 = max(0.0, y0_px) / height
            bw = bw_px / width
            bh = bh_px / height
            edge = (
                x0 <= EDGE_EPSILON
                or y0 <= EDGE_EPSILON
                or x0 + bw >= 1.0 - EDGE_EPSILON
                or y0 + bh >= 1.0 - EDGE_EPSILON
            )
            area_ratio = max(0.0, bw) * max(0.0, bh)
            faces.append(
                {
                    "score": round(score_f, 4),
                    "bbox": [round(x0, 4), round(y0, 4), round(bw, 4), round(bh, 4)],
                    "area_ratio": round(area_ratio, 5),
                    "touches_edge": edge,
                }
            )
        return faces

    def run(self, ctx: ImageContext) -> CheckOutcome:
        if self._detector_unavailable is not None:
            return self._detector_skip(self._detector_unavailable)

        record = self._results.get(ctx.meta.id)
        if not isinstance(record, dict):
            return self._skip(f"detector unavailable: no result for image {ctx.meta.id}")
        if record.get("error"):
            return self._skip(f"detector unavailable: {record['error']}")

        faces = self._parse_faces(record)
        if faces is None:
            return self._skip("detector unavailable: malformed detection record")
        touches_edge = any(face["touches_edge"] for face in faces)

        best_score = max((face["score"] for face in faces), default=0.0)
        largest = max((face["area_ratio"] for face in faces), default=0.0)
        detail: dict[str, Any] = {
            "face_count": len(faces),
            "faces": faces,
            "largest_area_ratio": largest,
            "touches_edge": touches_edge,
        }

        if not self.min_faces <= len(faces) <= self.max_faces:
            detail["reason"] = (
                f"face count {len(faces)} outside [{self.min_faces}, {self.max_faces}]"
            )
            return CheckOutcome.failure(
                self.name, score=best_score, threshold=self.min_confidence, detail=detail
            )
        if not self.min_face_area_ratio <= largest <= self.max_face_area_ratio:
            detail["reason"] = (
                f"largest face area ratio {largest:.4f} outside "
                f"[{self.min_face_area_ratio}, {self.max_face_area_ratio}]"
            )
            return CheckOutcome.failure(
                self.name, score=best_score, threshold=self.min_confidence, detail=detail
            )
        if touches_edge:
            detail["reason"] = "a face touches the frame border (composition, not a defect)"
            return CheckOutcome.failure(
                self.name,
                severity=Severity.WARN,
                score=best_score,
                threshold=self.min_confidence,
                detail=detail,
            )
        return CheckOutcome.ok(
            self.name, score=best_score, threshold=self.min_confidence, detail=detail
        )
