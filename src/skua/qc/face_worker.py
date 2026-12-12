"""`uv run python -m skua.qc.face_worker --selftest` - a quick, human-facing check that
the YuNet face detector actually builds and runs on this machine.

This module used to be a subprocess entry point isolating MediaPipe's face detector,
whose native graph-construction step could abort the whole process with an
uncatchable `SIGABRT` - so a crash there would only kill a short-lived child process
instead of the whole QC pipeline (see git history for that protocol). `cv2.FaceDetectorYN`
(OpenCV's YuNet backend, `checks/face.py`) is pure CPU ONNX inference with no such
native-crash risk, so that subprocess/JSON-over-stdin protocol is gone entirely -
detection now runs in-process, on the main thread, from `FaceCheck.prepare()` itself.

What's left here is just a standalone smoke test an operator can run before trusting
the face check in a new environment: resolve (downloading once if needed) the same
on-disk model `checks/face.py` would use, build one detector against it, and run that
detector once against a synthetic image containing the mock renderer's face-shaped
primitives. It prints `selftest ok (N faces)` and exits 0 on success, or
`fail: <reason>` and exits 1 otherwise - `N` is whatever the detector happens to find
on synthetic art, not a pass/fail criterion; the point is only proving the detector
resolves and runs without raising.
"""

from __future__ import annotations

import sys


def selftest() -> int:
    try:
        from skua.qc.checks.face import resolve_model

        model_path = resolve_model()
    except Exception as exc:
        print(f"fail: could not resolve model: {type(exc).__name__}: {exc}")
        return 1

    try:
        import cv2
        import numpy as np

        from skua.comfy.mock.render import render_png
        from skua.qc.checks.face import _CREATE_INPUT_SIZE, _NMS_THRESHOLD, _TOP_K

        width, height = 320, 320
        png_bytes = render_png(1, width, height)
        bgr = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("could not decode the synthetic selftest image")

        detector = cv2.FaceDetectorYN.create(
            str(model_path),
            "",
            _CREATE_INPUT_SIZE,
            score_threshold=0.6,
            nms_threshold=_NMS_THRESHOLD,
            top_k=_TOP_K,
        )
        detector.setInputSize((width, height))
        _, faces = detector.detect(bgr)
    except Exception as exc:
        print(f"fail: {type(exc).__name__}: {exc}")
        return 1

    count = 0 if faces is None else len(faces)
    print(f"selftest ok ({count} faces)")
    return 0


_USAGE = "usage: python -m skua.qc.face_worker --selftest"


def main() -> int:
    if sys.argv[1:] != ["--selftest"]:
        print(_USAGE, file=sys.stderr)
        return 2
    return selftest()


if __name__ == "__main__":
    sys.exit(main())
