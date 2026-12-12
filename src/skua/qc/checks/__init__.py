"""Concrete checks.  Importing this package populates `skua.qc.base.CHECK_REGISTRY`."""

from __future__ import annotations

from skua.qc.checks.face import FaceCheck
from skua.qc.checks.filesize import FilesizeCheck
from skua.qc.checks.ocr import OcrCheck
from skua.qc.checks.phash import PhashCheck
from skua.qc.checks.resolution import ResolutionCheck
from skua.qc.checks.sharpness import SharpnessCheck

__all__ = [
    "FaceCheck",
    "FilesizeCheck",
    "OcrCheck",
    "PhashCheck",
    "ResolutionCheck",
    "SharpnessCheck",
]
