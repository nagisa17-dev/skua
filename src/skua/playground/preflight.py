"""Boot-time check: are the files the detail pipeline is configured to load installed?

A missing detector file is not a config error and must not stop the playground — plain
generation is unaffected. But it must not fail silently either: without this, the first
symptom is a `value_not_in_list` HTTP 400 twenty minutes into a batch, with a message that
names a node id rather than a file. So the check runs once at boot, prints a Korean warning
that names the exact missing file, the exact directory it belongs in and where to get it,
and hands the UI a flag so the toggle is disabled with the same explanation attached.

The check reads the *running server's* enum rather than the local filesystem: ComfyUI may
be on another host, and its enum is the only thing that decides whether a submit validates.
"""

from __future__ import annotations

from typing import Protocol

from skua.comfy.detailer import DETAILER_STAGES, DETECTOR_ENUM_INPUT, DETECTOR_NODE_CLASS
from skua.config import Config
from skua.logging import get_logger

log = get_logger(__name__)

DETECTOR_DIR_HINT = "<ComfyUI>/models/ultralytics/bbox/"
DETECTOR_SOURCE_HINT = "https://huggingface.co/Bingsu/adetailer"


class _EnumSource(Protocol):
    def enum_options(self, node_class: str, input_name: str) -> list[str] | None: ...


def detail_preflight(client: _EnumSource, config: Config) -> tuple[bool, str | None]:
    """`(available, korean_reason)`. `reason` is None only when `available` is True."""
    options = client.enum_options(DETECTOR_NODE_CLASS, DETECTOR_ENUM_INPUT)
    if options is None:
        return False, (
            f"ComfyUI 에서 {DETECTOR_NODE_CLASS} 노드를 찾지 못했습니다 — "
            "ComfyUI-Impact-Pack 이 설치되지 않았거나 서버에 연결할 수 없습니다. "
            "디테일 보정(hires + 손/얼굴 디테일러)이 비활성화됩니다. "
            "ComfyUI Manager 에서 'ComfyUI Impact Pack' 을 설치한 뒤 ComfyUI 를 재시작하세요."
        )
    installed = set(options)
    missing = [
        (stage.label, config.playground.detail.detectors[stage.key])
        for stage in DETAILER_STAGES
        if stage.key in config.playground.detail.detectors
        and config.playground.detail.detectors[stage.key] not in installed
    ]
    if not missing:
        return True, None
    lines = ", ".join(f"{label} 디테일러: {name}" for label, name in missing)
    return False, (
        f"디테일러 모델 파일이 ComfyUI 에 없습니다 ({lines}). "
        f"해당 파일을 {DETECTOR_DIR_HINT} 아래에 내려받은 뒤 ComfyUI 를 재시작하세요 "
        f"(받는 곳: {DETECTOR_SOURCE_HINT}). "
        "디테일 보정 토글은 비활성화되지만 일반 생성은 그대로 동작합니다."
    )
