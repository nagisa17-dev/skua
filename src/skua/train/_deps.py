"""The `[train]` extra guard: one clear error instead of six different ImportErrors.

`importlib.util.find_spec` is used deliberately instead of a `try: import torch`: importing
torch costs seconds and hundreds of MB of RSS, and this function's whole job is to answer
"is it there?" cheaply enough to run at the top of every CLI command.
"""

from __future__ import annotations

import importlib.util

from skua.errors import SkuaError

# Every distribution the `[train]` extra installs that this package imports directly, plus
# the ones diffusers' train_dreambooth_lora_sdxl.py imports at module scope (torch,
# torchvision, transformers, accelerate, peft, safetensors) - a partial install must fail
# here with a full list, not halfway through a 12-hour training launch.
TRAIN_MODULES: tuple[str, ...] = (
    "torch",
    "torchvision",
    "transformers",
    "accelerate",
    "peft",
    "diffusers",
    "safetensors",
    # WD14 tagger inference (train/tagger.py, `pipeline dataset import`'s captioning
    # step) - pinned to the [train] extra, deliberately NOT relied on transitively via
    # [ocr]'s own rapidocr-onnxruntime dependency (the two extras are independent).
    "onnxruntime",
)

INSTALL_HINT = "uv sync --extra train"


def missing_train_modules() -> list[str]:
    """Names from `TRAIN_MODULES` that cannot be resolved, in declaration order."""
    missing: list[str] = []
    for name in TRAIN_MODULES:
        try:
            found = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            # A shadowed/broken package on sys.path: treat as missing rather than
            # letting find_spec's own failure escape as something unrelated.
            found = False
        if not found:
            missing.append(name)
    return missing


def require_train_extra(feature: str) -> None:
    """Raise a `SkuaError` naming `feature`, the missing packages, and the install command."""
    missing = missing_train_modules()
    if not missing:
        return
    raise SkuaError(
        f"{feature} needs the optional [train] extra, which is not installed "
        f"(missing: {', '.join(missing)}). Install it with:  {INSTALL_HINT}"
    )
