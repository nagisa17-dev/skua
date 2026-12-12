"""LoRA training sub-package (spec `2026-08-25-lora-training-design.md`).

Everything in here that needs torch/transformers/diffusers/peft/accelerate imports them
*inside functions*, never at module scope, and calls `_deps.require_train_extra()` first.
That is what lets `pipeline --help`, `pipeline dataset --help` and every core command keep
working in an environment where the `[train]` extra was never installed - the same
graceful-degrade contract `skua/qc/checks/ocr.py` has for `[ocr]`, hoisted to a whole
sub-package. `tests/unit/test_train_deps.py` asserts the contract holds.
"""

from __future__ import annotations

from skua.train._deps import INSTALL_HINT, missing_train_modules, require_train_extra

__all__ = ["INSTALL_HINT", "missing_train_modules", "require_train_extra"]
