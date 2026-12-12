"""Seed-deterministic synthetic images.

The QC checks need real signal, so every frame carries: high-frequency noise (sharpness),
a face-shaped set of primitives (face detection), a stable per-seed structure (pHash) and
a readable label (debugging). Blur, face removal and duplication are the fault knobs.
"""

from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

_BLUR_RADIUS = 6.0


def render_png(
    seed: int,
    width: int,
    height: int,
    *,
    blurry: bool = False,
    no_face: bool = False,
    dup_of_seed: int | None = None,
) -> bytes:
    """Deterministic PNG bytes for (effective seed, size, flags)."""
    effective_seed = dup_of_seed if dup_of_seed is not None else seed
    image = _compose(effective_seed, width, height, no_face=no_face)
    if blurry:
        image = image.filter(ImageFilter.GaussianBlur(radius=_BLUR_RADIUS))
    buffer = BytesIO()
    image.save(buffer, format="PNG", compress_level=6)
    return buffer.getvalue()


_STRUCTURE_BLOCK = 32


def _compose(seed: int, width: int, height: int, *, no_face: bool) -> Image.Image:
    rng = np.random.default_rng(seed & 0xFFFFFFFF)
    noise = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8).astype(np.float32)

    # A coarse, per-seed random grid upsampled *without* smoothing (NEAREST). A uniform
    # tint lands almost entirely in the DC term perceptual hashing discards, and a smooth
    # gradient has too few degrees of freedom (its slope collides across unrelated seeds
    # often enough to register as a near-duplicate); a blocky field big enough to survive
    # pHash's own downsampling gives each seed a genuinely distinct low-frequency
    # signature while the fine per-pixel `noise` above still drives Laplacian sharpness.
    block_h = max(2, height // _STRUCTURE_BLOCK)
    block_w = max(2, width // _STRUCTURE_BLOCK)
    low_res = rng.integers(0, 256, size=(block_h, block_w, 3), dtype=np.uint8)
    structure = np.asarray(
        Image.fromarray(low_res, mode="RGB").resize((width, height), Image.Resampling.NEAREST)
    ).astype(np.float32)

    canvas = np.clip(0.45 * noise + 0.55 * structure, 0, 255).astype(np.uint8)
    image = Image.fromarray(canvas, mode="RGB")

    draw = ImageDraw.Draw(image)
    if not no_face:
        _draw_face(draw, width, height)
    draw.rectangle([(0, height - 22), (min(width, 220), height)], fill=(0, 0, 0))
    draw.text((4, height - 18), f"skua-mock {seed}", fill=(255, 255, 255))
    return image


def _draw_face(draw: ImageDraw.ImageDraw, width: int, height: int) -> None:
    """A frontal face made of primitives — enough structure for a real face detector to
    have a chance, and enough hard edges to keep Laplacian variance high."""
    cx = width // 2
    cy = int(height * 0.38)
    half_w = max(12, int(min(width, height) * 0.16))
    half_h = int(half_w * 1.25)

    # hair block behind the head
    draw.ellipse(
        [cx - half_w - 6, cy - half_h - 10, cx + half_w + 6, cy + int(half_h * 0.2)],
        fill=(38, 28, 24),
    )
    # head
    draw.ellipse(
        [cx - half_w, cy - half_h, cx + half_w, cy + half_h],
        fill=(232, 197, 172),
        outline=(150, 115, 95),
        width=max(1, half_w // 24),
    )
    eye_dx = int(half_w * 0.42)
    eye_dy = int(half_h * 0.18)
    eye_rx = max(2, int(half_w * 0.17))
    eye_ry = max(1, int(half_h * 0.09))
    for sign in (-1, 1):
        ex = cx + sign * eye_dx
        draw.ellipse(
            [ex - eye_rx, cy - eye_dy - eye_ry, ex + eye_rx, cy - eye_dy + eye_ry],
            fill=(250, 250, 250),
        )
        draw.ellipse(
            [ex - eye_ry, cy - eye_dy - eye_ry, ex + eye_ry, cy - eye_dy + eye_ry],
            fill=(28, 28, 36),
        )
        draw.line(
            [ex - eye_rx, cy - eye_dy - 2 * eye_ry, ex + eye_rx, cy - eye_dy - 2 * eye_ry],
            fill=(48, 34, 28),
            width=max(1, eye_ry),
        )
    # nose
    draw.line(
        [cx, cy - int(half_h * 0.05), cx, cy + int(half_h * 0.20)],
        fill=(180, 140, 120),
        width=max(1, half_w // 20),
    )
    # mouth
    draw.arc(
        [
            cx - int(half_w * 0.40),
            cy + int(half_h * 0.25),
            cx + int(half_w * 0.40),
            cy + int(half_h * 0.55),
        ],
        start=10,
        end=170,
        fill=(150, 70, 70),
        width=max(2, half_w // 14),
    )
