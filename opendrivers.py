"""
OpenTX "1" Python drivers (software side).

This module provides a tiny driver abstraction for consuming a 1bpp packed
bitmap (row-major, MSB-first per byte), as produced by `raytracing.run_tx()`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np


def init_opentx1() -> None:
    """
    Initializes the OpenTX bit rendering marker via `bitrender.render()`.
    """
    import bitrender

    bitrender.render()


def bits_to_image(bits: bytes, *, width: int, height: int) -> np.ndarray:
    """
    Decode packed 1bpp bits into a uint8 image of shape (H, W) with values {0,1}.
    """
    if width <= 0 or height <= 0:
        raise ValueError("width/height must be positive")
    w_out = int((width + 7) // 8) * 8
    row_bytes = w_out // 8
    buf = np.frombuffer(bits, dtype=np.uint8)
    if buf.size != height * row_bytes:
        raise ValueError("bit buffer size does not match width/height")
    packed = buf.reshape(height, row_bytes)
    unpacked = np.unpackbits(packed, axis=1, bitorder="big")
    return unpacked[:, :width].astype(np.uint8, copy=False)


def write_bits(path: str | Path, bits: bytes, *, touch_reload: bool = True) -> Path:
    """
    Writes bits to disk; optionally touches `<path>.reload` as a change signal.
    """
    p = Path(path)
    p.write_bytes(bits)
    if touch_reload:
        Path(str(p) + ".reload").write_text("reload\n", encoding="utf-8")
    return p


@dataclass
class OpenTX1Driver:
    """
    Minimal "driver" that can preview OpenTX1 1bpp frames using matplotlib.
    """

    width: int
    height: int
    interpolation: Literal["nearest", "bilinear", "lanczos"] = "bilinear"
    invert: bool = False

    def show(self, bits: bytes) -> None:
        img = bits_to_image(bits, width=self.width, height=self.height)
        if self.invert:
            img = 1 - img

        import matplotlib.pyplot as plt

        plt.figure(figsize=(self.width / 120.0, self.height / 120.0), dpi=120)
        plt.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation=self.interpolation)
        plt.axis("off")
        plt.tight_layout(pad=0)
        plt.show()


def run_tx_to_driver(
    *,
    width: int = 640,
    height: int = 360,
    driver: OpenTX1Driver | None = None,
    show: bool = True,
    **run_tx_kwargs,
) -> bytes:
    """
    Convenience: raytrace -> bits -> (optional) driver preview.
    """
    import raytracing

    bits = raytracing.run_tx(width=width, height=height, show=show, **run_tx_kwargs)
    if driver is not None:
        driver.show(bits)
    return bits
