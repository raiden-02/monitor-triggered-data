"""A small camera sensor model applied to finished pictures.

A real camera does not record the scene exactly. The lens bends and darkens the edges of the
picture and softens detail, the exposure setting scales how much light is collected, and the chip
adds noise before the signal is stored as 8-bit values. `apply_sensor` runs those effects in that
order on pictures rendered by the simulator:

    8-bit sRGB -> linear light -> distortion -> vignetting -> blur -> exposure -> noise
               -> clip -> 8-bit sRGB

Lens effects and exposure act on light, so they run on linear values; the sRGB curve is only
the storage format.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache, lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass(frozen=True)
class SensorParams:
    """How the camera distorts a picture. The defaults leave pictures unchanged.

    gain: exposure multiplier on linear light (1 = unchanged, 0.5 = one stop darker).
    shot_noise: noise standard deviation at full white, growing with the square root of the
        signal, as photon counting does.
    read_noise: noise standard deviation that is the same at every brightness.
    blur_sigma: Gaussian blur width in pixels.
    k1: radial distortion. Positive bends straight lines outward from the centre (barrel),
        negative bends them inward (pincushion). Radius 1 is half the picture width.
    vignette: how much darker the corners are than the centre (0.3 = corners at 70 percent).
    """

    gain: float = 1.0
    shot_noise: float = 0.0
    read_noise: float = 0.0
    blur_sigma: float = 0.0
    k1: float = 0.0
    vignette: float = 0.0

    @property
    def is_identity(self) -> bool:
        """True when these parameters leave every picture unchanged."""
        return self == SensorParams()


def _srgb_to_linear(encoded: np.ndarray) -> np.ndarray:
    return np.where(encoded <= 0.04045, encoded / 12.92, ((encoded + 0.055) / 1.055) ** 2.4)


# Decoding has only 256 possible inputs, so it is a table lookup.
_SRGB_TO_LINEAR = _srgb_to_linear(np.arange(256) / 255.0).astype(np.float32)


def _linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Encode linear light in [0, 1] to the nearest 8-bit sRGB value."""
    curve = 1.055 * np.power(np.maximum(linear, 0.0031308), 1.0 / 2.4) - 0.055
    encoded = np.where(linear <= 0.0031308, linear * 12.92, curve)
    return np.rint(encoded * 255.0).astype(np.uint8)


@cache
def _radius_grid(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Pixel-centre offsets from the picture centre, in units of half the picture width."""
    half = width / 2.0
    y = (np.arange(height) + 0.5 - height / 2.0) / half
    x = (np.arange(width) + 0.5 - width / 2.0) / half
    return np.meshgrid(y, x, indexing="ij")


# This cache and the vignette one are keyed by drawn floats, new with almost every look, so they
# keep only the latest few.
@lru_cache(maxsize=16)
def _distortion_map(height: int, width: int, k1: float) -> tuple[np.ndarray, ...]:
    """Where each output pixel samples the input: corner indices and bilinear weights."""
    y, x = _radius_grid(height, width)
    scale = 1.0 + k1 * (y * y + x * x)
    half = width / 2.0
    # Samples outside the picture reuse the edge pixel.
    src_y = np.clip(y * scale * half + height / 2.0 - 0.5, 0.0, height - 1.0)
    src_x = np.clip(x * scale * half + width / 2.0 - 0.5, 0.0, width - 1.0)
    y0 = np.minimum(np.floor(src_y).astype(np.intp), height - 2)
    x0 = np.minimum(np.floor(src_x).astype(np.intp), width - 2)
    wy = (src_y - y0)[..., None].astype(np.float32)
    wx = (src_x - x0)[..., None].astype(np.float32)
    return y0, x0, wy, wx


def _distort(linear: np.ndarray, k1: float) -> np.ndarray:
    """Radial lens distortion by bilinear resampling."""
    y0, x0, wy, wx = _distortion_map(*linear.shape[-3:-1], k1)
    top = linear[..., y0, x0, :] * (1.0 - wx) + linear[..., y0, x0 + 1, :] * wx
    bottom = linear[..., y0 + 1, x0, :] * (1.0 - wx) + linear[..., y0 + 1, x0 + 1, :] * wx
    return top * (1.0 - wy) + bottom * wy


@lru_cache(maxsize=16)
def _vignette_gain(height: int, width: int, strength: float) -> np.ndarray:
    """Brightness factor per pixel: 1 at the centre, 1 - strength in the corners."""
    y, x = _radius_grid(height, width)
    corner_sq = (height / width) ** 2 + 1.0
    return (1.0 - strength * (y * y + x * x) / corner_sq)[..., None].astype(np.float32)


def apply_sensor(images: np.ndarray, params: SensorParams, rng: np.random.Generator) -> np.ndarray:
    """Run the sensor model on pictures shaped (..., H, W, 3) uint8 and return new uint8 pictures.

    Identity parameters return an unchanged copy without drawing from `rng`. Otherwise the same
    `rng` state gives the same output.
    """
    if images.dtype != np.uint8 or images.ndim < 3 or images.shape[-1] != 3:
        raise ValueError(
            f"expected (..., H, W, 3) uint8 pictures, got {images.shape} {images.dtype}"
        )
    if params.is_identity:
        return images.copy()

    height, width = images.shape[-3:-1]
    linear = _SRGB_TO_LINEAR[images]
    if params.k1 != 0.0:
        linear = _distort(linear, params.k1)
    if params.vignette != 0.0:
        linear = linear * _vignette_gain(height, width, params.vignette)
    if params.blur_sigma > 0.0:
        sigma = (0.0,) * (linear.ndim - 3) + (params.blur_sigma, params.blur_sigma, 0.0)
        linear = gaussian_filter(linear, sigma=sigma, mode="nearest")
    linear = linear * params.gain
    if params.shot_noise > 0.0 or params.read_noise > 0.0:
        variance = params.shot_noise**2 * np.maximum(linear, 0.0) + params.read_noise**2
        noise = rng.standard_normal(linear.shape, dtype=np.float32)
        linear = linear + np.sqrt(variance) * noise
    return _linear_to_srgb(np.clip(linear, 0.0, 1.0))
