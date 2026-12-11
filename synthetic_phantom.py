"""Illustrative mathematical 3D phantom: not real MRI or an RAVEN prediction."""
from __future__ import annotations

import numpy as np


def make_phantom(seed: int = 23, shape: tuple[int, int, int] = (56, 112, 112)):
    if len(shape) != 3 or any(n < 16 or n > 256 for n in shape):
        raise ValueError("Only small, bounded three-dimensional phantom shapes are supported")
    z, y, x = np.ogrid[-1:1:complex(shape[0]), -1:1:complex(shape[1]), -1:1:complex(shape[2])]
    body = (x / 0.66) ** 2 + (y / 0.86) ** 2 + (z / 0.89) ** 2
    inner = (x / 0.48) ** 2 + (y / 0.64) ** 2 + (z / 0.72) ** 2
    center = ((x + 0.14) / 0.23) ** 2 + ((y - 0.11) / 0.29) ** 2 + (z / 0.52) ** 2
    region = body <= 1.0
    rng = np.random.default_rng(seed)
    tex = rng.normal(0, 0.028, size=shape)
    base = 0.30 + 0.24 * np.exp(-inner * 2.6) + 0.17 * np.exp(-center * 4.4)
    shell = np.exp(-((body - 0.73) / 0.13) ** 2) * 0.19
    waves = 0.04 * np.sin(17 * y + 4 * z) * np.cos(9 * x)
    voxels = np.clip(base + shell + waves + tex, 0, 1).astype(np.float32)
    voxels[~region] = 0.0
    return voxels, np.broadcast_to(region, shape).copy()


def make_observation_masks(support: np.ndarray, seed: int = 13, probability: float = 0.45):
    """Choose artificial withholding from independent random block variables."""
    if support.ndim != 3 or support.dtype != bool:
        raise ValueError("Expected boolean 3D support")
    if not (0 <= probability <= 0.95):
        raise ValueError("Invalid artificial withholding fraction")
    depth, height, width = support.shape
    rng = np.random.default_rng(seed)
    small = rng.random(((depth + 1)//2, (height + 3)//4, (width + 3)//4)) < probability
    expanded = np.repeat(np.repeat(np.repeat(small, 2, axis=0), 4, axis=1), 4, axis=2)
    withheld = np.logical_and(expanded[:depth, :height, :width], support)
    visible = support & ~withheld
    assert not np.any(withheld & ~support)
    assert np.array_equal(np.logical_or(withheld, visible), support)
    return withheld, visible


def image_at(volume: np.ndarray, plane: str, index: int):
    axis = {"Axial": 0, "Coronal": 1, "Sagittal": 2}[plane]
    if index < 0 or index >= volume.shape[axis]:
        raise IndexError(index)
    return np.take(volume, index, axis=axis)


def render_source_slice(values: np.ndarray, support: np.ndarray) -> np.ndarray:
    gray = np.clip(values * 255, 0, 255).astype(np.uint8)
    rgb = np.stack([gray, gray, gray], axis=-1)
    rgb[~support] = (12, 22, 36)
    return rgb


def render_masked_slice(values: np.ndarray, support: np.ndarray, withheld: np.ndarray) -> np.ndarray:
    rgb = render_source_slice(values, support)
    rgb[withheld] = (232, 146, 65)
    return rgb
